# vLLM V1：CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子（详细设计 LLD）

> 对应 HLD：`11-cuda-kernels.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

沿 Python Attention Impl → custom op / C++ binding → CUDA/Triton kernel，理解线程层级、tiling、KV 访问和性能瓶颈。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子架构边界](assets/11-cuda-kernels-architecture.svg)

沿 Python Attention Impl → custom op / C++ binding → CUDA/Triton kernel，理解线程层级、tiling、KV 访问和性能瓶颈。

### 1.1 主要源码入口

- [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc/)
- [`vllm/_custom_ops.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py)
- [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/)
- [`vllm/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/attention/)
- [`vllm/third_party/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/third_party/)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| Q/K/V | Attention 查询、键和值张量 |
| KV cache | 历史 token 的 K/V 设备存储 |
| Block table / slot mapping | 分页 KV 的读写地址映射 |
| Attention metadata | kernel 侧批次/序列/块索引 |
| Kernel launch config | grid、CTA/block、warp 和 tile 尺寸 |
| CUDA stream/event | GPU 工作队列与跨 stream 依赖同步对象 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `AttentionImpl.forward()` | 1 | 以固定分支源码定义/调用点为准 |
| `torch.ops.vllm.* custom operators` | 2 | 以固定分支源码定义/调用点为准 |
| `C++ TORCH_LIBRARY / pybind registration` | 3 | 以固定分支源码定义/调用点为准 |
| `CUDA kernel launch wrappers` | 4 | 以固定分支源码定义/调用点为准 |
| `Triton kernel entrypoints` | 5 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子核心生命周期](assets/11-cuda-kernels-lifecycle.svg)

1. 模型 Attention layer 调用 AttentionImpl.forward()
2. Impl 准备 Q/K/V、KV cache、metadata、scale 与 mask 等参数
3. Python wrapper 选择 custom op / Triton / 外部库路径
4. C++ extension 或 dispatcher 完成参数检查与 dispatch
5. CUDA/Triton kernel 按 grid/block/warp/thread 执行
6. kernel 从 HBM/L2/Shared Memory/Register 分层访问数据
7. Paged KV 根据 block table 读取历史 K/V，并按 slot mapping 写入新 K/V
8. Kernel 输出 attention result，返回上层模型 forward
9. CUDA stream 保证相关 GPU work 的有序提交，必要时通过 event/sync 建立依赖

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. Attention Impl 负责算法路径和参数组织，custom op 承担 Python/C++ 边界
2. C++ wrapper 做类型/shape/dispatch，不等同于 kernel 计算本身
3. CUDA/Triton kernel 执行设备侧并行计算
4. KV Cache Manager 只提供逻辑 block 生命周期，kernel 使用其映射访问数据
5. Backend/Impl 根据 Prefill/Decode 形状选择不同算子和 tile 策略

### 5.1 协作时序的理解原则

这条链路不是必然的单线程同步调用栈。跨模块箭头表示逻辑依赖或数据交接；真实时序可能由 asyncio task、EngineCore process、Executor Future、Worker process、CUDA stream、NCCL collective 或 KV transfer completion 共同决定。遇到异步路径，应分别画出提交路径和完成回传路径。

## 6. 并发、状态与资源生命周期

本子系统需要重点核验的边界：

| 维度 | 要确认的问题 |
|---|---|
| 请求/对象状态 | 谁是状态 owner？是否存在前端与执行侧两份状态？如何避免 stale update？ |
| 协程/线程 | `async` 是否只提供协程接口，还是显式提交 Executor？任务在哪个线程执行？ |
| 进程/IPC | 是否跨 EngineCore/Worker process？消息如何关联、失败如何传播？ |
| GPU | Tensor/Kernel/Stream/Event 的创建、使用和同步边界在哪里？ |
| 缓存/内存 | 分配、引用、回收和复用由谁负责？何时允许释放？ |
| 分布式 | rank/group 的语义是什么？是否必须所有 rank 参与 collective？ |

## 7. 异常、取消与回收

以下情况需要沿源码分别追踪，不能只看 happy path：

- Python 层不是必然慢路径，主要成本要看数据搬运、kernel launch 和实际算子
- Prefill 通常有较大矩阵/序列并行；Decode 常因读取历史 KV 而更偏 memory-bound
- FlashAttention 的核心是 tiling + online softmax，避免物化完整 attention matrix
- Paged KV 访问增加间接寻址，block layout 和内存合并访问影响性能
- CUDA stream 不是 CPU thread；异步 launch 返回不等于 kernel 已完成
- 没有独立 GPU 时可先读 wrapper、dispatch、kernel 参数和测试，性能数据需远程 GPU 验证

进一步检查：

- 初始化中途失败：已创建的子对象、进程、设备资源是否逐项清理？
- 执行期间失败：Future/消息队列是否能返回异常？上层是否收到 failure callback？
- 请求取消：前端状态、调度状态、缓存资源和执行中的工作如何协调？
- 正常完成：输出是否已消费后才释放状态？是否存在延迟完成事件？
- 重复/过期事件：是否通过 request ID、step ID、rank 或 generation 做校验？

## 8. 性能分析与可观测性

| 观察层 | 建议拆分的指标 | 常见误判 |
|---|---|---|
| 接入/提交 | 请求排队、输入准备、提交耗时 | 把前端延迟都归为模型计算 |
| 本层核心 | 函数耗时、队列长度、状态迁移次数 | 只看平均值，忽略长尾 |
| 下游执行 | dispatch、设备执行、同步等待、结果聚合 | 把 Future wait 全算作 GPU kernel 时间 |
| 资源 | 分配失败、回收、缓存命中/淘汰、峰值占用 | 把逻辑资源数量当成实际物理内存 |
| 并发/通信 | IPC、collective、网络传输、队列等待 | 把所有通信开销归为 NCCL 或网络 |

建议按一次请求 ID 建立 trace：入口时间、输入完成、Engine 接纳、调度 step、执行提交、执行完成、状态更新、首 token、末 token、资源释放。分布式路径还需附上 DP/TP/PP/EP rank 标识。

## 9. 从 Linux 内核/系统软件视角理解

本专题适合用系统软件方法分析：对象所有权、状态机、队列、异步完成、资源分配、故障传播和 teardown。类比只用于帮助建立思维模型，不代表实现等价：vLLM Scheduler 不是 Linux CFS；KV block 不是 CPU page；CUDA stream 不是 CPU thread；NCCL collective 也不等于普通 socket RPC。

## 10. 源码阅读与验证路线

### 10.1 推荐阅读顺序

1. [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc/)
2. [`vllm/_custom_ops.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py)
3. [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/)
4. [`vllm/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/attention/)
5. [`vllm/third_party/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/third_party/)

### 10.2 本地检索命令

1. `rg -n "TORCH_LIBRARY|TORCH_LIBRARY_IMPL|PYBIND11_MODULE" csrc vllm`
2. `rg -n "torch.ops.vllm|_custom_ops" vllm`
3. `从 AttentionImpl.forward() 追踪具体 op 名称、binding 和 kernel 定义`
4. `检查 kernel launch grid/block、dtype、stride、block table 参数及 stream 语义`

### 10.3 验证记录建议

| 验证项 | 记录内容 |
|---|---|
| 定义位置 | 类/函数的真实定义文件与行号 |
| 调用点 | 直接调用者、条件分支、间接 dispatch |
| 输入输出 | 参数类型、字段、返回对象、side effect |
| 状态所有权 | 哪个对象/进程/设备拥有状态 |
| 测试 | 对应 unit/integration test 和覆盖分支 |
| 未确认项 | 明确标注待核验，不以推测补齐 |

## 11. 本篇核心结论

沿 Python Attention Impl → custom op / C++ binding → CUDA/Triton kernel，理解线程层级、tiling、KV 访问和性能瓶颈。

必须牢牢记住：

- Python 层不是必然慢路径，主要成本要看数据搬运、kernel launch 和实际算子
- Prefill 通常有较大矩阵/序列并行；Decode 常因读取历史 KV 而更偏 memory-bound
- FlashAttention 的核心是 tiling + online softmax，避免物化完整 attention matrix
- Paged KV 访问增加间接寻址，block layout 和内存合并访问影响性能

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. 从 AttentionImpl 到 GPU Kernel 的软件栈
- 1.1 Python 层不等于慢路径
- 1.2 C++ Extension 的作用
- 2. CUDA 执行模型：Thread、Warp、Block、Grid
- 2.1 为什么要分层？
- 2.2 Thread Block 与 CTA
- 2.3 vLLM 阅读时的重点
- 3. Attention 数学：Kernel 优化的对象
- 3.1 为什么朴素 Attention 不够高效？
- 4. FlashAttention：Tiling 与 Online Softmax
- 4.1 Tiling
- 4.2 Online Softmax
- 4.3 FlashAttention 的性能收益从哪里来？
- 5. Prefill Kernel 与 Decode Kernel 的差异
- 5.1 Prefill
- 5.2 Decode
- 6. Paged KV 在 Kernel 中如何访问
- 6.1 读取历史 KV
- 6.2 写入当前 K/V
- 6.3 GQA / MQA
- 7. Memory Hierarchy：HBM、L2、Shared Memory、Registers
- 7.1 为什么 Decode 常常是 Memory Bound？
- 7.2 Register Pressure
- 7.3 Shared Memory
- 8. Occupancy 与 Latency Hiding
- 9. CUDA C++ 与 Triton：两种实现路径
- 9.1 CUDA C++
- 9.2 Triton
- 9.3 外部库
- 10. C++ Extension 与 Custom Operator

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `AttentionImpl.forward()` | 对应主流程第 1 阶段，详见第 3/4 节 | `csrc/` |
| 2 | `torch.ops.vllm.* custom operators` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/_custom_ops.py` |
| 3 | `C++ TORCH_LIBRARY / pybind registration` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 4 | `CUDA kernel launch wrappers` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/attention/` |
| 5 | `Triton kernel entrypoints` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/third_party/` |

## 附录 B：配套 SVG 资源

- `assets/11-cuda-kernels-architecture.svg`：子系统架构边界图。
- `assets/11-cuda-kernels-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
