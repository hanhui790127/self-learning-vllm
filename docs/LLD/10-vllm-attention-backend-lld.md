# vLLM V1：Attention Backend：Metadata、Backend 选择与 KV 访问（详细设计 LLD）

> 对应 HLD：`10-attention-backend.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

拆解 AttentionBackend/Impl/MetadataBuilder 抽象、后端能力匹配、KV block 映射与 Prefill/Decode attention 执行路径。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![Attention Backend：Metadata、Backend 选择与 KV 访问架构边界](assets/10-attention-backend-architecture.svg)

拆解 AttentionBackend/Impl/MetadataBuilder 抽象、后端能力匹配、KV block 映射与 Prefill/Decode attention 执行路径。

### 1.1 主要源码入口

- [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/)
- [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends/)
- [`vllm/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/attention/)
- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [`vllm/v1/worker/gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| AttentionBackend | 后端能力和类选择入口 |
| AttentionImpl | 实际 attention 算法实现接口 |
| AttentionMetadataBuilder | 从批次状态构建执行元数据 |
| AttentionMetadata | kernel 所需的序列边界、block table、slot mapping 等 |
| Block Table | 历史 KV 读取映射；Slot Mapping：当前 token 写入映射 |
| KVCacheSpec/layout/dtype | 描述 cache 形状、类型和物理布局约束 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `get_attn_backend()` / `AttentionBackend.get_name()` | 1 | 以固定分支源码定义/调用点为准 |
| `AttentionBackend.get_impl_cls()` | 2 | 以固定分支源码定义/调用点为准 |
| `AttentionBackend.get_builder_cls()` | 3 | 以固定分支源码定义/调用点为准 |
| `supports_compute_capability()` | 4 | 以固定分支源码定义/调用点为准 |
| `supports_dtype()` | 5 | 以固定分支源码定义/调用点为准 |
| `get_supported_head_sizes()` | 6 | 以固定分支源码定义/调用点为准 |
| `supports_block_size()` | 7 | 以固定分支源码定义/调用点为准 |
| `supported_kv_cache_layouts()` | 8 | 以固定分支源码定义/调用点为准 |
| `AttentionMetadataBuilder`（具体构建方法以各 Builder 子类定义为准） | 9 | 以固定分支源码定义/调用点为准 |
| `AttentionImpl.forward()` | 10 | 以固定分支源码定义/调用点为准 |
| `customize_spec()` | 11 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![Attention Backend：Metadata、Backend 选择与 KV 访问核心生命周期](assets/10-attention-backend-lifecycle.svg)

1. 配置/设备能力和模型 Attention 参数确定候选 backend
2. 按 compute capability、dtype、head size、block size、attention type、KV layout 等条件过滤
3. 选择 Backend，并取得对应 Impl 与 Metadata Builder 类
4. Model Runner prepare_attn() 提供 batch、sequence、block table、slot mapping 等上下文
5. Metadata Builder 将 Python 侧批次描述压缩为 kernel/backend 消费的数据结构
6. 模型 forward 调用统一 Attention layer / impl 接口
7. Impl 处理 KV 写入与 attention 计算，按 Prefill/Decode 选择对应路径
8. Backend 调用 CUDA/Triton/外部库实现并返回 attention output

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. Model Runner 提供当前 batch 与 KV 映射，Builder 负责构造 metadata
2. Model Attention layer 通过统一接口调用 Impl，不直接管理 Engine 请求
3. Backend 选择同时约束 Builder 与 Impl，避免 metadata/kernel 不匹配
4. KV Cache Manager 决定 block 资源，Attention Backend 消费 block 映射，不拥有分配策略
5. CUDA Graph/Forward Context 为 metadata 构造和执行提供运行时上下文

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

- Backend 不是单个 kernel 名称，而是能力声明、metadata builder 和实现的组合
- 不能只按 GPU 型号选后端；dtype、head size、block size、layout 等也影响支持性
- Block Table 用于读历史 KV，slot mapping 用于写当前 KV，两者不可互换
- Prefill 和 Decode 的 shape/访问模式不同，可能走不同 kernel 路径
- Metadata Builder 需要考虑 graph capture/replay 对静态形状和 buffer 的要求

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

1. [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/)
2. [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends/)
3. [`vllm/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/attention/)
4. [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
5. [`vllm/v1/worker/gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)

### 10.2 本地检索命令

1. `rg -n "class .*AttentionBackend|class .*AttentionImpl|class .*MetadataBuilder" vllm/v1/attention vllm/attention`
2. `查找 supports_* 能力函数与 backend registry/selector`
3. `从 ModelRunner.prepare_attn() 追踪 metadata build 调用`
4. `从模型 Attention layer forward 追踪 Impl.forward() 到 CUDA/Triton op`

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

拆解 AttentionBackend/Impl/MetadataBuilder 抽象、后端能力匹配、KV block 映射与 Prefill/Decode attention 执行路径。

必须牢牢记住：

- Backend 不是单个 kernel 名称，而是能力声明、metadata builder 和实现的组合
- 不能只按 GPU 型号选后端；dtype、head size、block size、layout 等也影响支持性
- Block Table 用于读历史 KV，slot mapping 用于写当前 KV，两者不可互换
- Prefill 和 Decode 的 shape/访问模式不同，可能走不同 kernel 路径

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. Attention Backend 在整体系统中的位置
- 1.1 为什么需要 Backend 抽象？
- 2. Backend 的接口职责
- 2.1 Backend / Impl / Builder 的关系
- 3. Backend 选择：为什么不是简单按 GPU 型号选一个？
- 3.1 设备能力
- 3.2 Tensor dtype
- 3.3 Head Size / Head Size V
- 3.4 Block Size
- 3.5 Attention Type
- 3.6 KV Cache Layout
- 4. Attention Metadata：为什么需要单独构建？
- 4.1 Metadata Builder 的职责
- 4.2 为什么不让 Kernel 自己读取 Python Request？
- 5. Paged KV：Block Table 与 Slot Mapping
- 5.1 逻辑 token block 到物理 block
- 5.2 Slot Mapping
- 5.3 Attention 为什么既需要 Block Table 又需要 Slot Mapping？
- 6. Attention Layer：模型 forward 中的统一调用点
- 6.1 KV Cache 写入与 Attention 计算
- 6.2 Prefix Cache 命中
- 7. Prefill 与 Decode 的 Attention 差异
- 7.1 Prefill
- 7.2 Decode
- 7.3 Backend 可能有不同 kernel 路径
- 8. MLA / Sparse / Sliding Window / Cross Attention
- 8.1 MLA
- 8.2 Sparse Attention
- 8.3 Sliding Window
- 8.4 Cross Attention

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `get_attn_backend()` / `AttentionBackend.get_name()` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 2 | `AttentionBackend.get_impl_cls()` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/v1/attention/backends/` |
| 3 | `AttentionBackend.get_builder_cls()` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/attention/` |
| 4 | `supports_compute_capability()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/model_runner.py` |
| 5 | `supports_dtype()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |
| 6 | `get_supported_head_sizes()` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |
| 7 | `supports_block_size()` | 对应主流程第 7 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |
| 8 | `supported_kv_cache_layouts()` | 对应主流程第 8 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |
| 9 | `AttentionMetadataBuilder`（具体构建方法以各 Builder 子类定义为准） | 对应主流程第 9 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |
| 10 | `AttentionImpl.forward()` | 对应主流程第 10 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |
| 11 | `customize_spec()` | 对应主流程第 11 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/attn_utils.py` |

## 附录 B：配套 SVG 资源

- `assets/10-attention-backend-architecture.svg`：子系统架构边界图。
- `assets/10-attention-backend-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
