# vLLM V1：Attention Backend：Metadata、Backend 选择与 KV 访问（详细设计 LLD · 深化修订版）

> 对应 HLD：`10-attention-backend.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 把模型层的 attention 语义映射到适配设备、dtype、head size、KV layout 与 attention type 的实现后端。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Attention Backend：Metadata、Backend 选择与 KV 访问架构图](assets/10-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
- [vllm/v1/attention/backends/registry.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/registry.py)
- [vllm/v1/attention/layer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/layer.py)
- [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['AttentionBackend', 'AttentionImpl', 'AttentionMetadataBuilder'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | AttentionBackend；AttentionImpl；AttentionMetadataBuilder；AttentionMetadata；KVCacheSpec；block_table；slot_mapping；query_start_loc；seq_lens；ForwardContext | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `AttentionBackend` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionImpl` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionMetadataBuilder` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionMetadata` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVCacheSpec` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `block_table` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `slot_mapping` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `query_start_loc` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `seq_lens` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ForwardContext` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

### 2.1 数据合同检查法

对每个跨模块对象，必须回答：

- **谁构造？** 是 API 层、EngineCore、Scheduler、Worker 还是 Model Runner？
- **谁修改？** 哪些字段会在 step 间变化？是否有 CPU/GPU 两份状态？
- **谁消费？** 下游按 request ID、index、block ID、rank 还是 Tensor shape 对齐？
- **何时失效？** 请求完成、抢占、取消、异常、graph replay 或 connector transfer 完成后，哪些引用要释放？
- **是否跨边界？** 进程间传递是否序列化；设备间传递是否通过 Tensor/IPC/collective；跨节点是否依赖 transport。

## 3. 关键入口 API 与功能函数：逐函数拆解

下表按运行时逻辑顺序排列。它是阅读路线，不意味着所有分支都形成单一同步调用栈。

| 顺序 | API / 功能函数 | 职责与输入输出 | 源码入口 |
|---:|---|---|---|
| 1 | Attention backend selection/factory 路径（以 registry/abstract 实现为准） | 根据设备能力、dtype、head size、block size、attention type 和 layout 选择实现。 | [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py) |
| 2 | `AttentionBackend.get_builder_cls()` | 提供 metadata builder 类型。 | 见 §1.1 源码入口地图 |
| 3 | `AttentionMetadataBuilder.build()` | 把 batch/request 视图转为 kernel 可消费的紧凑 metadata。 | 见 §1.1 源码入口地图 |
| 4 | `AttentionImpl.forward()` | 执行 KV 写入与 attention 计算的后端实现入口。 | 见 §1.1 源码入口地图 |
| 5 | `Attention.forward()` | 模型层统一入口，使用 forward context 中的 KV cache 与 metadata。 | 见 §1.1 源码入口地图 |
| 6 | `set_forward_context()` | 把本轮 metadata、slot mapping、cache 与运行模式注入上下文。 | 见 §1.1 源码入口地图 |
| 7 | `customize_spec()` | 按后端约束调整 KV cache spec/layout 等配置。 | 见 §1.1 源码入口地图 |

### 3.1 入口函数的统一阅读模板

对表中每个函数，在本地源码逐项记录：

1. 函数定义、调用者和调用条件；
2. 参数类型、关键字段与默认值；
3. 前置状态/资源条件；
4. 主要分支与下游调用；
5. 返回对象、side effect 与状态更新；
6. 异常、取消、资源不足或超时路径；
7. 同步/异步语义以及完成通知来源。

### 3.2 本篇最关键的调用链

```text
模型 Attention layer -> backend capability selection -> metadata builder -> block/slot mapping -> KV cache write -> attention kernel dispatch -> output projection
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Attention Backend：Metadata、Backend 选择与 KV 访问主流程图](assets/10-02-main-flow.svg)

### 4.1 Backend/Impl/Builder 三角色
Backend 是能力与实现族的抽象入口，提供支持能力和 builder/impl 类型；Impl 承担具体 attention 运算实现；Builder 将本轮 InputBatch、block table、seq lens 等信息整理成后端所需 metadata。选择 backend 与构造 metadata 是两个不同阶段。

### 4.2 Backend selection 的约束
候选实现必须同时满足设备 compute capability、query/key/value dtype、head size、block size、attention type、KV cache layout、MLA/sparse/sliding-window 等能力。不能简单认为“某 GPU 默认用 FlashAttention”；真实选择受配置、安装的 kernel、模型结构和 cache spec 共同约束。

### 4.3 Metadata 的必要性
Python Request 对象结构动态、字段多且不适合 kernel 直接消费。Builder 把它转换成紧凑 tensor/标量元数据，例如 query_start_loc、seq_lens、block_table、slot_mapping、context lengths 等。这样 kernel 只处理规整的设备数据，减少 Python 解释和动态分支。

### 4.4 KV 读写路径
Attention layer 在 forward context 中拿到当前层 KV cache；先按 slot mapping 写入新 K/V，再由 attention impl 根据 block table 和 seq_lens 读取历史 K/V 并计算 attention。Prefix hit 只改变 block table 指向，不改变 attention 数学语义。

### 4.5 Graph 与 metadata 稳定性
CUDA Graph 捕获/重放要求 buffer 地址、shape 和执行路径受控。Builder 可能需要预分配/填充 metadata buffer，避免每次请求创建动态对象或改变内存布局。分析 graph bug 时同时检查 metadata 内容与 buffer 生命周期。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 模型 Attention layer | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | backend capability selection | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | metadata builder | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | block/slot mapping | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | KV cache write | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | attention kernel dispatch | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | output projection | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Attention Backend：Metadata、Backend 选择与 KV 访问协作闭环](assets/10-03-collaboration.svg)

### 5.1 与相邻子系统的协作

| 协作者 | 交互内容 | 需要明确的边界 |
|---|---|---|
| 上游子系统 | 请求/状态/执行计划输入 | 不重复承担上游职责；确认数据已经规范化 |
| 本层 | 核心算法、状态维护与执行协调 | 明确唯一状态 owner 和提交点 |
| 下游子系统 | 执行、通信、存储或结果处理 | 明确异步完成、错误传播和资源归还 |
| 可观测性/测试 | 事件、计数器、trace、断言 | 指标应能关联 request/step/rank/device |

### 5.2 提交路径与完成路径必须分开画

提交路径回答“工作何时被接受并派发”；完成路径回答“工作何时真正结束并允许状态推进/资源复用”。如果存在 Future、IPC、GPU stream、NCCL collective 或 KV transfer，至少要画出提交、执行、完成通知三个时点。

## 6. 状态机、并发与资源生命周期

### 6.1 状态 owner

本篇重点对象：`AttentionBackend；AttentionImpl；AttentionMetadataBuilder；AttentionMetadata；KVCacheSpec；block_table；slot_mapping；query_start_loc；seq_lens；ForwardContext`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

### 6.2 并发边界

- **asyncio**：协程让出控制权的位置与同步 CPU 工作的位置不同；
- **线程池**：只有显式 executor/thread dispatch 才能说明工作转移到线程；
- **进程/IPC**：消息提交与 worker 实际执行分离；
- **GPU**：kernel launch、stream dependency、event/synchronize 与 CPU 返回时点不同；
- **分布式**：collective 必须满足 group 成员和调用顺序一致；
- **资源**：任何 block/buffer 复用都必须晚于最后一个消费者完成。

### 6.3 资源生命周期表

| 资源 | 创建/分配 | 使用者 | 释放条件 | 过早释放风险 |
|---|---|---|---|---|
| 请求状态 | 请求接纳 | Engine/Scheduler/Worker | finish/abort/异常清理完成 | stale request/index 复用 |
| 执行对象 | 调度/派发 | Executor/Worker | Future/执行完成 | 丢失异常或覆盖在途结果 |
| 设备 buffer/cache | 初始化/分配 | GPU kernel/模型层 | stream 完成且无引用 | use-after-free/数据污染 |
| 通信资源 | group/process 初始化 | rank/worker | 所有相关调用结束 | collective hang/进程泄漏 |

## 7. 异常、取消、抢占与回收

本篇需要逐条沿源码验证的故障场景：

1. 初始化中途失败：已创建的 worker、process group、buffer 是否清理；
2. 执行阶段抛异常：异常如何从 Worker/Executor 传播到 EngineCore/前端；
3. 请求取消：前端取消是否只停止输出，还是进一步触发 Engine abort 和资源释放；
4. 资源不足：是可恢复的延后/抢占，还是请求级错误；
5. 乱序/重复结果：是否存在 request ID、step ID 或 rank 对齐保护；
6. shutdown：是否等待 in-flight 工作完成，如何关闭队列/进程/通信组。

## 8. 性能分析与可观测性

| 维度 | 需要采集 | 诊断目标 |
|---|---|---|
| 延迟 | queue wait、prepare、dispatch、execution、wait、postprocess | 区分排队、CPU、GPU 与通信时间 |
| 吞吐 | requests/s、tokens/s、batch tokens、active requests | 判断预算/批处理是否充分 |
| 资源 | block free/used、cache hit/evict、显存、buffer occupancy | 识别容量瓶颈与碎片/回收问题 |
| 并发 | Future pending、queue depth、in-flight batch、rank skew | 识别背压与慢 rank |
| 正确性 | stale output、abort、preempt、allocation failure、kernel error | 识别状态错乱和边界竞态 |

**常见误判：** 把 Future wait 全部算作 GPU kernel 时间；把 cache hit 当成无计算成本；把 block 数当作实际显存字节数；把所有通信都归因于 RDMA/NCCL。

## 9. 从 Linux 内核/系统软件视角理解

可用内核开发经验理解对象所有权、状态机、队列、资源池、引用计数、异步完成、故障传播与 teardown。但类比只帮助建立思维模型：vLLM Scheduler 不是 CFS；KV block 不是 CPU page；CUDA stream 不是 CPU thread；NCCL collective 不是普通 socket RPC。需要从 vLLM 实际代码确认每个语义。

## 10. 源码阅读与验证路线

### 10.1 推荐阅读顺序

1. [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
2. [vllm/v1/attention/backends/registry.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/registry.py)
3. [vllm/v1/attention/layer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/layer.py)
4. [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
5. [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)

### 10.2 本地检索命令

```bash
rg -n "get_attn_backend|get_builder_cls|build|forward|forward" vllm/
rg -n "class .*|def .*" vllm/v1/attention/backends/abstract.py vllm/v1/attention/backends/registry.py vllm/v1/attention/layer.py vllm/v1/worker/gpu_model_runner.py vllm/v1/attention/backends/
```

### 10.3 建议验证场景

固定同一模型输入，切换 backend/dtype/block size；检查选择原因、metadata 形状、KV layout 和数值一致性；区分 builder 开销与 kernel 时间。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

把模型层的 attention 语义映射到适配设备、dtype、head size、KV layout 与 attention type 的实现后端。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| Attention backend selection/factory 路径（以 registry/abstract 实现为准） | 根据设备能力、dtype、head size、block size、attention type 和 layout 选择实现。 | [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py) |
| `AttentionBackend.get_builder_cls()` | 提供 metadata builder 类型。 | 见 §1.1 源码入口地图 |
| `AttentionMetadataBuilder.build()` | 把 batch/request 视图转为 kernel 可消费的紧凑 metadata。 | 见 §1.1 源码入口地图 |
| `AttentionImpl.forward()` | 执行 KV 写入与 attention 计算的后端实现入口。 | 见 §1.1 源码入口地图 |
| `Attention.forward()` | 模型层统一入口，使用 forward context 中的 KV cache 与 metadata。 | 见 §1.1 源码入口地图 |
| `set_forward_context()` | 把本轮 metadata、slot mapping、cache 与运行模式注入上下文。 | 见 §1.1 源码入口地图 |
| `customize_spec()` | 按后端约束调整 KV cache spec/layout 等配置。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/10-01-architecture.svg`：架构边界与状态归属。
- `assets/10-02-main-flow.svg`：主流程阶段图。
- `assets/10-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 10｜Attention Backend：Metadata、Backend 选择与 KV 访问

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Attention Backend 接口：** [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)  
> **Backend 目录：** [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)  
> **Backend 选择与工具：** [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)、[`backends/utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/utils.py)  
> **Model Runner 调用点：** [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)

本篇承接第 08 篇 `prepare_attn()`，解释 vLLM V1 的 Attention Backend 如何把统一的请求 / KV 信息转化为具体 Attention kernel 可消费的 metadata，并根据设备、dtype、head size、KV cache layout 和 block size 等条件选择可用实现。

**核心区分：**
- Attention Layer：模型计算图中的 Attention 模块；
- Attention Backend：选择具体实现、声明能力、提供 metadata builder；
- Attention Impl：具体实现前向计算的 Python / Triton / CUDA 调用层；
- Attention Metadata：本轮 batch 的序列长度、block table、query offset 等运行时描述；
- Kernel：真正执行 GPU 计算的底层算子。

---

## 1. Attention Backend 在整体系统中的位置


Model Runner 在每轮执行中已经准备好 InputBatch、BlockTables 和 Slot Mappings。ModelState / metadata builder 根据这些信息生成 Attention Metadata，Attention Layer 调用对应 Backend Impl，最后由 kernel 完成 KV 写入和 attention 计算。

### 1.1 为什么需要 Backend 抽象？

不同硬件和不同模型参数组合，适合的 Attention kernel 可能不同：

- NVIDIA GPU 上可能使用 FlashAttention、FlashInfer 或 Triton 路径；
- AMD GPU 有 ROCm / AITER 等实现；
- 不同 head size、dtype、KV cache dtype 对 kernel 的支持范围不同；
- MLA、Sparse Attention、Sliding Window、Cross Attention 等有不同的数据布局和计算约束；
- 不同 backend 对 block size、KV cache layout、head size 等有特定要求。

如果模型代码直接绑定一个 kernel，就很难适配不同硬件和模型配置。

Backend 抽象把“选择哪个实现”和“如何准备该实现需要的 metadata”从模型结构中分离出来。

---

## 2. Backend 的接口职责

Attention Backend 接口通常需要提供以下能力：

| 接口 / 能力 | 作用 |
|---|---|
| `get_name()` | Backend 名称 |
| `get_impl_cls()` | 返回具体 Attention Impl 类 |
| `get_builder_cls()` | 返回 metadata builder 类 |
| `get_supported_head_sizes()` | 支持的 head size |
| `supports_dtype()` | 支持的 activation dtype |
| `supports_kv_cache_dtype()` | 支持的 KV cache dtype |
| `supports_block_size()` | 支持的 kernel block size |
| `supports_attn_type()` | 支持的 attention type |
| `supported_kv_cache_layouts()` | 支持的 KV cache layout |
| `supports_sliding_window()` | 是否支持 sliding window |
| `supports_compute_capability()` | 设备能力约束 |
| `supports_combination()` | 判断一组参数组合是否可用 |
| `customize_spec()` | 按 backend 要求调整 KV cache spec |

具体接口会随固定分支版本有所变化，阅读时以该分支 `backend.py` 为准。

### 2.1 Backend / Impl / Builder 的关系

```text
AttentionBackend
   │
   ├─ get_impl_cls()
   │       └─ AttentionImpl
   │
   └─ get_builder_cls()
           └─ AttentionMetadataBuilder
```

Backend 是能力和工厂入口；Impl 负责计算；Builder 负责将当前 batch 的输入元数据变成 Impl 需要的 runtime metadata。

---

## 3. Backend 选择：为什么不是简单按 GPU 型号选一个？


Backend 选择需要综合多个约束。

### 3.1 设备能力

包括：

- device type；
- compute capability；
- 平台特性；
- 可用 CUDA / HIP / Triton kernel；
- 相关 runtime / dependency 是否存在。

### 3.2 Tensor dtype

Activation dtype 与 KV cache dtype 是不同维度：

- activation 可能是 FP16 / BF16 / FP32；
- KV cache 可能使用 auto、FP8 等不同存储格式。

某个 backend 支持 BF16 activation，不代表它支持所有 FP8 KV cache 格式。

### 3.3 Head Size / Head Size V

Attention backend 可能要求 Q/K head size 满足特定集合。有些实现还允许 V head size 与 K head size 不同，因此会有独立能力检查。

### 3.4 Block Size

Paged KV 的 block size 需要与 kernel 的读写粒度匹配。

某个 kernel 可能要求固定 block size，另一个 kernel 可能支持若干离散值或 `MultipleOf(N)`。Framework block size 与 kernel block size 的约束还可能通过 hybrid block 或 block packing 方式协调。

### 3.5 Attention Type

至少要区分：

- Decoder causal attention；
- Encoder-only attention；
- Encoder-decoder cross attention；
- MLA；
- Sparse attention；
- Sliding window 等特定语义。

一个 backend 即使支持常见 decoder attention，也不意味着支持 cross attention 或 sparse MLA。

### 3.6 KV Cache Layout

KV cache layout 决定 K/V 数据在物理 Tensor 中的维度顺序和组织方式。Backend 必须能正确解释这种 layout，不能只凭相同 dtype 就认为兼容。

---

## 4. Attention Metadata：为什么需要单独构建？

Attention kernel 需要的不只是 Q、K、V Tensor。对于变长请求和 paged KV，还需要大量运行时信息：

- 当前 batch 的 request 数；
- 每个 request 的 query token 数；
- `query_start_loc`；
- `seq_lens`；
- block table；
- slot mapping；
- causal / sliding window 参数；
- prefix cache / speculative token 相关边界；
- context parallel 的局部长度；
- encoder / decoder 的序列信息；
- KV cache group 与 layer 维度信息。

这些信息由 Attention Metadata 表达。

### 4.1 Metadata Builder 的职责

Builder 根据当前 InputBatch、BlockTables、SlotMappings 和 backend 类型，构造对应 backend 的 metadata。

不同 backend 的 kernel 需要的数据结构不一样，因此 builder 也可以是 backend-specific。

### 4.2 为什么不让 Kernel 自己读取 Python Request？

Kernel 不能直接理解 Python Request 对象、字典或 Scheduler 队列。必须先将这些信息转换为设备可访问的 Tensor / 索引结构。

这就是 Model Runner / ModelState / Metadata Builder 的价值：在进入 GPU kernel 前，把请求级控制信息变成适合设备执行的数据结构。

---

## 5. Paged KV：Block Table 与 Slot Mapping


第 05 篇已经介绍 KV Cache Manager 如何分配 blocks。本篇从 Attention 视角解释它们如何被访问。

### 5.1 逻辑 token block 到物理 block

假设 block size = 16：

```text
Token position:       0 ... 15 | 16 ... 31 | 32 ... 47
Logical block index:       0    |     1     |     2
Physical block ID:        17    |    42     |    11
```

逻辑上连续的 token block 可以映射到不连续的物理 block。Attention kernel 通过 block table 查找正确的 K/V 数据。

### 5.2 Slot Mapping

本轮新 token 的 K/V 需要写入某个物理 block 的 slot。

简化公式：

\[
\text{slot} =
\text{physical\_block\_id}\times\text{block\_size}
+\text{offset}
\]

其中：

\[
\text{logical\_block} =
\left\lfloor\frac{\text{token\_position}}{\text{block\_size}}\right\rfloor
\]

\[
\text{offset} =
\text{token\_position}\bmod\text{block\_size}
\]

真实实现还会考虑多 KV groups、不同 cache layout、层映射和并行分片。

### 5.3 Attention 为什么既需要 Block Table 又需要 Slot Mapping？

- Block Table：用于找到请求历史 token 的物理 KV blocks；
- Slot Mapping：用于把当前新 token 的 K/V 写到正确物理位置。

一个偏向历史读取，一个偏向当前写入，但两者共同保证 Paged KV 的正确访问。

---

## 6. Attention Layer：模型 forward 中的统一调用点

模型中的 Attention layer 通常接收 query、key、value，并通过 Attention backend 完成：

1. 处理 K/V cache 写入；
2. 根据当前 metadata 读取历史 KV；
3. 执行 attention；
4. 返回 attention output。

它把模型结构与具体 backend 实现分离开来。模型代码只需要构造 Attention layer 并在 forward 中调用它，不必为每种硬件写一套独立 Transformer block。

### 6.1 KV Cache 写入与 Attention 计算

在常见 causal attention 中，本轮输入 token 的 K/V 会写入对应 KV cache slots，然后 attention 计算根据 query 和历史 KV 做加权聚合。

部分 backend 将 KV cache update 与 attention forward 融合；另一些实现可能通过单独的 cache update kernel 完成写入。

所以不能假设所有 backend 的 K/V 写入都发生在完全相同的函数或 kernel 中。

### 6.2 Prefix Cache 命中

Prefix Cache 命中的历史 KV 已经存在于 block table 指向的物理 blocks 中。Attention 计算可以直接读取这些 blocks，而不需要重算全部历史 K/V。

但当前 token 的新 K/V 仍需按本轮 slot mapping 写入。

---

## 7. Prefill 与 Decode 的 Attention 差异

### 7.1 Prefill

Prefill 一般有较长 query，涉及多个新 token 的并行计算。Attention kernel 需要处理：

- query start offsets；
- 变长 query；
- prompt 的 causal mask；
- prefix cache 已有上下文；
- chunked prefill 的 context 边界。

### 7.2 Decode

Decode 通常每个请求每轮只产生少量 query token，但需要访问较长的历史 KV。

其性能往往更容易受到 KV cache 带宽、block table 访问、kernel launch 和小 batch 效率影响。

### 7.3 Backend 可能有不同 kernel 路径

同一个 backend 可能针对 Prefill 和 Decode 使用不同 kernel 或不同 metadata 路径。Backend 不一定等于单个 kernel 函数。

---

## 8. MLA / Sparse / Sliding Window / Cross Attention

### 8.1 MLA

Multi-head Latent Attention 的缓存表示与传统 K/V head layout 不同。Backend 可能需要专门的 KV cache spec、压缩表示或不同 attention kernel。

### 8.2 Sparse Attention

Sparse Attention 不一定读取完整历史 KV，而是根据稀疏索引、选择器或模型策略访问部分 token / block。其 metadata 通常还包含 sparse index / selected block 等信息。

### 8.3 Sliding Window

Sliding Window Attention 只需要读取窗口范围内的历史 KV。Backend 必须正确应用窗口边界，Manager 则负责在安全条件下释放窗口之外的 block。

### 8.4 Cross Attention

Cross Attention 的 Query 来自 decoder，而 K/V 来自 encoder 输出。它与 self-attention 的 K/V 产生时机和 cache 生命周期不同，因此 backend 必须明确支持对应 AttentionType。

---

## 9. KV Cache Dtype / Layout 与 Kernel 约束

### 9.1 KV Cache dtype

KV cache 可以使用低精度存储以减少显存占用和带宽消耗。量化 KV cache 需要 scale / quantization metadata，并且 backend 必须支持对应 dtype。

### 9.2 Layout

Layout 决定 K/V 的维度组织。不同 backend 可能要求：

- block 维度在前；
- head 维度在前；
- K/V 交错或分开；
- 对 MLA 使用特殊 packed layout。

### 9.3 `customize_spec()`

某些 backend 的 kernel 要求特定的 KV page packing。Backend 可以通过 `customize_spec()` 调整 KV cache spec，使 framework 的分配和 kernel 的读写布局保持一致。

这说明 Backend 不只是选择一个 kernel，它还可能影响 KV cache 的资源规格。

---

## 10. 与 CUDA Graph / Forward Context 的关系

Model Runner 会在每轮执行前选择 eager / piecewise / full CUDA Graph 路径，并构建 forward context。

Attention Metadata 通常需要与当前 batch shape 和 graph capture / replay 条件兼容。

### 10.1 为什么 Metadata Builder 需要考虑 CUDA Graph？

Full graph replay 要求输入地址和 metadata buffer 的组织方式符合 capture 约束。若每轮动态创建不稳定的 metadata Tensor，可能破坏 graph replay 的正确性或性能。

因此 Model Runner 会准备可复用 buffer，metadata builder 负责将当前 batch 数据写入适当的结构。

### 10.2 Forward Context

模型 Attention layer 在 forward 时可以通过 forward context 获取本轮 attention metadata、slot mapping 和其他执行信息。

这让模型结构与本轮 batch 的具体调度信息解耦。

---

## 11. 性能分析：Attention Backend 看什么

| 指标 / 现象 | 可能瓶颈 | 检查方向 |
|---|---|---|
| Prefill 慢 | 长序列 attention 计算量、kernel 路径、mask / metadata | Prefill backend / query shape |
| Decode TPOT 高 | KV bandwidth、block gather、kernel launch | Decode backend / block table |
| Backend fallback | dtype / head size / block size 不兼容 | supports_* 能力检查 |
| CUDA Graph 不命中 | batch shape / metadata 动态性 | graph eligibility / metadata buffers |
| KV cache 带宽高 | 历史 KV 读取量大、layout 不理想 | cache dtype / layout / sequence length |
| 多模态 attention 慢 | cross attention / encoder metadata | AttentionType / encoder cache |
| Sliding Window 内存未下降 | block 生命周期或异步安全边界 | KV manager / processed token |

---

## 12. 从 Linux 内核 / RDMA 视角理解 Attention Backend

| vLLM 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| Backend registry | 设备能力匹配 / 驱动选择 | 不是 Linux bus driver model |
| supports_* | 硬件能力与参数约束检查 | 不是 ioctl capability |
| Metadata Builder | 设备命令描述符准备 | 不是硬件 DMA descriptor |
| Block Table | 逻辑到物理资源映射 | 不是 CPU 页表 |
| Slot Mapping | 设备写入地址映射 | 不是 DMA address translation |
| Attention Impl | 算法执行适配层 | 不等于底层 kernel |
| Kernel | GPU 设备算子 | 不等于 CPU kernel |

你可以把 Backend 看成“算法实现与设备能力之间的适配层”，Metadata Builder 则把上层请求和 KV 资源状态转化为 kernel 能够消费的运行时描述。

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：从 `prepare_attn()` 看 Model Runner 如何构建 attention metadata。
2. [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)：理解 Backend / Impl / Metadata Builder 接口。
3. [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)：理解 backend selection。
4. [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)：选一个平台 backend 深入。
5. [`model_executor/layers/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers/attention)：理解模型 Attention layer 如何调用 backend。
6. [`gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)：理解 backend 初始化与 KV cache / attention 相关工具。
7. [`gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)：理解物理 block mapping。

### 13.1 关键入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `GPUModelRunner.prepare_attn` | 由 InputBatch 准备 block table / slot mapping | 见 §1.1 源码入口地图 |
| `ModelState.prepare_attn` | 构造模型 / backend 相关 metadata | 见 §1.1 源码入口地图 |
| `AttentionBackend` | Backend 能力与实现接口 | 见 §1.1 源码入口地图 |
| `get_attn_backend` | 根据配置选择 backend | 见 §1.1 源码入口地图 |
| `AttentionMetadataBuilder` | 构建运行时 metadata | 见 §1.1 源码入口地图 |
| `AttentionImpl` | 实现 attention 前向 | 见 §1.1 源码入口地图 |
| `Attention` layer | 模型 forward 中的统一 Attention 调用层 | [attention/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers/attention) |
| `build_slot_mappings_by_layer` | 按层构造 slot mapping | 见 §1.1 源码入口地图 |

> 行号策略：本篇已核对固定分支 Model Runner 中 `prepare_attn()` 的调用链；Backend interface / selector 文件的 Blob 页面本轮未能稳定读取，因此不标注未经确认的行号。

---

## 14. 本篇总结

Attention Backend 的完整主链可以记成：

```text
GPUModelRunner
     │
     ▼
InputBatch + BlockTables + SlotMappings
     │
     ▼
ModelState / Metadata Builder
     │
     ▼
Attention Metadata
     │
     ▼
Attention Layer
     │
     ▼
Backend Selection / AttentionImpl
     │
     ▼
Attention Kernel
     │
     ├─ 写入当前 K/V
     ├─ 按 Block Table 读取历史 KV
     └─ 计算 Attention Output
```

请记住：

1. Backend 不是 kernel 本身，它声明能力并提供 Impl / Builder。
2. Metadata Builder 把请求级信息转换成 backend-specific runtime metadata。
3. Block Table 解决历史 KV 的物理读取映射；Slot Mapping 解决新 K/V 的写入位置。
4. Backend 选择必须同时考虑设备、dtype、head size、block size、attention type 和 KV layout。
5. Prefill / Decode、MLA / Sparse、Sliding Window / Cross Attention 可能走不同 backend 或 kernel 路径。

**下一篇：11｜CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子。**

