# vLLM V1：Distributed：TP / PP / DP、Collective Communication 与跨节点执行（详细设计 LLD）

> 对应 HLD：`12-distributed.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

解释并行维度、rank/process group、collective、PP stage、DP 同步、MoE EP 与 KV transfer 的控制和数据路径。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![Distributed：TP / PP / DP、Collective Communication 与跨节点执行架构边界](assets/12-distributed-architecture.svg)

解释并行维度、rank/process group、collective、PP stage、DP 同步、MoE EP 与 KV transfer 的控制和数据路径。

### 1.1 主要源码入口

- [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)
- [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/)
- [`vllm/v1/executor/multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
- [`vllm/v1/worker/gpu/pp_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/pp_utils.py)
- [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer/)
- [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| ParallelConfig | 并行维度配置 |
| global rank/local rank/group rank | 不同作用域的 rank 标识 |
| ProcessGroup | TP/PP/DP/EP 等通信成员集合 |
| IntermediateTensors | PP stage 边界的中间激活 |
| Collective payload | AllReduce/AllGather/ReduceScatter/AllToAll 的张量数据 |
| KV transfer metadata | 远端 block、请求、传输完成状态和生命周期信息 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `ParallelConfig` | 1 | 以固定分支源码定义/调用点为准 |
| `parallel_state process-group accessors` | 2 | 以固定分支源码定义/调用点为准 |
| `MultiprocExecutor` | 3 | 以固定分支源码定义/调用点为准 |
| `collective_rpc()` | 4 | 以固定分支源码定义/调用点为准 |
| `dispatch_cg_and_sync_dp()` | 5 | 以固定分支源码定义/调用点为准 |
| `step_with_batch_queue()` | 6 | 以固定分支源码定义/调用点为准 |
| `KVConnector` | 7 | 以固定分支源码定义/调用点为准 |
| `GPUModelRunner` | 8 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![Distributed：TP / PP / DP、Collective Communication 与跨节点执行核心生命周期](assets/12-distributed-lifecycle.svg)

1. ParallelConfig 确定 TP/PP/DP 等并行规模与拓扑参数
2. distributed environment 初始化 global/local rank 与 process groups
3. Executor 根据 rank mapping 创建 Worker ranks
4. EngineCore per DP rank 驱动各自 Scheduler/Executor 工作流
5. TP ranks 在层内执行 shard 并通过 AllReduce/AllGather/ReduceScatter 协作
6. PP ranks 按 stage 执行层，并传递 IntermediateTensors
7. DP ranks 处理副本级请求分配与必要的执行同步/dummy batch
8. MoE EP 路径按 router 结果 dispatch token、expert compute、combine
9. KV Connector 在 Prefill/Decode 或远端 cache 之间协调 KV transfer
10. 结果聚合回 EngineCore，继续更新请求状态

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. EngineCore ↔ Executor：每个 DP execution context 的调度执行入口
2. Executor ↔ Worker ranks：进程拓扑和 RPC 分发
3. Worker ↔ ProcessGroup：模型层内 collective 与 stage 通信
4. PP batch queue ↔ EngineCore：in-flight batch 维持流水线利用率
5. KV Connector ↔ KVCacheManager/Worker：远端 KV 数据搬运与本地 block ownership 协调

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

- TP 是层内张量切分，PP 是层间 stage 切分，DP 是副本扩展，EP 是专家分布
- 同一个 global rank 在不同 group 中有不同 group-local rank
- NCCL 被调用不代表必然走 GPUDirect RDMA；要验证硬件/驱动/拓扑
- TP 对 collective latency/bandwidth 敏感；PP 对 stage activation transfer 和 pipeline bubble 敏感
- DP request routing 与 DP synchronization 是两个不同问题
- KV transfer 不等同于 TP/PP collective，数据对象和生命周期不同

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

1. [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)
2. [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/)
3. [`vllm/v1/executor/multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
4. [`vllm/v1/worker/gpu/pp_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/pp_utils.py)
5. [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer/)
6. [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

### 10.2 本地检索命令

1. `rg -n "class ParallelConfig|tensor_parallel_size|pipeline_parallel_size|data_parallel_size" vllm/config`
2. `rg -n "init_process_group|new_group|world_size|rank" vllm/distributed`
3. `追踪 MultiprocExecutor 的 rank mapping 和 Worker 启动`
4. `查看 pp_utils.py 的 IntermediateTensors send/recv 路径`
5. `查看 KV Connector backend 的 register/transfer/completion/release 生命周期`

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

解释并行维度、rank/process group、collective、PP stage、DP 同步、MoE EP 与 KV transfer 的控制和数据路径。

必须牢牢记住：

- TP 是层内张量切分，PP 是层间 stage 切分，DP 是副本扩展，EP 是专家分布
- 同一个 global rank 在不同 group 中有不同 group-local rank
- NCCL 被调用不代表必然走 GPUDirect RDMA；要验证硬件/驱动/拓扑
- TP 对 collective latency/bandwidth 敏感；PP 对 stage activation transfer 和 pipeline bubble 敏感

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. vLLM Distributed 在整体架构中的位置
- 1.1 EngineCore 与 Worker 的关系
- 1.2 为什么需要 Parallel State？
- 2. 三个主要并行维度：TP / PP / DP
- 2.1 Tensor Parallel（TP）
- 2.2 Pipeline Parallel（PP）
- 2.3 Data Parallel（DP）
- 2.4 三者可以组合
- 3. Rank 与 Process Group
- 3.1 Global Rank
- 3.2 Local Rank
- 3.3 Process Group
- 3.4 为什么不能只看 `rank`？
- 4. Collective Communication：TP 的核心通信模式
- 4.1 AllReduce
- 4.2 AllGather
- 4.3 ReduceScatter
- 4.4 Broadcast
- 4.5 Send / Recv
- 5. Pipeline Parallel：Stage 间数据流
- 5.1 IntermediateTensors
- 5.2 为什么需要 Batch Queue？
- 5.3 Pipeline Bubble
- 6. Data Parallel：多副本请求调度
- 6.1 DP Rank 与 EngineCore
- 6.2 DP Load Balancing
- 6.3 DP Synchronization
- 6.4 Dummy Batch
- 7. Multi-Node：跨节点执行与网络传输
- 7.1 拓扑的重要性

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `ParallelConfig` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/distributed/parallel_state.py` |
| 2 | `parallel_state process-group accessors` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/distributed/` |
| 3 | `MultiprocExecutor` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/executor/multiproc_executor.py` |
| 4 | `collective_rpc()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/pp_utils.py` |
| 5 | `dispatch_cg_and_sync_dp()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/distributed/kv_transfer/` |
| 6 | `step_with_batch_queue()` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/v1/engine/core.py` |
| 7 | `KVConnector` | 对应主流程第 7 阶段，详见第 3/4 节 | `vllm/v1/engine/core.py` |
| 8 | `GPUModelRunner` | 对应主流程第 8 阶段，详见第 3/4 节 | `vllm/v1/engine/core.py` |

## 附录 B：配套 SVG 资源

- `assets/12-distributed-architecture.svg`：子系统架构边界图。
- `assets/12-distributed-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
