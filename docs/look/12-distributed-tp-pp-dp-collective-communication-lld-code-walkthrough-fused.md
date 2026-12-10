# 12｜Distributed：TP / PP / DP、Collective Communication 与跨节点执行：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 12  
> **源码基准：** [hanhui790127/vllm-v0.35.0-study](https://github.com/hanhui790127/vllm-v0.35.0-study)，固定分支 `v0.35.0-study`  
> **融合原则：** 保留原始设计文档与源码走读文档的全部正文；在前部增加本章专属的设计—实现映射、执行链、状态 owner 与异步边界说明。  
> **阅读边界：** 本篇新增融合层不代表所有历史行号均已重新进行源码认证；未经当前分支实际核验的行号不标记为“已验证”。

## 0. 如何阅读本篇

本篇不是把 LLD 与代码走读简单并排。阅读顺序采用：**设计问题 → 子系统边界 → 运行时执行链 → 对象/状态变化 → 源码落点 → 原文证据**。

- **LLD 视角：** 回答为什么需要该子系统、职责边界在哪里、输入输出合同是什么、状态由谁拥有、有哪些资源与并发约束。
- **源码走读视角：** 回答固定版本中由哪些类/函数承载这些责任、执行顺序是什么、数据如何转换、返回值由谁消费。
- **融合视角：** 将设计责任映射到真实执行路径，并区分直接函数调用、队列/IPC 交接、Future 等待和设备异步执行。

原始 LLD 与源码走读正文均在文末附录完整保留。融合正文负责建立两份材料之间的映射，不以摘要替代原文。

## 1. 本章设计问题与系统定位

**本章核心问题：** 一个逻辑模型如何被映射到多个 GPU / 进程 / 节点，模型执行中的张量分片、阶段传递与数据并行请求如何协同？

**设计关注点：** 从 rank 拓扑与 process group 出发，解释 TP、PP、DP 如何映射到 Executor/Worker 进程，并追踪 collective 与 pipeline handoff 的通信边界。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **拓扑配置** | ParallelConfig / Executor | 定义并行维度、worker 数量与 rank 布局 |
| **进程身份** | global rank / local rank | 区分全局进程与节点内设备编号 |
| **通信域** | ProcessGroup / parallel state | 定义哪些 rank 参与 collective |
| **张量切分** | Tensor Parallel | 在多个 rank 间切分线性层/attention 计算 |
| **阶段流水** | Pipeline Parallel | 跨 stage 传递激活与调度执行 |
| **副本并行** | Data Parallel | 多个模型副本分担请求负载 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. Engine / Executor 根据并行配置建立 worker 拓扑
2. Distributed 初始化 rank、local rank 与 process group
3. TP 将模型权重/张量计算切分到多个 rank
4. 执行过程中通过 all-reduce / all-gather / reduce-scatter 等 collective 协调结果
5. PP 将模型层划分为多个 stage 并传递中间激活
6. DP 组织多个副本处理不同请求或数据分片
7. Worker / Model Runner 在各 rank 上执行本地模型段
8. 通信结果汇合后继续 forward 或返回 EngineCore

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** Parallel State 持有进程组与并行拓扑；每个 Worker 持有本地 rank/device 执行上下文；模型分片和 pipeline stage 属于模型执行布局；请求调度状态仍由 EngineCore/Scheduler 管理。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

ProcessGroup collective 是多 rank 同步通信，不是普通函数内部的本地数据传递；PP stage 间激活传输也不同于 TP collective。网络传输、CUDA stream 和进程调度可能共同决定实际完成时点。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 TP、PP、DP 当成同一种并行机制
- 混淆 global rank、local rank 与 device ordinal
- 把 collective 当作单进程函数调用
- 忽略通信域成员顺序、同步与故障传播

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)
- [`vllm/distributed/communication_op.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/communication_op.py)
- [`vllm/v1/executor/multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
- [`vllm/v1/worker/gpu_worker.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)
- [`vllm/v1/worker/gpu_model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/kv_transfer/)
- [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
- [`vllm/v1/worker/gpu/pp_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/pp_utils.py)
- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 固定分支源码审计补充：ProcessGroup 拓扑、Collective 与 P2P Tensor Transport

> 本节以 `vllm/distributed/parallel_state.py` 和 `communication_op.py` 为固定分支证据。分布式模块不只是调用 `torch.distributed` 的薄封装：它负责建立 WORLD 与模型并行子组、管理 rank 语义、选择 device communicator、注册编译可见的 custom ops，并维护异步 P2P 发送的 buffer 生命周期。

### 9.1 两阶段初始化：先 WORLD，再 TP/PP/DP 等模型并行子组

`init_distributed_environment()` 先建立全局 distributed environment。启用多节点或 DP 时，它根据 `data_parallel_rank` 调整 global rank，并使用 `world_size_across_dp` 作为跨 DP 的全局 world size；多节点时从 master addr/port 构造 init method，单节点 DP 则可通过 coordination TCPStore 协调端口。随后建立 WORLD `GroupCoordinator`，并按配置维护 DP rank / node count 等信息。

`initialize_model_parallel()` 要求 `torch.distributed.is_initialized()` 已成立。它再按 TP、PP、PCP、DCP、DP、EP / EPLB 等维度创建子组，并将当前 rank 在各组中的 `rank_in_group` 记录到全局 coordinator。`ensure_model_parallel_initialized()` 则负责“未初始化时创建；已初始化时校验 TP/PP/PCP/DCP world size 是否与当前配置一致”，而不是盲目重复初始化。

- [`init_distributed_environment()`，parallel_state.py L1741-L1845](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L1741-L1940)
- [`initialize_model_parallel()`，parallel_state.py L1975-L2302](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L1975-L2302)
- [`ensure_model_parallel_initialized()`，parallel_state.py L2304-L2352](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L2304-L2352)

### 9.2 GroupCoordinator：一个逻辑 group 同时管理 device 与 CPU metadata 通道

`GroupCoordinator.__init__()` 接收 `group_ranks`、`local_rank`、通信 backend、是否创建 device communicator、是否创建 message queue broadcaster 等参数。它为每个 group 分配 unique name 并注册弱引用；在传统路径中对每个 rank 列表创建 device ProcessGroup 和 Gloo CPU ProcessGroup，在 split-group 路径中通过 `torch.distributed.split_group()` 创建对应子组。随后确定当前进程的 `ranks`、`world_size`、`rank_in_group`、device index 和 device 对象。

当 `use_device_communicator=True` 且 group size 大于 1 时，它根据 platform 解析 communicator class 并创建 `DeviceCommunicatorBase` 子类；可选地建立 shared-memory `MessageQueue` broadcaster。也就是说，`GroupCoordinator` 管理 rank/ProcessGroup/CPU metadata/device collective 三层状态，具体 NCCL/XPU communicator 的实现由平台设备通信器负责。

- [`GroupCoordinator` 属性与构造，parallel_state.py L394-L548](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L394-L548)
- [`get_tp_group()` / `get_pp_group()` 等全局 group accessor，parallel_state.py L1481-L1533](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L1481-L1533)

### 9.3 TP Collective 的实际调用链：Layer wrapper → GroupCoordinator → custom op / DeviceCommunicator

`communication_op.py` 的 `tensor_model_parallel_all_reduce()`、`tensor_model_parallel_all_gather()` 和 `tensor_model_parallel_reduce_scatter()` 只负责取得 TP group 并调用相应方法；它们不自行决定 rank 或 NCCL backend。

`GroupCoordinator.all_reduce()` 首先处理 world_size=1 的 bypass；如果 `use_custom_op_call` 为 true，则调用 `torch.ops.vllm.all_reduce(input_, group_name=unique_name)`，否则直接进入 `_all_reduce_out_place()`。后者要求 `device_communicator` 存在；非 TP group 直接委托 communicator，TP group 则可能进入 DBO all-reduce overlap：先切换到 communication stream，发起 all-reduce，再切回 compute stream。

这一设计的关键是 custom op 的参数只传 group name 字符串，不把任意 Python `GroupCoordinator` 对象传入 Dynamo；custom op 再通过全局 `_groups` 注册表反查 coordinator。并且该实现始终使用 out-of-place all-reduce，以满足 PyTorch custom-op 对 mutation / return 约束。

- [`communication_op.py` 的 TP collective wrappers，L11-L32](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/communication_op.py#L11-L32)
- [`parallel_state.py` custom-op 注册，L368-L392](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L368-L392)
- [`GroupCoordinator.all_reduce()` / `_all_reduce_out_place()`，L671-L709](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L671-L709)

### 9.4 P2P Tensor Dictionary：metadata 与 tensor payload 分通道传输

`send_tensor_dict()` 是同步接口：调用 `isend_tensor_dict()`，然后等待全部 handles。`isend_tensor_dict()` 先通过 `_split_tensor_dict()` 把普通 metadata 与 Tensor payload 分离：metadata 中的 Tensor 被替换成 `(device type, dtype, size)`；普通 Python 值留在 metadata list。metadata 走 CPU/Gloo group，Tensor payload 根据 CPU/GPU 走对应 group 的 `torch.distributed.isend()`。

当传入 `all_gather_group` 时，部分 tensor 可以只发送当前 rank 的 shard，由接收端再 all-gather 重建；`all_gather_tensors` 可逐 key 覆盖默认判断，防止 sequence-parallel residual 等并非全 rank replicated 的 Tensor 被错误切片。

`isend_tensor_dict()` 返回 handles，并把 handles 与发送源 Tensor 放入 `_pending_isends` 自保持队列，避免 fire-and-forget caller 丢弃 handle 后源 buffer 被 GC 或复用。`_reap_completed_isends()` 按 FIFO 检查 device tensor send handles；源码特别指出 Gloo `Work.is_completed()` 对后台 copy 的完成状态不可靠，因此不会用 metadata handle 作为唯一完成门槛。

接收侧 `irecv_tensor_dict()` 先从 metadata group 接收 metadata，再按每个 TensorMetadata 分配接收 Tensor，随后通过 device / CPU group 发起 irecv；若启用 all-gather 优化，则只接收当前 rank slice，并将后处理函数放入 postprocess list。同步 `recv_tensor_dict()` 等待 handles 并执行 postprocess；异步调用方可自行控制 wait 时机。

- [`send_tensor_dict()`，parallel_state.py L1012-L1053](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L1012-L1053)
- [`_reap_completed_isends()` / `isend_tensor_dict()`，parallel_state.py L1054-L1162](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L1054-L1162)
- [`recv_tensor_dict()` / `irecv_tensor_dict()`，parallel_state.py L1164-L1255](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L1164-L1271)
- [`_split_tensor_dict()`，parallel_state.py L104-L127](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L104-L127)

### 9.5 TP / PP 的通信语义不能混为一谈

| 维度 | 典型通信对象 | 常见操作 | 语义 |
|---|---|---|---|
| TP | 同一层的参数/激活分片 | all-reduce、all-gather、reduce-scatter | 多 rank 对同一层计算分片进行协同与结果重组 |
| PP | 相邻 pipeline stage 的 hidden / intermediate tensors | send / recv、isend / irecv | 前一 stage 将中间激活交给后一 stage，具有 stage 顺序依赖 |
| DP | 独立 replica 的请求与状态同步 | DP group collective / scheduler coordination | replica 间同步调度/负载或共享控制状态，不等同于 TP tensor 合并 |
| PCP / DCP | Prefill / Decode context 分片 | context-parallel collective | 对上下文维度进行分片，需与 TP / PP rank 维度分别核验 |

Worker 的 PP send/recv 由第 07 章已审计的 `Worker.execute_model()` 路径触发；`GroupCoordinator.send_tensor_dict()` / `recv_tensor_dict()` 是底层 P2P tensor transport 合同。不能把 `send_tensor_dict` 直接等同于所有 PP 传输：具体 Worker 还可能使用自定义 PP transport，或选择 `isend_tensor_dict` 与 device communicator 的路径。

### 9.6 资源释放与异步边界

`destroy_model_parallel()` 按 TP / ETP / DCP / PCP / PP / DP / EP / EPLB 等组逐一 destroy 并清空全局引用；`destroy_distributed_environment()` 再销毁 WORLD 并调用 `torch.distributed.destroy_process_group()`。完整清理入口 `cleanup_dist_env_and_memory()` 还会重置环境变量缓存、平台 AITER 状态、GC freeze 状态、Triton buffer cache 和 accelerator cache。

P2P 资源不仅包括 ProcessGroup 和 communicator，还包括异步 Work handles、metadata serialized buffer 和发送源 Tensor。若忽略 `_pending_isends` 的自保持与回收机制，就可能在通信仍进行时释放或覆盖源 Tensor。

- [`destroy_model_parallel()` / `destroy_distributed_environment()`，parallel_state.py L2391-L2445](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L2391-L2445)
- [`cleanup_dist_env_and_memory()`，parallel_state.py L2447-L2485](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py#L2447-L2485)

![Distributed 初始化与并行 group 拓扑](assets/12-distributed-group-topology-audited.svg)

![TP Collective 与 PP Tensor Dictionary P2P 的调用边界](assets/12-distributed-collective-p2p-audited.svg)

### 9.7 本轮审计边界

本轮已核验 WORLD 初始化、TP/PP/PCP/DCP/DP 等 group 建立入口、GroupCoordinator 的 device/CPU group 组织、TP all-reduce custom-op 路径、同步/异步 tensor-dict P2P 传输、all-gather shard 优化、异步发送 buffer 保活和 group teardown。尚未逐个审计 NCCL / XCCL / custom all-reduce / SHM broadcaster 等设备通信器内部实现，也未逐个拆解 DP scheduler、EP all-to-all 和 KV Connector 的网络协议；这些路径必须按具体 backend 与配置单独追踪。

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：Distributed：TP / PP / DP、Collective Communication 与跨节点执行（详细设计 LLD · 深化修订版）

> 对应 HLD：`12-distributed.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 建立 rank/group 拓扑，使模型切分、跨 stage tensor 传递、DP 副本调度和 KV transfer 在多进程/多节点运行。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Distributed：TP / PP / DP、Collective Communication 与跨节点执行架构图](assets/12-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)
- [vllm/distributed/communication_op.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/communication_op.py)
- [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
- [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)
- [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [vllm/distributed/kv_transfer/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/kv_transfer/)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['global_rank', 'local_rank', 'TP/PP/DP/EP group'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | global_rank；local_rank；TP/PP/DP/EP group；world_size；IntermediateTensors；collective；NCCL；KVConnector；KV events；RDMA transport | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `global_rank` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `local_rank` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `TP/PP/DP/EP group` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `world_size` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `IntermediateTensors` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `collective` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `NCCL` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVConnector` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KV events` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `RDMA transport` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | model-parallel group initialization 路径（parallel_state.py） | 按并行配置创建 TP/PP/DP 等通信组和 rank 映射。 | [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py) |
| 2 | `get_tensor_model_parallel_group()/world_size/rank` | 访问当前进程所属 TP group 与 rank 元信息。 | 见 §1.1 源码入口地图 |
| 3 | all-reduce / all-gather / reduce-scatter collective 调用路径 | 为 TP 分片层提供 collective 语义。 | [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py) |
| 4 | pipeline send/recv transport 路径 | 在 PP stage 之间传递 IntermediateTensors。 | [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| 5 | `GPUWorker / Executor dispatch` | 把一个 EngineCore 的执行工作分派给其 worker ranks。 | 见 §1.1 源码入口地图 |
| 6 | `DP synchronization / coordinator` | 使多个 DP engine replicas 在需要时协调执行节奏/负载。 | 见 §1.1 源码入口地图 |
| 7 | `KVConnector interfaces` | 将 KV blocks 的发布、加载与远端传输接入调度生命周期。 | 见 §1.1 源码入口地图 |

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
构造并行配置 -> 初始化rank/group -> Worker映射设备 -> TP层内collective -> PP stage传递 -> DP副本协调 -> KV跨实例传输
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Distributed：TP / PP / DP、Collective Communication 与跨节点执行主流程图](assets/12-02-main-flow.svg)

### 4.1 并行拓扑的本质
TP 将单层权重/激活切分到多个 rank，需要层内 collective；PP 将模型层切成 stage，需要跨 stage 传递 IntermediateTensors；DP 复制完整模型实例并分摊请求，需要协调负载/同步；EP 将 MoE experts 分布到 rank，核心通信可能是 all-to-all。一个部署可以组合多种并行维度。

### 4.2 ProcessGroup 与 collective 不变量
每个 collective 都依赖明确的 process group、参与 rank、tensor shape/dtype 和调用顺序。一个 rank 漏掉 collective、不同 rank 进入不同分支或顺序不一致，都可能造成 hang。排查必须同时记录 global rank、local rank、TP/PP/DP/EP rank 与 group membership。

### 4.3 TP/PP 的通信差异
TP 通信通常发生在每层或若干层边界，频率高、对延迟敏感；PP 通信在 stage 边界传递较大的中间激活，受 microbatch、pipeline bubble 和链路带宽影响。DP 更多是请求分配与副本间同步，不等于对每个 token 做 TP collective。

### 4.4 RDMA 与 KV Transfer
NCCL/通信后端可能利用 GPU Direct RDMA 等底层能力，但 vLLM 的逻辑接口与传输实现需要分开看。KVConnector 处理跨实例 KV 的元数据、块标识、传输状态和完成通知；底层可能使用 NIXL、UCX、NCCL 或其他 transport。它与模型内部 TP collective 不是同一条链路。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 构造并行配置 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | 初始化rank/group | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | Worker映射设备 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | TP层内collective | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | PP stage传递 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | DP副本协调 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | KV跨实例传输 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Distributed：TP / PP / DP、Collective Communication 与跨节点执行协作闭环](assets/12-03-collaboration.svg)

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

本篇重点对象：`global_rank；local_rank；TP/PP/DP/EP group；world_size；IntermediateTensors；collective；NCCL；KVConnector；KV events；RDMA transport`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)
2. [vllm/distributed/communication_op.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/communication_op.py)
3. [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
4. [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)
5. [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
6. [vllm/distributed/kv_transfer/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/kv_transfer/)

### 10.2 本地检索命令

```bash
rg -n "initialize_model_parallel|get_tensor_model_parallel_group|all_reduce/all_gather/reduce_scatter|send/recv\ pipeline\ helpers|GPUWorker\ /\ Executor\ dispatch" vllm/
rg -n "class .*|def .*" vllm/distributed/parallel_state.py vllm/distributed/communication_op.py vllm/v1/executor/multiproc_executor.py vllm/v1/worker/gpu_worker.py vllm/v1/worker/gpu_model_runner.py vllm/distributed/kv_transfer/
```

### 10.3 建议验证场景

记录 global/local rank 与 group membership；验证 collective 顺序、PP 中间 tensor shape、DP 同步和 KV connector 的传输完成/失败回调；用拓扑矩阵评估跨节点通信路径。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

建立 rank/group 拓扑，使模型切分、跨 stage tensor 传递、DP 副本调度和 KV transfer 在多进程/多节点运行。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| model-parallel group initialization 路径（parallel_state.py） | 按并行配置创建 TP/PP/DP 等通信组和 rank 映射。 | [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py) |
| `get_tensor_model_parallel_group()/world_size/rank` | 访问当前进程所属 TP group 与 rank 元信息。 | 见 §1.1 源码入口地图 |
| all-reduce / all-gather / reduce-scatter collective 调用路径 | 为 TP 分片层提供 collective 语义。 | [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py) |
| pipeline send/recv transport 路径 | 在 PP stage 之间传递 IntermediateTensors。 | [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| `GPUWorker / Executor dispatch` | 把一个 EngineCore 的执行工作分派给其 worker ranks。 | 见 §1.1 源码入口地图 |
| `DP synchronization / coordinator` | 使多个 DP engine replicas 在需要时协调执行节奏/负载。 | 见 §1.1 源码入口地图 |
| `KVConnector interfaces` | 将 KV blocks 的发布、加载与远端传输接入调度生命周期。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/12-01-architecture.svg`：架构边界与状态归属。
- `assets/12-02-main-flow.svg`：主流程阶段图。
- `assets/12-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 12｜Distributed：TP / PP / DP、Collective Communication 与跨节点执行

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **EngineCore：** [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)  
> **Executor：** [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor)  
> **Distributed：** [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed)  
> **Parallel State：** [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)

本篇是本系列第 12 篇，聚焦 vLLM V1 的分布式执行：一个模型如何跨 GPU / 进程 / 节点运行，Tensor Parallel、Pipeline Parallel、Data Parallel 分别解决什么问题，以及 collective communication 如何嵌入模型执行路径。

对于 Linux 内核网络开发工程师，本篇尤其值得关注：模型并行通信会把 GPU 内存、进程通信、网络拓扑和执行流水线紧密结合起来。理解这些边界，是进一步研究 NCCL、NVLink、InfiniBand、RoCE 和分布式推理性能的基础。

---

## 1. vLLM Distributed 在整体架构中的位置


vLLM 分布式执行不是单纯把模型复制到多张 GPU。它需要同时管理：

- EngineCore；
- Executor；
- Worker processes；
- global rank / local rank；
- process groups；
- 模型切分；
- GPU 间通信；
- 跨节点通信；
- DP 请求路由与同步；
- PP batch queue 与 pipeline 调度。

### 1.1 EngineCore 与 Worker 的关系

EngineCore 持有一个 Executor。Executor 根据并行配置创建一个或多个 Worker / rank，并把 SchedulerOutput 分发到对应执行端。

每个 DP rank 通常有自己的 EngineCore / 请求调度工作流；该 DP rank 内部的模型执行可能再由 TP × PP 等 Worker ranks 组成。

### 1.2 为什么需要 Parallel State？

模型执行代码不能在每一层都重新计算 rank、group 和通信拓扑。

`parallel_state.py` 提供统一的分布式状态访问入口，例如 TP / PP / DP 等 group 的获取，以及相关 rank / world size 信息。

模型层、Worker、Attention backend 和 Executor 可以通过这些 group 访问当前执行拓扑。

---

## 2. 三个主要并行维度：TP / PP / DP


### 2.1 Tensor Parallel（TP）

TP 把同一模型层中的张量运算拆分到多个 rank。

例如一个线性层：

\[
Y=XW
\]

如果 W 按输出维度或输入维度切分，不同 rank 只计算局部结果。之后可能需要 AllGather、AllReduce 或 ReduceScatter 等 collective 操作合并结果。

TP 主要解决：

- 单卡显存无法容纳完整模型层；
- 单卡算力不足；
- 大矩阵计算需要多 GPU 协同。

TP 的代价是层内通信频繁，通信延迟和带宽会直接影响每层执行时间。

### 2.2 Pipeline Parallel（PP）

PP 将模型的不同层分配给不同 stage。

例如：

```text
Stage 0: Embedding + Layers 0..N/2
                 │
                 ▼ IntermediateTensors
Stage 1: Layers N/2+1..N + LM Head
```

Stage 0 完成一部分层计算后，把中间激活传给 Stage 1。Stage 1 继续执行剩余层。

PP 主要解决：

- 模型层数多，单卡显存不足；
- 模型需要跨设备 / 节点切分；
- 通过多个在途 batch 提高流水线利用率。

PP 的代价是 stage 间激活传输、pipeline bubble 和 stage 负载不均。

### 2.3 Data Parallel（DP）

DP 创建多个模型副本，每个副本处理不同请求或请求批次。

DP 主要解决：

- 服务吞吐扩展；
- 多个模型副本分担请求；
- 将请求流量分配到不同执行副本。

DP 与 TP / PP 的关键区别：DP 是副本级扩展，不是把同一层切分到不同 GPU。

### 2.4 三者可以组合

常见模型并行 world size 可以表示为：

\[
world\_size = TP \times PP
\]

若再考虑 DP：

\[
total\_workers \approx DP \times TP \times PP
\]

这是理解进程数量的简化公式。实际还可能涉及 DCP、PCP、EP、MTP 等其他并行维度，以及 DP coordinator / external launcher 等进程。

---

## 3. Rank 与 Process Group

### 3.1 Global Rank

Global rank 是分布式 world 中进程的全局编号。

### 3.2 Local Rank

Local rank 表示当前节点 / 本地设备范围内的 rank。多节点场景下，global rank 与 local rank 不能混用。

### 3.3 Process Group

不同并行维度需要不同通信组：

- TP group：同一模型层 tensor shard 的 rank；
- PP group：不同 pipeline stage 的 rank；
- DP group：不同模型副本对应的 rank；
- EP group：Expert Parallel 的通信组；
- DCP / PCP group：Context Parallel 相关通信组。

一个进程可以同时属于多个 group，但在每个 group 中的 rank 和 world size 可能不同。

### 3.4 为什么不能只看 `rank`？

同一个 global rank 在 TP group、PP group 和 DP group 中可能有不同的 group-local rank。

例如：

- TP rank 决定当前张量分片位置；
- PP rank 决定当前模型层 stage；
- DP rank 决定当前模型副本。

因此阅读分布式代码时，要明确每个 rank 是哪个 group 的 rank。

---

## 4. Collective Communication：TP 的核心通信模式


### 4.1 AllReduce

所有 rank 提供一个 Tensor，执行 Reduce，再把结果广播给所有 rank。

典型用途：部分张量并行线性层的局部结果求和。

### 4.2 AllGather

每个 rank 提供一个 Tensor 分片，所有 rank 收集所有分片，得到完整 Tensor。

典型用途：将分片结果组合成完整张量。

### 4.3 ReduceScatter

先 Reduce，再把结果分片分发给各 rank。

典型用途：减少完整 Tensor 在每个 rank 上的冗余存储或后续通信量。

### 4.4 Broadcast

一个 rank 的数据发送给 group 内其他 rank。

常见于共享控制信息、采样结果或 PP 相关辅助数据。

### 4.5 Send / Recv

点对点传输。PP stage 之间通常需要传递中间激活或其他 stage 数据。

---

## 5. Pipeline Parallel：Stage 间数据流

### 5.1 IntermediateTensors

在 PP 模式下，非 first rank 不一定从 input IDs 开始执行。它可能接收上一个 stage 产生的 IntermediateTensors。

在 Model Runner 中：

- first PP rank 准备输入 token / embeddings；
- 中间 rank 接收 IntermediateTensors；
- 每个 stage 执行自己负责的模型层；
- last PP rank 产生最终 hidden states 并完成采样路径。

### 5.2 为什么需要 Batch Queue？

若每次都等待前一个 batch 的整个 PP 流水线完成后才提交下一批，容易出现 pipeline bubble。

EngineCore 的 `max_concurrent_batches` 和 `step_with_batch_queue()` 可以让多个 batch 同时处于 in-flight 状态，提高 PP stage 的工作连续性。

### 5.3 Pipeline Bubble

当某个 stage 等待上游激活或下游资源时，GPU 可能暂时没有可执行工作。

减少 bubble 的方向包括：

- 更合理的 stage 切分；
- 足够的 in-flight batches；
- 均衡各 stage 计算量；
- 减少 stage 间传输延迟；
- 避免某个 stage 成为瓶颈。

---

## 6. Data Parallel：多副本请求调度

DP 的目标是将请求分散到多个模型副本，提高总体吞吐。

### 6.1 DP Rank 与 EngineCore

在 V1 架构中，EngineCore 可以按 DP rank 组织。每个 DP rank 有自己的 Scheduler / KV cache / Executor 工作流。

### 6.2 DP Load Balancing

请求路由需要考虑不同 DP rank 的负载，避免某个副本队列很长而其他副本空闲。

不同 DP backend / coordinator 可能使用不同的负载均衡和同步机制。

### 6.3 DP Synchronization

DP ranks 在某些模型执行路径中需要同步 batch 信息或 token 数，确保相关 collective / graph dispatch 路径兼容。

Model Runner 中可见 `dispatch_cg_and_sync_dp()` 等逻辑，用于协调 DP ranks 的执行描述。

### 6.4 Dummy Batch

某些 DP busy loop 在空闲 rank 上也可能运行 dummy batch，以满足跨 rank 同步和执行节奏要求。

因此要区分：

- 真实请求 batch；
- dummy batch；
- DP synchronization；
- DP request routing。

---

## 7. Multi-Node：跨节点执行与网络传输

当 TP / PP 跨节点时，通信路径可能跨越：

- 同一 GPU 的 SM / shared memory；
- 同一 GPU 芯片内部；
- NVLink / NVSwitch；
- PCIe；
- 节点内共享内存 / IPC；
- InfiniBand；
- RoCE；
- Ethernet。

### 7.1 拓扑的重要性

相同 TP / PP 配置，在不同 GPU 拓扑下性能可能差异很大。

例如：

- NVLink 互联通常比跨节点网络延迟更低；
- PCIe 拓扑可能存在 root complex / NUMA 差异；
- 多节点 RDMA 需要考虑 NIC 位置、GPU Direct RDMA、rail 数量和网络拥塞；
- PP 对大块中间激活传输敏感；
- TP 对频繁 collective latency / bandwidth 敏感。

### 7.2 TP 与 PP 对网络的不同要求

| 维度 | 通信特征 | 网络关注点 |
|---|---|---|
| TP | 层内频繁 collective | 低延迟、高带宽、拓扑一致性 |
| PP | stage 间激活传输 | 传输吞吐、流水线延迟、batch 粒度 |
| DP | 副本间请求分配 / 部分同步 | 请求路由、负载均衡、同步开销 |
| KV Transfer | 跨 Worker / 节点传输 KV | 大规模缓存数据吞吐、传输与生命周期协调 |

---

## 8. vLLM 与 RDMA / RoCE 的关系

对于 Linux 内核网络开发者，这部分是连接 vLLM 与 RDMA 技术栈的重点。

### 8.1 通信不是全部都由 vLLM 自己实现

vLLM 的分布式执行会通过分布式通信后端和 Worker / Executor 调用通信操作。底层可能由 NCCL 等库处理 GPU collective 和网络通信。

因此研究时要区分：

- vLLM 的 rank / group / 调度逻辑；
- PyTorch distributed / process group；
- NCCL collective；
- NIC / RDMA transport；
- GPU Direct RDMA / PCIe / NVLink；
- Linux 网络栈与 RDMA subsystem。

### 8.2 GPU Direct RDMA

在支持的硬件与软件配置下，NIC 可以直接访问 GPU memory，减少 CPU staging copy。

但是否启用、是否真正走 GPUDirect RDMA，取决于硬件、驱动、CUDA / NCCL、NIC、网络和部署配置，不能只凭“用了 NCCL”就认定一定走了 GPUDirect RDMA。

### 8.3 RoCE

RoCE 将 RDMA 语义运行在 Ethernet 上。性能和稳定性受网络配置影响，例如：

- PFC / ECN；
- 拥塞控制；
- MTU；
- NIC / switch firmware；
- NUMA 亲和性；
- GPU / NIC PCIe 拓扑；
- 多 rail 负载均衡。

vLLM 本身不是 RoCE 协议栈实现者，但分布式推理的端到端性能会受这些因素影响。

---

## 9. Expert Parallel（EP）与 MoE

MoE 模型的专家权重可以分布到不同 rank。

一次 MoE forward 通常涉及：

1. Router 计算 token 到 expert 的路由；
2. 将 token dispatch 到对应 expert rank；
3. Expert 执行本地计算；
4. 将 expert 输出 combine 回原 token / batch 顺序。

### 9.1 EP 与 TP 的区别

- TP：同一个模型层内部的矩阵 / 张量切分；
- EP：不同 expert 分布在不同 rank；
- DP：多个模型副本分担请求；
- PP：不同模型层分布在不同 stage。

### 9.2 All-to-All

MoE dispatch / combine 常见 All-to-All 通信。其通信量和路由不均衡程度可能影响整体性能。

### 9.3 Expert Load Balancing

若少数 expert 收到大量 token，而其他 expert 空闲，会产生负载不均。EPLB 等机制用于改善专家分布与负载。

---

## 10. KV Transfer 与 Distributed Inference

KV Transfer 与模型并行通信不同。

它关注的是将请求已经计算出的 KV cache 从一个执行实例 / Worker 传输到另一个执行实例，以支持：

- Prefill / Decode disaggregation；
- KV offload；
- 远端 prefix cache；
- 分布式 KV cache；
- 远端推理服务协同。

### 10.1 Prefill / Decode Disaggregation

Prefill 节点负责处理 prompt，生成 KV cache；Decode 节点接收 KV cache 后继续生成。

这可以让 Prefill 和 Decode 使用不同硬件资源，但需要解决：

- KV block layout 兼容；
- cache dtype / model config 一致；
- block metadata 对齐；
- 传输完成通知；
- 远端请求生命周期；
- 失败重试与资源释放。

### 10.2 KV Connector 与 RDMA

KV Connector 是 vLLM 侧的连接与调度接口，具体传输 backend 可以实现不同的数据路径。

在 RDMA 研究中值得追踪：

- KV tensor 所在 GPU memory；
- registration / memory region 生命周期；
- NIC 访问权限；
- send / receive 或 one-sided operation；
- transfer completion；
- block ownership；
- GPU stream / event 同步；
- 请求取消或抢占时的资源回收。

---

## 11. Distributed 初始化与运行时主链

EngineCore 初始化阶段会创建 Executor，并通过 Executor 初始化 Worker。随后进行 KV cache 配置、模型 warmup 和 Scheduler 初始化。

运行阶段：

```text
EngineCore (DP rank)
      │
      ▼
Scheduler.schedule()
      │
      ▼
Executor.execute_model()
      │
      ▼
Worker ranks
      │
      ├─ TP collectives
      ├─ PP activation transfer
      ├─ EP dispatch / combine
      └─ DP synchronization
      │
      ▼
ModelRunnerOutput / IntermediateTensors
      │
      ▼
Executor result aggregation
      │
      ▼
EngineCore / Scheduler update
```

### 11.1 EngineCore 中可确认的分布式相关行为

固定分支 `core.py` 中可以看到：

- EngineCore 接收 `executor_class` 并创建 `model_executor`；
- Executor 初始化失败时会调用 `shutdown()`；
- EngineCore 通过 `collective_rpc` 与 Worker 交互；
- PP 配置与 `max_concurrent_batches` 决定 batch queue / PP admission 行为；
- KV cache 初始化阶段通过 Executor 收集各 Worker 的 KV layer configs 和可用显存；
- KV cache config 会同步到 Worker；
- DP / PP 的执行节奏会影响 step / batch queue 路径。

---

## 12. 网络工程师视角：分布式推理性能排查

| 现象 | 可能原因 | 网络 / 系统排查方向 |
|---|---|---|
| TP 扩展后吞吐不升反降 | collective latency / bandwidth 成为瓶颈 | NCCL trace、NIC / NVLink 拓扑 |
| 跨节点 PP 延迟高 | stage activation 传输慢 | NIC 带宽、RDMA RTT、NUMA |
| MoE All-to-All 抖动 | expert token 分布不均或拥塞 | All-to-All 时间线、ECN / PFC |
| DP rank 负载不均 | 请求路由策略或请求长度分布 | per-rank queue / token workload |
| GPU utilization 低 | 通信等待或 pipeline bubble | Nsight Systems、NCCL traces |
| KV transfer 慢 | 远端 KV 数据量大、传输路径低效 | GPU Direct RDMA、NIC 带宽、copy path |
| Worker hang | collective 某 rank 未参与或设备错误 | rank logs、watchdog、通信超时 |
| 只在多节点复现 | 拓扑 / 网络 / 环境变量差异 | IB / RoCE 配置、驱动、固件 |

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`vllm/config/parallel.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/config)：理解 TP / PP / DP 配置字段。
2. [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)：理解 process group、rank 和 world size。
3. [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed)：理解 collective / device communicator / distributed environment。
4. [`vllm/v1/executor/multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)：理解 Worker process、rank mapping、message queue 与 RPC。
5. [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)：理解 EngineCore 的 Executor 创建、KV cache 初始化和 PP batch queue。
6. [`vllm/v1/worker/gpu/pp_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/pp_utils.py)：理解 PP 中间 Tensor 传输。
7. [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer)：理解 KV Connector / KV transfer。
8. [`vllm/distributed/device_communicators/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/device_communicators)：理解底层通信封装。

### 13.1 关键入口索引

| 入口 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `ParallelConfig` | TP / PP / DP 等配置 | 见 §1.1 源码入口地图 |
| `parallel_state` | process groups / rank access | 见 §1.1 源码入口地图 |
| `Executor` | Worker 编排与 collective RPC 抽象 | 见 §1.1 源码入口地图 |
| `MultiprocExecutor` | 多进程 Worker 生命周期 | 见 §1.1 源码入口地图 |
| `EngineCore.__init__` | 创建 Executor、建立 EngineCore | 见 §1.1 源码入口地图 |
| `EngineCore._initialize_kv_caches` | 跨 Worker KV cache 规划与初始化 | 见 §1.1 源码入口地图 |
| `GPUModelRunner` PP path | 中间 Tensor / PP stage | [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) |
| `KVConnector` | KV transfer 连接与生命周期 | 见 §1.1 源码入口地图 |
| Device Communicators | NCCL / device communication 封装 | [device_communicators/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/device_communicators) |

> 行号策略：本篇只标注固定分支 `core.py` 中已核对的 EngineCore 与 KV cache 初始化入口。Parallel State 和 Executor 的 Blob 页面本轮未能稳定读取，因此保留固定分支文件链接，不借用其他分支的行号。

---

## 14. 本篇总结

vLLM Distributed 的整体主链：

```text
Frontend / API
      │
      ▼
EngineCore per DP rank
      │
      ▼
Scheduler
      │
      ▼
Executor
      │
      ▼
Worker ranks
      │
      ├─ TP: layer tensor shards + collective
      ├─ PP: stage-to-stage intermediate tensors
      ├─ EP: expert dispatch / combine
      ├─ DCP / PCP: context partition communication
      └─ DP: independent replicas + request routing / sync
      │
      ▼
GPU Model Runner / Attention / Kernels
      │
      ▼
Result aggregation → EngineCore → Frontend
```

请记住：

1. TP 是层内张量切分；PP 是层间流水线切分；DP 是多个模型副本分担请求。
2. Rank 必须结合所属 process group 理解，global rank 不等于每个 group 内的 rank。
3. Executor 负责 Worker 组织与调用；Parallel State 提供分布式 group / rank 上下文。
4. TP 对 collective latency / bandwidth 敏感；PP 对 stage 传输与 pipeline bubble 敏感；DP 对请求路由和负载均衡敏感。
5. KV Transfer 是另一条重要数据路径，与模型并行 collective 不完全相同。
6. RDMA / RoCE 的性能需要从 vLLM 调用、NCCL、NIC 拓扑、驱动和网络配置多层分析。

---

## 15. 系列文档完成后的整体阅读主线

本系列 12 篇已经形成从请求到 GPU 计算再到分布式执行的主线：

```text
01 Entrypoints
      ↓
02 Input Processing
      ↓
03 Engine Core
      ↓
04 Scheduler
      ↓
05 KV Cache Manager
      ↓
06 Executor
      ↓
07 GPU Worker
      ↓
08 Model Runner
      ↓
09 ModelState / Models
      ↓
10 Attention Backend
      ↓
11 CUDA / C++ Kernel
      ↓
12 Distributed
```

这条主线对应三个视角：

- **控制流：** 请求如何进入、调度、执行和完成；
- **数据流：** token、RequestState、KV blocks、Tensor、logits 和输出如何传递；
- **执行流：** EngineCore、Executor、Worker、Model Runner、Attention backend、Kernel 和 Distributed ranks 如何协作。

**建议下一步：** 将这 12 篇整理到你的 `self-learning-vllm` MkDocs 目录中，统一首页导航和 SVG 资源路径；随后以一个真实请求为主线，把 12 篇中的函数入口串成完整调用图。


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

# 12｜Distributed：TP / PP / DP、Collective Communication 与跨节点执行

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **EngineCore：** [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)  
> **Executor：** [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor)  
> **Distributed：** [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed)  
> **Parallel State：** [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)

本篇是本系列第 12 篇，聚焦 vLLM V1 的分布式执行：一个模型如何跨 GPU / 进程 / 节点运行，Tensor Parallel、Pipeline Parallel、Data Parallel 分别解决什么问题，以及 collective communication 如何嵌入模型执行路径。

对于 Linux 内核网络开发工程师，本篇尤其值得关注：模型并行通信会把 GPU 内存、进程通信、网络拓扑和执行流水线紧密结合起来。理解这些边界，是进一步研究 NCCL、NVLink、InfiniBand、RoCE 和分布式推理性能的基础。

---

## 1. vLLM Distributed 在整体架构中的位置

![Distributed 架构](assets/distributed-architecture.svg)

vLLM 分布式执行不是单纯把模型复制到多张 GPU。它需要同时管理：

- EngineCore；
- Executor；
- Worker processes；
- global rank / local rank；
- process groups；
- 模型切分；
- GPU 间通信；
- 跨节点通信；
- DP 请求路由与同步；
- PP batch queue 与 pipeline 调度。

### 1.1 EngineCore 与 Worker 的关系

EngineCore 持有一个 Executor。Executor 根据并行配置创建一个或多个 Worker / rank，并把 SchedulerOutput 分发到对应执行端。

每个 DP rank 通常有自己的 EngineCore / 请求调度工作流；该 DP rank 内部的模型执行可能再由 TP × PP 等 Worker ranks 组成。

### 1.2 为什么需要 Parallel State？

模型执行代码不能在每一层都重新计算 rank、group 和通信拓扑。

`parallel_state.py` 提供统一的分布式状态访问入口，例如 TP / PP / DP 等 group 的获取，以及相关 rank / world size 信息。

模型层、Worker、Attention backend 和 Executor 可以通过这些 group 访问当前执行拓扑。

---

## 2. 三个主要并行维度：TP / PP / DP

![TP / PP / DP 维度](assets/tp-pp-dp-dimensions.svg)

### 2.1 Tensor Parallel（TP）

TP 把同一模型层中的张量运算拆分到多个 rank。

例如一个线性层：

\[
Y=XW
\]

如果 W 按输出维度或输入维度切分，不同 rank 只计算局部结果。之后可能需要 AllGather、AllReduce 或 ReduceScatter 等 collective 操作合并结果。

TP 主要解决：

- 单卡显存无法容纳完整模型层；
- 单卡算力不足；
- 大矩阵计算需要多 GPU 协同。

TP 的代价是层内通信频繁，通信延迟和带宽会直接影响每层执行时间。

### 2.2 Pipeline Parallel（PP）

PP 将模型的不同层分配给不同 stage。

例如：

```text
Stage 0: Embedding + Layers 0..N/2
                 │
                 ▼ IntermediateTensors
Stage 1: Layers N/2+1..N + LM Head
```

Stage 0 完成一部分层计算后，把中间激活传给 Stage 1。Stage 1 继续执行剩余层。

PP 主要解决：

- 模型层数多，单卡显存不足；
- 模型需要跨设备 / 节点切分；
- 通过多个在途 batch 提高流水线利用率。

PP 的代价是 stage 间激活传输、pipeline bubble 和 stage 负载不均。

### 2.3 Data Parallel（DP）

DP 创建多个模型副本，每个副本处理不同请求或请求批次。

DP 主要解决：

- 服务吞吐扩展；
- 多个模型副本分担请求；
- 将请求流量分配到不同执行副本。

DP 与 TP / PP 的关键区别：DP 是副本级扩展，不是把同一层切分到不同 GPU。

### 2.4 三者可以组合

常见模型并行 world size 可以表示为：

\[
world\_size = TP \times PP
\]

若再考虑 DP：

\[
total\_workers \approx DP \times TP \times PP
\]

这是理解进程数量的简化公式。实际还可能涉及 DCP、PCP、EP、MTP 等其他并行维度，以及 DP coordinator / external launcher 等进程。

---

## 3. Rank 与 Process Group

### 3.1 Global Rank

Global rank 是分布式 world 中进程的全局编号。

### 3.2 Local Rank

Local rank 表示当前节点 / 本地设备范围内的 rank。多节点场景下，global rank 与 local rank 不能混用。

### 3.3 Process Group

不同并行维度需要不同通信组：

- TP group：同一模型层 tensor shard 的 rank；
- PP group：不同 pipeline stage 的 rank；
- DP group：不同模型副本对应的 rank；
- EP group：Expert Parallel 的通信组；
- DCP / PCP group：Context Parallel 相关通信组。

一个进程可以同时属于多个 group，但在每个 group 中的 rank 和 world size 可能不同。

### 3.4 为什么不能只看 `rank`？

同一个 global rank 在 TP group、PP group 和 DP group 中可能有不同的 group-local rank。

例如：

- TP rank 决定当前张量分片位置；
- PP rank 决定当前模型层 stage；
- DP rank 决定当前模型副本。

因此阅读分布式代码时，要明确每个 rank 是哪个 group 的 rank。

---

## 4. Collective Communication：TP 的核心通信模式

![TP / PP 通信数据流](assets/distributed-communication-flow.svg)

### 4.1 AllReduce

所有 rank 提供一个 Tensor，执行 Reduce，再把结果广播给所有 rank。

典型用途：部分张量并行线性层的局部结果求和。

### 4.2 AllGather

每个 rank 提供一个 Tensor 分片，所有 rank 收集所有分片，得到完整 Tensor。

典型用途：将分片结果组合成完整张量。

### 4.3 ReduceScatter

先 Reduce，再把结果分片分发给各 rank。

典型用途：减少完整 Tensor 在每个 rank 上的冗余存储或后续通信量。

### 4.4 Broadcast

一个 rank 的数据发送给 group 内其他 rank。

常见于共享控制信息、采样结果或 PP 相关辅助数据。

### 4.5 Send / Recv

点对点传输。PP stage 之间通常需要传递中间激活或其他 stage 数据。

---

## 5. Pipeline Parallel：Stage 间数据流

### 5.1 IntermediateTensors

在 PP 模式下，非 first rank 不一定从 input IDs 开始执行。它可能接收上一个 stage 产生的 IntermediateTensors。

在 Model Runner 中：

- first PP rank 准备输入 token / embeddings；
- 中间 rank 接收 IntermediateTensors；
- 每个 stage 执行自己负责的模型层；
- last PP rank 产生最终 hidden states 并完成采样路径。

### 5.2 为什么需要 Batch Queue？

若每次都等待前一个 batch 的整个 PP 流水线完成后才提交下一批，容易出现 pipeline bubble。

EngineCore 的 `max_concurrent_batches` 和 `step_with_batch_queue()` 可以让多个 batch 同时处于 in-flight 状态，提高 PP stage 的工作连续性。

### 5.3 Pipeline Bubble

当某个 stage 等待上游激活或下游资源时，GPU 可能暂时没有可执行工作。

减少 bubble 的方向包括：

- 更合理的 stage 切分；
- 足够的 in-flight batches；
- 均衡各 stage 计算量；
- 减少 stage 间传输延迟；
- 避免某个 stage 成为瓶颈。

---

## 6. Data Parallel：多副本请求调度

DP 的目标是将请求分散到多个模型副本，提高总体吞吐。

### 6.1 DP Rank 与 EngineCore

在 V1 架构中，EngineCore 可以按 DP rank 组织。每个 DP rank 有自己的 Scheduler / KV cache / Executor 工作流。

### 6.2 DP Load Balancing

请求路由需要考虑不同 DP rank 的负载，避免某个副本队列很长而其他副本空闲。

不同 DP backend / coordinator 可能使用不同的负载均衡和同步机制。

### 6.3 DP Synchronization

DP ranks 在某些模型执行路径中需要同步 batch 信息或 token 数，确保相关 collective / graph dispatch 路径兼容。

Model Runner 中可见 `dispatch_cg_and_sync_dp()` 等逻辑，用于协调 DP ranks 的执行描述。

### 6.4 Dummy Batch

某些 DP busy loop 在空闲 rank 上也可能运行 dummy batch，以满足跨 rank 同步和执行节奏要求。

因此要区分：

- 真实请求 batch；
- dummy batch；
- DP synchronization；
- DP request routing。

---

## 7. Multi-Node：跨节点执行与网络传输

当 TP / PP 跨节点时，通信路径可能跨越：

- 同一 GPU 的 SM / shared memory；
- 同一 GPU 芯片内部；
- NVLink / NVSwitch；
- PCIe；
- 节点内共享内存 / IPC；
- InfiniBand；
- RoCE；
- Ethernet。

### 7.1 拓扑的重要性

相同 TP / PP 配置，在不同 GPU 拓扑下性能可能差异很大。

例如：

- NVLink 互联通常比跨节点网络延迟更低；
- PCIe 拓扑可能存在 root complex / NUMA 差异；
- 多节点 RDMA 需要考虑 NIC 位置、GPU Direct RDMA、rail 数量和网络拥塞；
- PP 对大块中间激活传输敏感；
- TP 对频繁 collective latency / bandwidth 敏感。

### 7.2 TP 与 PP 对网络的不同要求

| 维度 | 通信特征 | 网络关注点 |
|---|---|---|
| TP | 层内频繁 collective | 低延迟、高带宽、拓扑一致性 |
| PP | stage 间激活传输 | 传输吞吐、流水线延迟、batch 粒度 |
| DP | 副本间请求分配 / 部分同步 | 请求路由、负载均衡、同步开销 |
| KV Transfer | 跨 Worker / 节点传输 KV | 大规模缓存数据吞吐、传输与生命周期协调 |

---

## 8. vLLM 与 RDMA / RoCE 的关系

对于 Linux 内核网络开发者，这部分是连接 vLLM 与 RDMA 技术栈的重点。

### 8.1 通信不是全部都由 vLLM 自己实现

vLLM 的分布式执行会通过分布式通信后端和 Worker / Executor 调用通信操作。底层可能由 NCCL 等库处理 GPU collective 和网络通信。

因此研究时要区分：

- vLLM 的 rank / group / 调度逻辑；
- PyTorch distributed / process group；
- NCCL collective；
- NIC / RDMA transport；
- GPU Direct RDMA / PCIe / NVLink；
- Linux 网络栈与 RDMA subsystem。

### 8.2 GPU Direct RDMA

在支持的硬件与软件配置下，NIC 可以直接访问 GPU memory，减少 CPU staging copy。

但是否启用、是否真正走 GPUDirect RDMA，取决于硬件、驱动、CUDA / NCCL、NIC、网络和部署配置，不能只凭“用了 NCCL”就认定一定走了 GPUDirect RDMA。

### 8.3 RoCE

RoCE 将 RDMA 语义运行在 Ethernet 上。性能和稳定性受网络配置影响，例如：

- PFC / ECN；
- 拥塞控制；
- MTU；
- NIC / switch firmware；
- NUMA 亲和性；
- GPU / NIC PCIe 拓扑；
- 多 rail 负载均衡。

vLLM 本身不是 RoCE 协议栈实现者，但分布式推理的端到端性能会受这些因素影响。

---

## 9. Expert Parallel（EP）与 MoE

MoE 模型的专家权重可以分布到不同 rank。

一次 MoE forward 通常涉及：

1. Router 计算 token 到 expert 的路由；
2. 将 token dispatch 到对应 expert rank；
3. Expert 执行本地计算；
4. 将 expert 输出 combine 回原 token / batch 顺序。

### 9.1 EP 与 TP 的区别

- TP：同一个模型层内部的矩阵 / 张量切分；
- EP：不同 expert 分布在不同 rank；
- DP：多个模型副本分担请求；
- PP：不同模型层分布在不同 stage。

### 9.2 All-to-All

MoE dispatch / combine 常见 All-to-All 通信。其通信量和路由不均衡程度可能影响整体性能。

### 9.3 Expert Load Balancing

若少数 expert 收到大量 token，而其他 expert 空闲，会产生负载不均。EPLB 等机制用于改善专家分布与负载。

---

## 10. KV Transfer 与 Distributed Inference

KV Transfer 与模型并行通信不同。

它关注的是将请求已经计算出的 KV cache 从一个执行实例 / Worker 传输到另一个执行实例，以支持：

- Prefill / Decode disaggregation；
- KV offload；
- 远端 prefix cache；
- 分布式 KV cache；
- 远端推理服务协同。

### 10.1 Prefill / Decode Disaggregation

Prefill 节点负责处理 prompt，生成 KV cache；Decode 节点接收 KV cache 后继续生成。

这可以让 Prefill 和 Decode 使用不同硬件资源，但需要解决：

- KV block layout 兼容；
- cache dtype / model config 一致；
- block metadata 对齐；
- 传输完成通知；
- 远端请求生命周期；
- 失败重试与资源释放。

### 10.2 KV Connector 与 RDMA

KV Connector 是 vLLM 侧的连接与调度接口，具体传输 backend 可以实现不同的数据路径。

在 RDMA 研究中值得追踪：

- KV tensor 所在 GPU memory；
- registration / memory region 生命周期；
- NIC 访问权限；
- send / receive 或 one-sided operation；
- transfer completion；
- block ownership；
- GPU stream / event 同步；
- 请求取消或抢占时的资源回收。

---

## 11. Distributed 初始化与运行时主链

EngineCore 初始化阶段会创建 Executor，并通过 Executor 初始化 Worker。随后进行 KV cache 配置、模型 warmup 和 Scheduler 初始化。

运行阶段：

```text
EngineCore (DP rank)
      │
      ▼
Scheduler.schedule()
      │
      ▼
Executor.execute_model()
      │
      ▼
Worker ranks
      │
      ├─ TP collectives
      ├─ PP activation transfer
      ├─ EP dispatch / combine
      └─ DP synchronization
      │
      ▼
ModelRunnerOutput / IntermediateTensors
      │
      ▼
Executor result aggregation
      │
      ▼
EngineCore / Scheduler update
```

### 11.1 EngineCore 中可确认的分布式相关行为

固定分支 `core.py` 中可以看到：

- EngineCore 接收 `executor_class` 并创建 `model_executor`；
- Executor 初始化失败时会调用 `shutdown()`；
- EngineCore 通过 `collective_rpc` 与 Worker 交互；
- PP 配置与 `max_concurrent_batches` 决定 batch queue / PP admission 行为；
- KV cache 初始化阶段通过 Executor 收集各 Worker 的 KV layer configs 和可用显存；
- KV cache config 会同步到 Worker；
- DP / PP 的执行节奏会影响 step / batch queue 路径。

---

## 12. 网络工程师视角：分布式推理性能排查

| 现象 | 可能原因 | 网络 / 系统排查方向 |
|---|---|---|
| TP 扩展后吞吐不升反降 | collective latency / bandwidth 成为瓶颈 | NCCL trace、NIC / NVLink 拓扑 |
| 跨节点 PP 延迟高 | stage activation 传输慢 | NIC 带宽、RDMA RTT、NUMA |
| MoE All-to-All 抖动 | expert token 分布不均或拥塞 | All-to-All 时间线、ECN / PFC |
| DP rank 负载不均 | 请求路由策略或请求长度分布 | per-rank queue / token workload |
| GPU utilization 低 | 通信等待或 pipeline bubble | Nsight Systems、NCCL traces |
| KV transfer 慢 | 远端 KV 数据量大、传输路径低效 | GPU Direct RDMA、NIC 带宽、copy path |
| Worker hang | collective 某 rank 未参与或设备错误 | rank logs、watchdog、通信超时 |
| 只在多节点复现 | 拓扑 / 网络 / 环境变量差异 | IB / RoCE 配置、驱动、固件 |

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`vllm/config/parallel.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/config)：理解 TP / PP / DP 配置字段。
2. [`vllm/distributed/parallel_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)：理解 process group、rank 和 world size。
3. [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed)：理解 collective / device communicator / distributed environment。
4. [`vllm/v1/executor/multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)：理解 Worker process、rank mapping、message queue 与 RPC。
5. [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)：理解 EngineCore 的 Executor 创建、KV cache 初始化和 PP batch queue。
6. [`vllm/v1/worker/gpu/pp_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/pp_utils.py)：理解 PP 中间 Tensor 传输。
7. [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer)：理解 KV Connector / KV transfer。
8. [`vllm/distributed/device_communicators/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/device_communicators)：理解底层通信封装。

### 13.1 关键入口索引

| 入口 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `ParallelConfig` | TP / PP / DP 等配置 | [config/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/config) |
| `parallel_state` | process groups / rank access | [parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py) |
| `Executor` | Worker 编排与 collective RPC 抽象 | [executor/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor) |
| `MultiprocExecutor` | 多进程 Worker 生命周期 | [multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py) |
| `EngineCore.__init__` | 创建 Executor、建立 EngineCore | [core.py#L128](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L128) |
| `EngineCore._initialize_kv_caches` | 跨 Worker KV cache 规划与初始化 | [core.py#L277](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L277) |
| `GPUModelRunner` PP path | 中间 Tensor / PP stage | [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) |
| `KVConnector` | KV transfer 连接与生命周期 | [kv_transfer/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer) |
| Device Communicators | NCCL / device communication 封装 | [device_communicators/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/device_communicators) |

> 行号策略：本篇只标注固定分支 `core.py` 中已核对的 EngineCore 与 KV cache 初始化入口。Parallel State 和 Executor 的 Blob 页面本轮未能稳定读取，因此保留固定分支文件链接，不借用其他分支的行号。

---

## 14. 本篇总结

vLLM Distributed 的整体主链：

```text
Frontend / API
      │
      ▼
EngineCore per DP rank
      │
      ▼
Scheduler
      │
      ▼
Executor
      │
      ▼
Worker ranks
      │
      ├─ TP: layer tensor shards + collective
      ├─ PP: stage-to-stage intermediate tensors
      ├─ EP: expert dispatch / combine
      ├─ DCP / PCP: context partition communication
      └─ DP: independent replicas + request routing / sync
      │
      ▼
GPU Model Runner / Attention / Kernels
      │
      ▼
Result aggregation → EngineCore → Frontend
```

请记住：

1. TP 是层内张量切分；PP 是层间流水线切分；DP 是多个模型副本分担请求。
2. Rank 必须结合所属 process group 理解，global rank 不等于每个 group 内的 rank。
3. Executor 负责 Worker 组织与调用；Parallel State 提供分布式 group / rank 上下文。
4. TP 对 collective latency / bandwidth 敏感；PP 对 stage 传输与 pipeline bubble 敏感；DP 对请求路由和负载均衡敏感。
5. KV Transfer 是另一条重要数据路径，与模型并行 collective 不完全相同。
6. RDMA / RoCE 的性能需要从 vLLM 调用、NCCL、NIC 拓扑、驱动和网络配置多层分析。

---

## 15. 系列文档完成后的整体阅读主线

本系列 12 篇已经形成从请求到 GPU 计算再到分布式执行的主线：

```text
01 Entrypoints
      ↓
02 Input Processing
      ↓
03 Engine Core
      ↓
04 Scheduler
      ↓
05 KV Cache Manager
      ↓
06 Executor
      ↓
07 GPU Worker
      ↓
08 Model Runner
      ↓
09 ModelState / Models
      ↓
10 Attention Backend
      ↓
11 CUDA / C++ Kernel
      ↓
12 Distributed
```

这条主线对应三个视角：

- **控制流：** 请求如何进入、调度、执行和完成；
- **数据流：** token、RequestState、KV blocks、Tensor、logits 和输出如何传递；
- **执行流：** EngineCore、Executor、Worker、Model Runner、Attention backend、Kernel 和 Distributed ranks 如何协作。

**建议下一步：** 将这 12 篇整理到你的 `self-learning-vllm` MkDocs 目录中，统一首页导航和 SVG 资源路径；随后以一个真实请求为主线，把 12 篇中的函数入口串成完整调用图。
