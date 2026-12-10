# vLLM V1：Executor：执行编排、SchedulerOutput 消费与 Worker 调度（详细设计 LLD · 深化修订版）

> 对应 HLD：`06-executor.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 隔离 EngineCore 的调度决策与硬件 Worker 的执行机制，统一单进程、多进程和多 rank 的执行调用。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Executor：执行编排、SchedulerOutput 消费与 Worker 调度架构图](assets/06-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/executor/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py)
- [vllm/v1/executor/uniproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/uniproc_executor.py)
- [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
- [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
- [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['SchedulerOutput', 'ModelRunnerOutput', 'Future'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | SchedulerOutput；ModelRunnerOutput；Future；WorkerWrapperBase；worker handles；RPC message；IntermediateTensors；rank/world_size | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `SchedulerOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ModelRunnerOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Future` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `WorkerWrapperBase` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `worker handles` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `RPC message` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `IntermediateTensors` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `rank/world_size` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | `Executor.execute_model()` | 执行入口；消费 SchedulerOutput/执行上下文并返回 ModelRunnerOutput 或异步 Future。 | 见 §1.1 源码入口地图 |
| 2 | `Executor.collective_rpc()` | 把初始化、缓存配置或控制类 RPC 派发到 worker 集合。 | 见 §1.1 源码入口地图 |
| 3 | UniProcExecutor 本地 worker dispatch 路径 | 单进程路径直接调用本地 Worker。 | [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py) |
| 4 | MultiprocExecutor worker-process dispatch 路径 | 多进程路径向 worker process 派发执行并收集结果。 | [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| 5 | WorkerWrapperBase 的 worker 方法代理/dispatch 路径 | 在 Worker 包装层定位并调用具体 worker 方法。 | [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| 6 | Executor 初始化与 worker 创建路径 | 按并行配置创建 worker、建立执行环境。 | [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| 7 | Executor shutdown/lifecycle 路径 | 停止 worker、回收通信资源与进程。 | [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |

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
EngineCore 得到 SchedulerOutput -> Executor 选择执行拓扑 -> RPC/本地调用 Worker -> Worker 调用 ModelRunner -> 收集/聚合结果 -> Future 完成与异常传播
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Executor：执行编排、SchedulerOutput 消费与 Worker 调度主流程图](assets/06-02-main-flow.svg)

### 4.1 为什么需要 Executor 抽象
EngineCore 的工作是决定“本轮执行什么”，而不是决定“具体通过哪个进程/设备调用 worker”。Executor 隔离了单进程直调、多进程 RPC、多个 rank 和 pipeline batch queue 等实现差异。这样 SchedulerOutput 的语义可以稳定，而执行拓扑随部署配置变化。

### 4.2 execute_model 的数据契约
输入是 SchedulerOutput（以及必要的执行上下文），里面表达 request IDs、scheduled token 数、KV block IDs、finished requests、speculative 数据等。它不是 token list，也不是模型输入 Tensor。GPU Worker/Model Runner 负责把这份执行计划转换成真实张量。

### 4.3 同步与异步执行
同步执行路径在调用返回前拿到结果；non-blocking 路径先派发工作并返回 Future。多进程路径还叠加 RPC 发送、worker 端排队、结果消息接收和异常序列化。Future 的完成只能说明 Executor 观察到调用结果，是否需要 device synchronize 由 worker/kernel/stream 语义决定。

### 4.4 Batch queue 与 pipeline
Pipeline Parallel 的 stage 可以让不同 batch 在不同 stage 重叠执行。batch queue 用于缓存/协调待执行 batch，`max_concurrent_batches` 表示并发在途 batch 的上限，不等于 batch 内请求数或 token 数。`deferred_step` 等机制把“调度已提交”与“执行结果可更新”分离，必须同时理解调度状态与 pipeline 在途状态。

### 4.5 Sampling 分离
部分 structured output 或 speculative decoding 场景会让模型 forward 与 sampling/验证存在独立执行阶段。阅读时要追踪谁持有 logits、谁生成 token、谁把接受/拒绝结果回传 Scheduler；不要把 `execute_model()` 简化成单次 forward+sample 的固定函数体。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | EngineCore 得到 SchedulerOutput | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | Executor 选择执行拓扑 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | RPC/本地调用 Worker | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | Worker 调用 ModelRunner | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | 收集/聚合结果 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | Future 完成与异常传播 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Executor：执行编排、SchedulerOutput 消费与 Worker 调度协作闭环](assets/06-03-collaboration.svg)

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

本篇重点对象：`SchedulerOutput；ModelRunnerOutput；Future；WorkerWrapperBase；worker handles；RPC message；IntermediateTensors；rank/world_size`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/v1/executor/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py)
2. [vllm/v1/executor/uniproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/uniproc_executor.py)
3. [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
4. [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
5. [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)

### 10.2 本地检索命令

```bash
rg -n "execute_model|collective_rpc|execute_model|execute_model|execute_method" vllm/
rg -n "class .*|def .*" vllm/v1/executor/abstract.py vllm/v1/executor/uniproc_executor.py vllm/v1/executor/multiproc_executor.py vllm/v1/engine/core.py vllm/v1/worker/worker_base.py
```

### 10.3 建议验证场景

分别跑 UniProc 与 Multiproc；注入 worker 异常、超时、shutdown；检查 Future 结果、RPC 顺序、rank 返回值和 PP batch queue 的 backpressure。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

隔离 EngineCore 的调度决策与硬件 Worker 的执行机制，统一单进程、多进程和多 rank 的执行调用。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？


## 源码行级定位：本轮已核验的定义入口

以下行号来自固定分支 `v0.35.0-study` 的 GitHub 源码页面；它们只标记已实际定位的函数定义，不代表所有间接调用点。

| 符号 | 固定分支源码位置 | 核验说明 |
|---|---|---|
| `Executor.execute_model()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py#L1643) | non_block=True 返回 Future 的抽象执行接口。 |
| `Executor.sample_tokens()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py#L1676) | sampling 独立执行接口及 Future 重载。 |

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `Executor.execute_model()` | 执行入口；消费 SchedulerOutput/执行上下文并返回 ModelRunnerOutput 或异步 Future。 | 见 §1.1 源码入口地图 |
| `Executor.collective_rpc()` | 把初始化、缓存配置或控制类 RPC 派发到 worker 集合。 | 见 §1.1 源码入口地图 |
| UniProcExecutor 本地 worker dispatch 路径 | 单进程路径直接调用本地 Worker。 | [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py) |
| MultiprocExecutor worker-process dispatch 路径 | 多进程路径向 worker process 派发执行并收集结果。 | [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| WorkerWrapperBase 的 worker 方法代理/dispatch 路径 | 在 Worker 包装层定位并调用具体 worker 方法。 | [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| Executor 初始化与 worker 创建路径 | 按并行配置创建 worker、建立执行环境。 | [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| Executor shutdown/lifecycle 路径 | 停止 worker、回收通信资源与进程。 | [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |

## 附录 B：配套图文件

- `assets/06-01-architecture.svg`：架构边界与状态归属。
- `assets/06-02-main-flow.svg`：主流程阶段图。
- `assets/06-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 06｜Executor：执行编排、SchedulerOutput 消费与 Worker 调度

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **EngineCore 核心入口：** [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)  
> **Executor 包：** [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor)  
> **Worker 包：** [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)

本篇承接第 04 篇 Scheduler 的 `SchedulerOutput`，向下追踪执行计划如何从 EngineCore 交给 Executor，再被分发给一个或多个 Worker，最终进入 Model Runner。

**核心认识：Executor 不等于 Model Runner。** Executor 解决“在哪里、以什么进程 / rank 拓扑执行、如何广播调用、如何收集结果”；Worker 负责本地设备与模型执行入口；Model Runner 才负责把 SchedulerOutput 转换成模型输入并组织 forward / logits / sampling 等执行步骤。

---

## 1. Executor 在整体架构中的位置


EngineCore 持有 `self.model_executor`。在初始化过程中，EngineCore 根据传入的 `executor_class` 创建 Executor 实例，然后使用 Executor 完成 KV cache 配置、模型 warmup、执行提交、采样、profiling 和 shutdown 等操作。

Executor 处于 EngineCore 与 Worker 之间：

```text
EngineCore
   │
   │ SchedulerOutput
   ▼
Executor
   │
   ├─ 单进程：直接调用本地 Worker
   │
   └─ 多进程 / 分布式：RPC / 消息队列 / rank 协调
           │
           ▼
         Worker
           │
           ▼
       Model Runner
           │
           ▼
      GPU / Device execution
```

### 1.1 为什么需要 Executor 抽象？

如果 EngineCore 直接依赖某一种 Worker 组织方式，就会被单 GPU、Tensor Parallel、Pipeline Parallel、多节点和不同进程拓扑绑定。

Executor 将这些差异封装在执行后端中。EngineCore 只需要调用相对稳定的执行接口，而不必在每个 `step()` 中手工遍历 rank、管理进程句柄或处理不同 Worker 的通信细节。

### 1.2 Executor 的职责边界

| 层 | 主要职责 | 不负责什么 |
|---|---|---|
| EngineCore | 调度、提交执行、等待结果、更新 Scheduler | 不直接执行模型 forward |
| Executor | Worker 生命周期、RPC / 广播、执行编排、结果汇总 | 不实现 Transformer 层 |
| Worker | 设备初始化、模型加载、Worker 侧执行入口 | 不负责全局请求准入 |
| Model Runner | 输入组织、模型执行、KV / attention metadata、logits 与采样流程 | 不负责全局进程拓扑 |
| Kernel / Backend | 具体算子与设备执行 | 不管理 EngineCore 请求队列 |

---

## 2. EngineCore 如何创建 Executor

固定分支 `vllm/v1/engine/core.py` 中，`EngineCore.__init__()` 接收 `executor_class`，并创建：

```python
self.model_executor = executor_class(vllm_config)
```

这一点非常重要：Executor 的具体实现由 EngineCore 外部传入，而不是 `step()` 内部临时决定。

初始化阶段 EngineCore 还会通过 Executor：

- 获取模型需要的 KV cache layer configs；
- 测量可用 GPU memory；
- 设置 KV cache layout；
- 初始化 Worker 侧 KV cache；
- 执行模型 compile / warmup；
- 必要时通知 Worker 更新模型最大长度；
- 创建 Scheduler；
- 在配置 KV connector 时初始化对应 output aggregator；
- 根据 `max_concurrent_batches` 决定是否启用 batch queue。

这意味着 Executor 的职责远不止 `execute_model()` 一次函数调用，它还承担模型执行环境的初始化与资源生命周期。

### 2.1 KV Cache 初始化为什么也经过 Executor？

EngineCore 的 `_initialize_kv_caches()` 会调用 Executor 获取各 Worker 的 KV cache layer configs、可用显存信息，并将 KV cache 配置同步到执行侧。

因为 KV cache tensor 实际需要在 Worker 所在设备上分配，而 Scheduler 侧只需要知道 block 容量和 group 配置。

所以初始化链路可以理解为：

```text
EngineCore
   │
   ├─ Executor.get_kv_cache_layer_configs()
   ├─ Executor.determine_available_memory()
   ├─ EngineCore 计算 KVCacheConfig
   ├─ Executor.initialize_from_config()
   └─ Executor.compile_or_warm_up_model()
```

EngineCore 负责统筹配置计算；Executor 将配置送到正确的 Worker；Worker / Model Runner 才在目标设备上准备真实资源。

---

## 3. Executor 的核心执行接口

从 EngineCore 的使用方式看，最重要的接口族包括：

| 接口概念 | 作用 |
|---|---|
| `execute_model(scheduler_output, non_block=...)` | 将本轮执行计划交给 Worker 执行 |
| `sample_tokens(grammar_output, non_block=...)` | 在执行路径需要时执行 / 调度采样 |
| `collective_rpc(...)` | 对 Worker 集合发起 RPC / 广播调用 |
| `get_kv_cache_layer_configs()` | 查询 Worker 模型层的 KV cache 需求 |
| `determine_available_memory()` | 进行设备可用显存测量 |
| `initialize_from_config(...)` | 初始化 Worker KV cache |
| `compile_or_warm_up_model()` | 执行模型 compile / warmup |
| `shutdown()` | 释放执行侧进程、设备和通信资源 |

不同 Executor 子类会以不同方式实现这些能力。具体方法签名和继承关系应以固定分支 `vllm/v1/executor/` 下的源码为准。

### 3.1 `execute_model()` 的输入不是 token list

Executor 接收的是 `SchedulerOutput`，而不是一个简单的 prompt token list。

它包含本轮新请求、缓存请求、每个请求的 scheduled token 数、KV block IDs、speculative decoding 信息和可能存在的 connector metadata。

因此 Executor 不负责重新决定“哪些请求该运行”。它应该忠实执行 Scheduler 已经形成的工作计划，并把计划交给对应 Worker。

### 3.2 `non_block=True` 与 Future

EngineCore 在常规 step 中使用：

```python
future = self.model_executor.execute_model(
    scheduler_output,
    non_block=True,
)
```

非阻塞提交的意义是：调用方先提交工作，随后得到一个 Future / 结果句柄。EngineCore 可以在适当时机等待结果，而不是要求执行调用必须在当前函数调用栈内同步完成。

需要注意：`non_block=True` 并不等于 GPU 计算一定已经开始，也不等于调用返回时执行已经结束。它描述的是调用方与执行后端之间的等待语义。

---

## 4. 一次执行的端到端控制流


### 4.1 第一步：Scheduler 形成工作计划

EngineCore 调用：

```python
scheduler_output = self.scheduler.schedule(...)
```

本篇不再重复 Scheduler 内部算法。这里需要记住的是，`SchedulerOutput` 已经包含本轮执行集合与 token 数。

### 4.2 第二步：EngineCore 提交执行

EngineCore 调用：

```python
future = self.model_executor.execute_model(
    scheduler_output,
    non_block=True,
)
```

Executor 接收 SchedulerOutput，按照具体执行拓扑把调用分发给 Worker。

### 4.3 第三步：Worker 接收并执行

Worker 侧执行入口接收 `SchedulerOutput`，将它交给本地 Model Runner / 模型执行组件。

对于多 Worker 场景，各 rank 并不是简单地各自独立处理完整请求。Tensor Parallel、Pipeline Parallel 等拓扑会决定每个 rank 执行模型的哪一部分，以及需要参与哪些 collective operations。

### 4.4 第四步：执行结果回传

执行侧完成后，结果通过 Executor 的返回路径回到 EngineCore。EngineCore 等待 Future，随后将 `ModelRunnerOutput` 交给 Scheduler：

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output,
    model_output,
)
```

至此，本轮执行结果重新进入请求状态管理与上游输出路径。

---

## 5. 单进程与多进程 Executor

Executor 的价值之一，就是把 Worker 的组织方式隐藏在统一接口之后。

### 5.1 单进程执行模型

单进程路径中，Executor 可以在当前进程内直接调用 Worker 的执行方法。

优点：

- 进程间序列化和 IPC 开销较少；
- 调试调用栈更直接；
- 适合较简单的执行拓扑。

限制：

- 多 GPU / 多 rank 的并行执行需要其他机制；
- Worker 与 EngineCore 共享进程地址空间，隔离边界较弱。

### 5.2 多进程执行模型

多进程路径需要管理：

- Worker process 的创建和退出；
- Worker 初始化握手；
- rank 与 local rank 的映射；
- Worker 之间或 Driver 与 Worker 之间的消息通道；
- RPC 请求广播；
- 返回结果收集；
- Worker 异常与退出检测。

在多节点或多 rank 场景，通信方式还会结合分布式通信组与消息队列。

### 5.3 不要混淆 TP / PP / DP

| 并行维度 | 关注点 | Executor / Worker 侧影响 |
|---|---|---|
| Tensor Parallel | 一个模型层的张量如何分布到多个设备 | 多 rank 协同执行同一层的分片计算 |
| Pipeline Parallel | 模型层如何分布到不同 stage | Worker 之间传递中间激活，按 stage 顺序执行 |
| Data Parallel | 多个模型副本如何处理不同请求 / batch | 多个 EngineCore / DP rank 的工作分配与同步 |
| Context / Decode Parallel | 上下文或 decode 相关工作如何拆分 | 需要额外的 rank 通信和 KV / attention 布局协调 |

Executor 负责把调用送到正确的 Worker 拓扑；模型并行计算的具体通信操作则由 distributed runtime、Worker 和模型执行代码协同完成。

---

## 6. Pipeline Parallel 与 Batch Queue

当 `max_concurrent_batches > 1` 时，EngineCore 会创建 batch queue。源码注释明确指出，该队列用于异步调度和执行 batch，并且是 Pipeline Parallel 消除 pipeline bubbles 的重要机制。


### 6.1 没有 batch queue 的直观流程

```text
schedule S1
   ↓
execute S1
   ↓
wait S1
   ↓
update S1
   ↓
schedule S2
```

如果每一轮都必须等前一轮完全返回后才提交下一轮，执行流水线可能出现空泡。

### 6.2 启用 batch queue 后

EngineCore 可以在队列未满时：

1. 调用 Scheduler 形成新一轮 `SchedulerOutput`；
2. 通过 Executor 非阻塞提交执行；
3. 将 Future、SchedulerOutput 和执行 Future 放入 batch queue；
4. 若队列还有容量且仍有工作可调度，先返回，不立即等待；
5. 当队列满或没有更多可提交工作时，再等待较早的 batch；
6. 取回结果并调用 `update_from_output()`。

### 6.3 为什么还存在 `deferred_step`？

某些 structured output / speculative decoding 路径需要先处理前序 step 的输出，才能安全构造后续采样所需的 grammar bitmask 或 draft token 信息。

因此 EngineCore 有 deferred step 机制：

- 保存尚未完成采样阶段的 scheduler output 与执行 Future；
- 等待与该 step 共享 request 的前序 batch 处理完成；
- 更新必要 draft token；
- 计算 grammar output；
- 再提交 sampling future 并重新放入队列。

这说明执行流水线不仅要处理 GPU forward 的依赖，还要处理采样结果、请求状态与结构化约束之间的依赖。

### 6.4 `max_concurrent_batches` 不等于 batch size

它表示允许并行在途的 batch 数量上限，不是每个 batch 中请求数量，也不是 token 数预算。

真正每轮 batch 工作量仍由 Scheduler 的 token budget、请求槽位和 KV 资源共同决定。

---

## 7. Sampling 为什么可能与 `execute_model()` 分开

EngineCore 的普通 `step()` 逻辑中，执行后端返回 Future 后，EngineCore 会等待结果；如果 `model_output is None`，再调用：

```python
model_output = self.model_executor.sample_tokens(grammar_output)
```

在 batch queue 路径中，sampling 也可能作为独立 Future 非阻塞提交。

因此不能笼统地认为：

```text
execute_model() → 直接返回最终 sampled token IDs
```

不同模型类型、async scheduling、structured output 和 speculative decoding 配置会改变执行与采样之间的边界。

### 7.1 Structured Output

如果请求需要结构化输出约束，Scheduler 可以生成 grammar bitmask。EngineCore / Executor 的 sampling 路径需要在正确时机拿到该 bitmask，并把它交给采样逻辑。

### 7.2 Speculative Decoding

Speculative decoding 可能需要 Worker 提供 draft token IDs，EngineCore 再将其更新到 SchedulerOutput 或 Scheduler 状态中。异步调度时，draft token 信息可能在 Worker 侧处理，避免主进程在不合适的时间读取。

所以 sampling 不是一个可以脱离请求状态与执行时序单独理解的后处理函数。

---

## 8. Worker 与 Model Runner 的边界

### 8.1 Worker 的职责

Worker 面向具体设备与执行 rank，主要负责：

- 初始化 device；
- 初始化 distributed rank；
- 加载模型；
- 初始化 KV cache；
- 接收 Executor 调用；
- 将执行任务交给 Model Runner；
- 返回本 rank 的执行结果。

### 8.2 Model Runner 的职责

Model Runner 进一步负责：

- 消费 SchedulerOutput；
- 更新 request / batch 的内部执行状态；
- 组织 input token、position、slot mapping、block table 等模型输入；
- 构造 attention metadata；
- 调用模型 forward；
- 管理 logits / sampling / speculative decoding 相关执行步骤；
- 形成 ModelRunnerOutput。

本篇只建立边界，不展开 GPU Worker 与 Model Runner 的具体内部实现。第 07 篇将专门分析 GPU Worker，第 08 篇分析 Model Runner。

---

## 9. 异常处理与生命周期

### 9.1 Worker 执行失败

EngineCore 在执行路径外层使用 `log_error_detail()` 上下文，执行失败时会记录 SchedulerOutput 和调度统计相关信息，再向上抛出异常。

这让执行失败可以和本轮具体调度工作关联起来，而不是只得到一个脱离请求上下文的 Worker exception。

### 9.2 Worker 进程异常

多进程 Executor 需要检测 Worker 是否退出或失去响应，并通过 failure callback / watchdog 等机制通知上层。

EngineCore 初始化 Executor 时可以注册 `executor_fail_callback`，这表明执行层故障会被提升为 EngineCore 级别的故障处理事件。

### 9.3 Shutdown

EngineCore shutdown 时会调用：

```python
self.model_executor.shutdown()
```

执行侧需要负责关闭 Worker、释放进程和通信资源。EngineCore 随后还会关闭 Scheduler、清理 distributed environment 与缓存内存。

资源释放必须遵循执行拓扑的生命周期，不能只销毁一个 Python Executor 对象就假设 GPU 和子进程资源已经全部释放。

---

## 10. 从 Linux 内核 / 系统软件角度理解 Executor

| vLLM 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| Executor | 设备执行后端 / RPC 调度层 | 不等于 Linux scheduler |
| Worker process | 设备工作进程 | 不是每个请求一个进程 |
| `collective_rpc` | 对多个执行端广播控制命令 | 不等于单纯 socket RPC |
| `Future` | 异步操作完成句柄 | 不意味着底层 GPU 工作已完成 |
| Batch queue | in-flight work queue | 不是请求 waiting queue |
| Worker failure callback | 设备 / 子系统故障上报 | 恢复策略由更上层决定 |
| `shutdown()` | 驱动 / runtime 资源 teardown | 还需等待异步操作安全结束 |

对于有内核和 RDMA 背景的工程师，可以把 Executor 理解成一个“执行资源编排层”：

- EngineCore 生成 work descriptor；
- Executor 决定把 descriptor 发送到哪些 Worker；
- Worker 在设备侧消费 descriptor；
- Future 表达异步完成状态；
- EngineCore 处理 completion 并推进请求状态。

这个类比有助于理解控制流，但不要把 GPU stream、CUDA event、Future 和 Linux completion queue 直接视为同一实现。

---

## 11. 性能观察点

| 现象 | 可能瓶颈 | 建议观察 |
|---|---|---|
| EngineCore 提交执行耗时高 | RPC / 序列化 / 进程调度开销 | Executor dispatch latency |
| Worker 启动慢 | 模型加载、设备初始化、通信组初始化 | startup profiling |
| GPU 利用率低但 Scheduler 有工作 | Worker dispatch 或输入准备阻塞 | Executor Future、Worker 时间线 |
| PP 吞吐低 | pipeline bubbles、batch queue 深度不足或 stage 不平衡 | queue occupancy、stage latency |
| 多进程通信开销大 | RPC、message queue、跨节点通信 | rank 级时间线和通信统计 |
| sampling 延迟明显 | logits 传输、grammar bitmask、采样依赖 | forward 与 sampling 分段耗时 |
| 结果回传慢 | rank 聚合、输出序列化或异步拷贝 | result aggregation / Future wait |

Executor 的性能分析应把“提交耗时”“Worker 执行耗时”“结果等待耗时”和“结果聚合耗时”分开，避免把所有延迟都归因于 GPU kernel。

---

## 12. 源码阅读路线

建议固定分支按以下顺序阅读：

1. [`EngineCore.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)：理解 Executor 创建、KV 初始化和 batch queue 配置。
2. [`EngineCore._initialize_kv_caches()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)：理解 EngineCore 如何通过 Executor 与 Worker 交换 KV cache 配置。
3. [`EngineCore.step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656)：理解同步 / 单队列执行主链。
4. [`EngineCore.step_with_batch_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L712)：理解异步提交、队列和 deferred sampling。
5. [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor)：阅读 Executor 抽象与具体后端实现。
6. [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)：追踪 Worker 接收调用与执行模型的入口。
7. [`vllm/v1/outputs.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)：理解 ModelRunnerOutput 的数据合同。

### 12.1 关键函数入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `EngineCore.__init__` | 创建 Executor、初始化 KV cache 和 Scheduler | 见 §1.1 源码入口地图 |
| `_initialize_kv_caches` | 通过 Executor 获取设备 KV 能力并初始化 | 见 §1.1 源码入口地图 |
| `EngineCore.step` | 单轮 schedule / execute / update 主链 | 见 §1.1 源码入口地图 |
| `EngineCore.step_with_batch_queue` | 多 batch 在途与 Future 队列 | 见 §1.1 源码入口地图 |
| `_wait_for_output` | 等待执行 Future，期间可处理输入 | 见 §1.1 源码入口地图 |
| `post_step` | 更新 speculative draft token 信息 | 见 §1.1 源码入口地图 |
| `Executor.execute_model` | 执行计划 dispatch | 见 §1.1 源码入口地图 |
| `Executor.collective_rpc` | Worker 集合 RPC / 广播 | 见 §1.1 源码入口地图 |
| `Worker.execute_model` | Worker 侧执行入口 | 见 §1.1 源码入口地图 |
| `ModelRunnerOutput` | 执行结果数据结构 | 见 §1.1 源码入口地图 |

> 行号策略：本篇对 `EngineCore.step()` 与 `step_with_batch_queue()` 的行号已按固定分支 `core.py` 的 Raw 内容核对。Executor / Worker 内部函数只给出固定分支目录入口，不把 upstream main 的实现或行号冒充为本分支已核实结果。

---

## 13. 本篇总结

Executor 的核心任务是把 EngineCore 的执行计划转化为 Worker 拓扑上的真实执行，并把执行结果安全地带回 EngineCore。

```text
SchedulerOutput
      │
      ▼
EngineCore.step()
      │
      ▼
Executor.execute_model()
      │
      ▼
Worker dispatch / collective RPC
      │
      ▼
Worker.execute_model()
      │
      ▼
Model Runner / GPU execution
      │
      ▼
Future / result aggregation
      │
      ▼
EngineCore waits for output
      │
      ▼
Scheduler.update_from_output()
```

请记住四个边界：

1. Scheduler 决定“做什么”；Executor 决定“交给谁执行”。
2. Executor 组织 Worker；Worker 负责本地设备与模型执行入口。
3. Model Runner 消费执行计划并组织 forward；它不是 Executor 的同义词。
4. `Future` / batch queue 管理异步执行生命周期；不能把提交、GPU 完成和结果回传当成同一时刻。

**下一篇：07｜GPU Worker：设备初始化、模型加载与 Worker 执行入口。**

