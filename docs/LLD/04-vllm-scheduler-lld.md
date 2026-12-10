# vLLM V1：Scheduler：请求调度、Token Budget 与 Continuous Batching（详细设计 LLD · 深化修订版）

> 对应 HLD：`04-scheduler.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 把多个请求的 token 进度和 KV 资源约束合并为每轮可执行的 SchedulerOutput。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Scheduler：请求调度、Token Budget 与 Continuous Batching架构图](assets/04-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)
- [vllm/v1/request.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py)
- [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
- [vllm/v1/outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['Request', 'RequestStatus', 'num_computed_tokens'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | Request；RequestStatus；num_computed_tokens；num_tokens_with_spec；num_output_placeholders；num_in_flight_tokens；SchedulerOutput；CachedRequestData；num_scheduled_tokens；req_to_new_blocks | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `Request` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `RequestStatus` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `num_computed_tokens` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `num_tokens_with_spec` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `num_output_placeholders` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `num_in_flight_tokens` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `SchedulerOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `CachedRequestData` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `num_scheduled_tokens` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `req_to_new_blocks` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | `Scheduler.schedule()` | 一轮调度的主入口；建立预算、候选队列、资源映射和输出描述。 | 见 §1.1 源码入口地图 |
| 2 | `schedule()` 内 RUNNING 队列处理阶段（逻辑阶段） | 优先推进已有 RUNNING 请求，处理 chunked prefill/decode 与预算裁剪。 | [vllm/v1/request.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py) |
| 3 | `schedule()` 内 WAITING/PREEMPTED 准入阶段（逻辑阶段） | 尝试准入 WAITING/PREEMPTED 请求，结合 prefix hit 与 KV 分配。 | [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py) |
| 4 | `KVCacheManager.get_computed_blocks()` | 查询可复用的本地 prefix blocks。 | 见 §1.1 源码入口地图 |
| 5 | `KVCacheManager.allocate_slots()` | 为本轮新 token/Lookahead 申请 KV slots；资源不足可返回 None。 | 见 §1.1 源码入口地图 |
| 6 | `_update_after_schedule()` | 提交本轮调度记账，更新 in-flight/占位等状态。 | 见 §1.1 源码入口地图 |
| 7 | `Scheduler.update_from_output()` | 根据模型执行结果推进 num_computed_tokens、输出 token 和完成状态。 | 见 §1.1 源码入口地图 |
| 8 | Scheduler 抢占路径 / `KVCacheManager.free()` | 在资源压力或请求终止时回收运行态资源。 | [vllm/v1/outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py) |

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
初始化 token/input budget -> 调度 RUNNING -> 裁剪 chunk/token -> KV slots 申请 -> 准入 WAITING -> 生成 SchedulerOutput -> 执行后 update_from_output
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Scheduler：请求调度、Token Budget 与 Continuous Batching主流程图](assets/04-02-main-flow.svg)

### 4.1 schedule 的阶段化读法
不要只把 `schedule()` 看成一个排序函数。它至少包含：准备本轮状态与预算；扫描 RUNNING 请求并计算 token deficit；按预算裁剪本轮 query；为候选请求申请 KV slots；资源不足时选择抢占对象并重试/停止；再尝试 WAITING/PREEMPTED 准入；构造 `SchedulerOutput`；最后把本轮已安排工作记账到 Request 状态。每个阶段都可能改变后续候选集合。

### 4.2 Token budget 与 request capacity
Token budget 控制一次模型执行要处理多少 token 工作量，request capacity 控制本轮 batch 可容纳多少条请求/状态槽位。两者不能互相替代：很多短 decode 请求可能 token 总量很小但 request 数很多；一个长 prefill 则可能 request 数为 1 却耗尽 token budget。Speculative decoding 还会占用 draft slots，使可用于输入 token 的预算变化。

### 4.3 RUNNING 与 WAITING 的先后
优先推进 RUNNING 能避免已经占用 KV blocks 的请求长期停滞；WAITING 准入则要结合 prefix hit、完整输入是否必须 fit、watermark 和剩余 block。FCFS 是队列策略，不意味着任何时候都必须调度队首：队首资源需求无法满足时，系统可能跳过或暂缓，以提升可执行工作量。

### 4.4 update_from_output 是状态提交点
SchedulerOutput 是计划，不是已完成事实。只有 ModelRunnerOutput 回来后，Scheduler 才能确认哪些 token 真正完成、哪些 speculative token 被接受/拒绝、请求是否结束、哪些 in-flight 记账需要清除。异步执行下可能有 stale output，因此要结合 request ID、scheduled token 数和 stale token 记账判断是否可应用。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 初始化 token/input budget | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | 调度 RUNNING | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | 裁剪 chunk/token | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | KV slots 申请 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | 准入 WAITING | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | 生成 SchedulerOutput | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | 执行后 update_from_output | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Scheduler：请求调度、Token Budget 与 Continuous Batching协作闭环](assets/04-03-collaboration.svg)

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

本篇重点对象：`Request；RequestStatus；num_computed_tokens；num_tokens_with_spec；num_output_placeholders；num_in_flight_tokens；SchedulerOutput；CachedRequestData；num_scheduled_tokens；req_to_new_blocks`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)
2. [vllm/v1/request.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py)
3. [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
4. [vllm/v1/outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)

### 10.2 本地检索命令

```bash
rg -n "schedule|_schedule_running_reqs|_schedule_waiting_reqs|get_computed_blocks|allocate_slots" vllm/
rg -n "class .*|def .*" vllm/v1/core/sched/scheduler.py vllm/v1/request.py vllm/v1/core/kv_cache_manager.py vllm/v1/outputs.py
```

### 10.3 建议验证场景

构造长 prompt + 多短 decode、KV 紧张、priority/FCFS、chunked prefill、speculative slots 与异步 PP 场景；逐轮记录预算扣减、状态变化和 block 分配结果。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

把多个请求的 token 进度和 KV 资源约束合并为每轮可执行的 SchedulerOutput。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？


## 源码行级定位：本轮已核验的定义入口

以下行号来自固定分支 `v0.35.0-study` 的 GitHub 源码页面；它们只标记已实际定位的函数定义，不代表所有间接调用点。

| 符号 | 固定分支源码位置 | 核验说明 |
|---|---|---|
| `Scheduler.schedule()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449) | 调度主入口；源码注释明确说明无独立 prefill/decode phase。 |

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `Scheduler.schedule()` | 一轮调度的主入口；建立预算、候选队列、资源映射和输出描述。 | 见 §1.1 源码入口地图 |
| `schedule()` 内 RUNNING 队列处理阶段（逻辑阶段） | 优先推进已有 RUNNING 请求，处理 chunked prefill/decode 与预算裁剪。 | [vllm/v1/request.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py) |
| `schedule()` 内 WAITING/PREEMPTED 准入阶段（逻辑阶段） | 尝试准入 WAITING/PREEMPTED 请求，结合 prefix hit 与 KV 分配。 | [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py) |
| `KVCacheManager.get_computed_blocks()` | 查询可复用的本地 prefix blocks。 | 见 §1.1 源码入口地图 |
| `KVCacheManager.allocate_slots()` | 为本轮新 token/Lookahead 申请 KV slots；资源不足可返回 None。 | 见 §1.1 源码入口地图 |
| `_update_after_schedule()` | 提交本轮调度记账，更新 in-flight/占位等状态。 | 见 §1.1 源码入口地图 |
| `Scheduler.update_from_output()` | 根据模型执行结果推进 num_computed_tokens、输出 token 和完成状态。 | 见 §1.1 源码入口地图 |
| Scheduler 抢占路径 / `KVCacheManager.free()` | 在资源压力或请求终止时回收运行态资源。 | [vllm/v1/outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py) |

## 附录 B：配套图文件

- `assets/04-01-architecture.svg`：架构边界与状态归属。
- `assets/04-02-main-flow.svg`：主流程阶段图。
- `assets/04-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 04｜Scheduler：请求调度、Token Budget 与 Continuous Batching

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **核心源码：** [`vllm/v1/core/sched/scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)  
> **相关结构：** [`vllm/v1/core/sched/output.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py)、[`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)

本篇只讨论 Scheduler 如何决定“这一轮让哪些请求执行、每个请求处理多少 token、需要哪些 KV 资源，以及如何把执行计划交给下游”。KV block 的物理组织、prefix cache 的完整算法将在第 05 篇展开；GPU Worker、Model Runner 和 Attention Kernel 的执行细节分别留给后续篇章。

---

## 1. Scheduler 在 V1 架构中的位置

Scheduler 是 EngineCore 每轮执行的调度决策核心。它不负责执行 Transformer，也不负责计算 Attention；它维护请求调度状态，决定本轮执行工作集，并把计划编码为 `SchedulerOutput`。


### 1.1 上游输入

Scheduler 所依据的信息主要来自：

- **请求状态：** `Request` 中的 prompt/output token、已计算 token 数、状态、优先级、到达时间、采样参数等。
- **运行队列：** 已进入 RUNNING 的请求，可能正在 Prefill，也可能处于 Decode。
- **等待队列：** 尚未准入的请求，以及因资源不足而被重新排队的请求。
- **缓存资源状态：** `KVCacheManager` 能否为请求分配所需 KV slots，是否存在可复用 prefix。
- **配置与运行约束：** `max_num_batched_tokens`、`max_num_seqs`、`max_num_scheduled_tokens`、chunked prefill、调度策略、并行执行 cadence 等。
- **上一轮执行反馈：** `ModelRunnerOutput`，用于推进请求状态、处理采样结果、结束请求或修正 speculative decoding 相关计数。

### 1.2 下游输出

Scheduler 生成 `SchedulerOutput`，核心语义是“本轮执行计划”，其中包括：

- 新进入本轮执行集合的请求及其必要输入信息；
- 已在运行请求的增量输入信息；
- 每个请求本轮要处理的 token 数；
- speculative decoding 相关 token 信息；
- 本轮被抢占或已结束的请求 ID；
- KV cache / connector / encoder 等需要交给执行侧的元数据。

**重要边界：** `SchedulerOutput` 是 Scheduler 与 Model Executor 之间的数据合同，不是 GPU kernel 参数的简单别名。后续执行层会把它进一步转换为 Model Runner 所需的输入和执行元数据。

---

## 2. 核心调度模型：不是 Prefill 阶段与 Decode 阶段二选一

`Scheduler.schedule()` 的源码注释明确指出：Scheduler 内部没有独立的“Prefill phase”或“Decoding phase”。调度器关注的是每个请求：

- `num_computed_tokens`：已经完成计算的 token 位置；
- `num_tokens_with_spec`：当前需要覆盖的 token 目标位置，考虑 prompt、output 和 speculative token；
- `num_output_placeholders`：异步调度场景下，对尚未返回的输出所做的占位记账。

调度器的目标是：为每个请求分配本轮 token，使其计算进度逐步追上当前 token 目标。

这套抽象能统一覆盖：

1. 普通 Prefill；
2. 普通 Decode；
3. Chunked Prefill；
4. Prefix Cache 命中后从部分计算位置继续；
5. Speculative Decoding；
6. 异步执行和多个 in-flight step；
7. 某些模型特有的 token 对齐与 checkpoint 约束。

### 2.1 用一个简化例子理解

假设请求 A 的 prompt 有 4,000 tokens，当前还没有计算；请求 B 已完成 Prefill，进入 Decode。

在同一轮调度中，Scheduler 可能：

- 为 A 安排 1,024 个 prompt tokens；
- 为 B 安排 1 个新 token；
- 如果剩余 token budget 允许，再为请求 C 准入并安排一段 Prefill。

因此，“Prefill”和“Decode”描述的是请求当前需要完成的工作类型，而不是 Scheduler 每轮只能选择其中一种的全局模式。

---

## 3. 关键数据结构与状态

### 3.1 Request：单个请求的调度状态载体

`Request` 是 Scheduler 决策的基本对象。阅读时尤其要区分以下概念：

| 字段 / 概念 | 含义 | 调度中的用途 |
|---|---|---|
| `request_id` | 请求标识 | 关联队列、KV blocks、输出 |
| `status` | 请求状态 | WAITING / RUNNING / PREEMPTED 等状态迁移 |
| `num_tokens` | 当前请求 token 长度视图 | 判断是否仍有 token 需要计算 |
| `num_tokens_with_spec` | 含 speculative token 的目标 token 数 | 计算本轮待处理量 |
| `num_computed_tokens` | 已计算 token 数 | 计算进度位置 |
| `num_output_placeholders` | 尚未返回的输出占位 | 异步调度时避免重复或越界调度 |
| `priority` | 优先级 | PRIORITY 策略选择 victim |
| `arrival_time` | 到达时间 | 优先级相同时辅助排序 |

注意：不同状态字段并不等价。`num_computed_tokens` 是计算进度，不是输出 token 数；`num_output_placeholders` 也不是已确认生成的 token。

### 3.2 两类预算：Token 预算与请求槽位

Scheduler 初始化和 `schedule()` 中存在多种约束，不能把它们混为一个“batch size”。

| 约束 | 代码概念 | 主要限制对象 |
|---|---|---|
| 单轮 token 工作量 | `max_num_scheduled_tokens` / `token_budget` | 本轮计划处理的 token 总量 |
| 输入 token 预算 | `max_num_batched_tokens` / `input_budget` | 本轮输入侧可容纳的 token 工作量；还需为 draft slots 留空间 |
| 同时运行请求数 | `max_num_seqs` → `max_num_running_reqs` | Model Runner 可承载的运行请求槽位 |
| 活跃请求准入数 | `max_num_active_seqs` → `max_num_active_reqs`（若配置） | 准入 RUNNING 的请求数量上限 |
| Encoder 输入预算 | `max_num_encoder_input_tokens` | 多模态 / Encoder 输入计算量 |
| 单请求模型长度 | `max_model_len` | 防止 token 位置越过模型最大上下文 |

源码中 `max_num_scheduled_tokens` 若显式配置则使用该值，否则回退到 `max_num_batched_tokens`。这两个概念有关联，但不能假设所有配置场景下它们始终相等。

### 3.3 `token_budget` 与 `input_budget` 为什么同时存在？

`token_budget` 是本轮调度总 token 工作量的主预算。`input_budget` 来自 `max_num_batched_tokens`，在 speculative decoding 场景下还要扣除 `draft_slots`，因此代码在计算每个请求本轮 token 数时会同时受两者限制。

可把它理解为：

```text
本请求本轮 token 数
    <= 当前请求尚待计算的 token 数
    <= token_budget 剩余额度
    <= input_budget - draft_slots
    <= max_model_len 允许的剩余位置
```

实际实现还会经过 encoder 输入预算、Mamba block 对齐、prefill lookahead 等额外裁剪，因此这只是理解主干的上界关系，不是完整的可执行公式。

---

## 4. `schedule()`：每一轮如何形成执行计划

源码入口：[`Scheduler.schedule()`，scheduler.py#L3449](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449)


### 4.1 初始化本轮状态

每轮开始，Scheduler 准备：

- `scheduled_new_reqs`：本轮新准入的请求；
- `scheduled_running_reqs`：本轮安排执行的既有运行请求；
- `preempted_reqs`：本轮因资源约束而被抢占的请求；
- `req_to_new_blocks`：请求与新分配 KV blocks 的关联；
- `num_scheduled_tokens`：request ID 到本轮 token 数的映射；
- `token_budget`：本轮最大 scheduled token 数；
- `input_budget`：本轮输入 token 预算；
- speculative decoding、encoder 输入和统计相关状态。

若 Scheduler 处于 `PAUSED_ALL`，token budget 被置为 0，本轮不安排请求。若配置了 PP microbatch cap，还会进一步限制预算。

### 4.2 先处理 RUNNING 队列

源码在 `schedule()` 中明确先遍历 `self.running`。

对每个 running request，调度器会检查：

1. 是否已经确定不需要再安排额外 step；
2. 是否满足 pipeline parallel + async scheduling 的 decode cadence；
3. 是否因为 DP prefill balancing 而暂缓当前 prefill chunk；
4. 是否存在尚未完成的 encoder-cache transfer；
5. 计算当前尚待处理的 token 数；
6. 依照 token/input budget、最大模型长度和其他约束裁剪本轮 token 数。

这说明 running 请求并不意味着每一轮都必然被执行。一个请求可能因 cadence、传输等待或预算等条件在本轮被跳过。

### 4.3 长 Prefill 的公平性与 Chunked Prefill

当启用 chunked prefill 且存在多个 eligible requests 时，Scheduler 可以启用 `long_prefill_token_threshold`，避免单个长 Prefill 消耗掉几乎全部 token budget。

若 adaptive threshold 开启，源码还会根据 eligible request 数量计算一个公平份额下限，避免阈值把单个请求切得过小。

对一个长 Prompt，可能形成如下过程：

```text
Prompt:  [--------------------------------------]

Step 1:  [##########..............................]
Step 2:  [..........##########....................]
Step 3:  [....................##########..........]
Step 4:  [..............................##########]
```

每个 chunk 都是独立调度迭代的一部分。请求在多个 step 中逐渐完成 Prefill，而不是必须在一个巨大 batch 中一次性完成。

### 4.4 预算裁剪与模型长度限制

running request 的待处理 token 数，核心上由目标 token 数减去已计算 token 数得到；随后依次受以下条件约束：

- 长 Prefill 阈值；
- 当前 `token_budget`；
- `input_budget - draft_slots`；
- `max_model_len` 剩余位置；
- 特定模型所需的 Mamba block alignment；
- Encoder 输入调度预算；
- 多模块 MTP prefill lookahead。

当裁剪结果为 0 时，源码选择跳过当前请求并继续遍历后续请求，而不是总是直接终止本轮遍历。这意味着调度行为不必严格等价于“遇到第一个无法调度的请求就停止”的简单 FCFS。

### 4.5 KV slots 分配：资源可用性决定是否能真正调度

token 预算允许，并不代表请求一定能执行。Scheduler 还要调用：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```

这一步是 Scheduler 与 KV Cache Manager 的关键边界：

- Scheduler 决定“我希望本轮给这个请求安排多少 token”；
- KV Cache Manager 判断“为了这些 token，是否能提供足够的 KV cache slots”；
- 分配成功，Scheduler 才能把该请求纳入本轮执行计划；
- 分配失败，则可能触发抢占逻辑，或因为异步 connector 的 pending block frees 而暂时无法立即处理。

本篇不展开 block pool、prefix hash、block refcount、copy-on-write 等机制；这些属于第 05 篇。

### 4.6 分配失败与 Preemption

如果 `allocate_slots()` 失败，Scheduler 会尝试选择一个 victim：

- `SchedulingPolicy.PRIORITY`：按 `(priority, arrival_time)` 选择最差优先级请求；
- 其他策略：从 `running` 队列尾部选择请求。

源码随后检查该请求的 blocks 是否能够安全释放。如果不能立即释放（例如 deferred free 等约束），本轮可能无法继续通过抢占获得空间。

若 victim 已经在本轮被安排过，Scheduler 必须撤销其本轮安排，并恢复对应 token/input budget 与相关临时数据；否则本轮计划会留下不一致的资源记账。

若 victim 尚未在本轮执行，则通过 `_preempt_request()` 将其转为 `PREEMPTED`，释放其 KV / encoder 资源，并重新放回 waiting 队列。被抢占请求之后会重新经历准入与计算过程。

**重要：** Preemption 不是简单地把请求从 GPU batch 中删除。它涉及请求状态、KV block 生命周期、异步 in-flight 输出、encoder cache、speculative token 状态以及队列顺序等多个方面。

### 4.7 再处理 WAITING 队列

在运行请求完成本轮处理后，Scheduler 会继续尝试从 waiting 队列准入新请求。准入需要同时满足：

- 活跃请求数限制；
- 本轮 token/input budget；
- KV cache 分配成功；
- 相关 encoder / connector 条件；
- pause、throttle 或其他运行约束。

新请求通常需要先建立 prefix-cache 命中与计算起点等信息，再申请本轮需要的 KV slots。只有满足调度条件，才会进入本轮 `scheduled_new_reqs` 和 `num_scheduled_tokens`。

注意 running 与 waiting 的处理顺序体现了连续批处理的关键：先尽量推进已有运行请求，再利用剩余资源接纳新请求；但具体准入策略还受到调度策略与配置影响。

### 4.8 构造 `SchedulerOutput`

调度决策完成后，Scheduler 组装 `SchedulerOutput`。从系统职责上看，它把 Scheduler 内部的队列和资源状态转化成执行侧可消费的计划。

重点理解以下字段族（以本分支 `output.py` 的实际 dataclass 定义为准）：

| 字段族 | 作用 |
|---|---|
| `scheduled_new_reqs` | 本轮新请求的完整/必要输入描述 |
| `scheduled_cached_reqs` | 已运行请求本轮的增量描述 |
| `num_scheduled_tokens` | 每个请求本轮需要处理的 token 数 |
| `total_num_scheduled_tokens` | 本轮 token 总数 |
| `scheduled_spec_decode_tokens` | speculative decoding 的 token 计划 |
| `preempted_req_ids` | 本轮被抢占请求 ID |
| `finished_req_ids` | 在两轮之间已结束的请求 ID |
| encoder / KV connector metadata | 多模态输入、远端 KV、缓存传输等执行侧元数据 |

不同配置下，输出还可能携带 KV block copies、Mamba prefill checkpoints、结构化输出标志、异步 KV 状态等字段。不要把这些可选字段误认为每个请求、每轮都会存在。

### 4.9 `_update_after_schedule()`：先登记已安排工作

源码在返回 `SchedulerOutput` 前会调用 `_update_after_schedule()`。

该步骤的重要作用是推进调度侧的计算进度记账，并增加 in-flight token 计数。为什么要在模型执行完成之前更新？

因为在异步调度中，Scheduler 可能在上一轮结果尚未完全回传时继续安排后续工作。它必须知道哪些 token 已经被放进 in-flight 执行，避免重复调度同一段输入。

因此需要区分：

- **已安排（scheduled）**：本轮工作已经进入执行计划；
- **已执行完成（completed）**：下游计算已经完成；
- **已采样输出（sampled）**：模型执行后产生并回传的 token。

这三个时间点在同步单轮执行时看起来很接近，在 async / PP 场景下则可能明显分离。

---

## 5. `update_from_output()`：执行结果如何反馈给 Scheduler

`update_from_output(scheduler_output, model_runner_output)` 是 Scheduler 的反馈入口。它把本轮 Model Runner 的输出重新合并到请求生命周期状态中。

主要工作包括：

1. 读取 sampled token IDs、logprobs、pooler output 等模型结果；
2. 处理 KV connector 接收失败、无效 block 等情况；
3. 处理异步执行下的 stale output 和 in-flight token 计数；
4. 将本轮输出与 request ID 对齐；
5. 更新请求生成 token；
6. 检查 stop token、stop string、max_tokens、max_model_len 等结束条件；
7. 完成请求时释放或安排释放相关资源；
8. 对仍需继续执行的请求保留运行状态；
9. 生成 EngineCore 可继续向上游返回的输出结构。

### 5.1 为什么输出要按 request ID 对齐？

执行侧的 batch 是本轮计划的结果，而请求可能在执行期间被取消、结束或抢占。Scheduler 不能简单假设“当前请求队列下标”和“模型输出下标”永远相同。

因此实现中会根据 `model_runner_output.req_ids` 建立 request index 映射，再按本轮 `num_scheduled_tokens` 处理各请求结果。这样可以在请求状态已经变化时正确识别输出归属。

### 5.2 Stale Output：异步执行下的旧结果

当请求被抢占或重置时，可能仍有已经提交给执行侧、但尚未返回的 in-flight 工作。

Scheduler 需要识别这些输出是否已经过期：

- 某些 stale output 仍需被消费，以保持 speculative decoding 等计数的一致性；
- 某些 drop-mode stale output 必须直接丢弃，避免旧结果污染请求新的计算进度；
- `num_stale_output_tokens` 等记账确保异步返回结果不会被错误地当作当前有效进度。

这也是为什么 Preemption 不只是队列操作：它必须和异步执行边界协调。

---

## 6. Continuous Batching：动态批处理的真实含义


Continuous Batching 的核心不是“batch 中的请求始终固定”，而是：

- 每一轮都重新执行调度；
- 已完成请求可以退出；
- 新请求可以在后续 step 加入；
- 正在 Prefill 的请求可以被切分为多个 chunk；
- Decode 请求通常每轮只需处理很少的新增 token；
- 每轮参与执行的请求集合和每个请求的 token 数都可能不同。

### 6.1 与静态 Batch 的区别

| 静态 Batch 思路 | Continuous Batching 思路 |
|---|---|
| 等待一组请求凑齐 | 请求到达后按资源准入 |
| 一个 batch 的生命周期相对固定 | 每轮重新组织执行集合 |
| 慢请求可能拖住整批请求 | 完成请求可退出，空出的资源可被新请求使用 |
| Prefill/Decode 工作量可能差异很大 | Scheduler 按 token 预算混合安排不同工作 |

### 6.2 一个请求的典型状态变化

```text
WAITING
   │  准入成功：token budget + KV slots 等条件满足
   ▼
RUNNING
   │  Prefill 尚未完成：下一轮继续安排 chunk
   │  Prefill 完成：进入持续 Decode
   │  生成停止条件满足：FINISHED
   │  资源不足：PREEMPTED
   ▼
FINISHED / PREEMPTED
                 │
                 └── PREEMPTED 请求释放资源并回到 waiting，等待重新准入
```

这是概念状态图。实际状态枚举和状态更新条件应以 `vllm/v1/request.py` 与 Scheduler 实现为准。

### 6.3 Chunked Prefill 对吞吐和延迟的意义

长 Prompt 若一次性占用大量 token budget，会让其他 Decode 请求等待更久。Chunked Prefill 将长 Prompt 切成多段，使 Scheduler 有机会在不同 step 中穿插其他请求。

它带来的权衡：

- **优势：** 降低长 Prefill 对其他请求的阻塞；改善 Decode 请求的调度机会；提升混合负载下资源利用率。
- **代价：** 请求需要跨多个 step 保存进度；每轮要重新调度；chunk 边界可能受 KV block 对齐、prefix cache 和模型特性限制。
- **注意：** Chunked Prefill 并不意味着 Prefill 和 Decode 使用两个独立 GPU 执行器。

---

## 7. 调度策略与公平性

### 7.1 FCFS 与 Priority 的边界

Scheduler 支持不同调度策略。源码中当 KV allocation 失败需要抢占时，victim 选择会根据 `SchedulingPolicy` 分支：

- Priority 策略：优先级与到达时间共同决定 victim；
- 非 Priority 路径：从 running 队列尾部选择 victim。

这不应被简化成“整个 Scheduler 只有一个全局排序规则”。运行队列遍历、waiting 队列排序、优先级抢占以及某些跳过请求的分支，需要结合各自实现理解。

### 7.2 为什么会跳过队首请求？

例如某个请求因 encoder cache 不足、Mamba block alignment 或 prefill lookahead 限制，本轮可安排 token 数为 0。源码在这类路径中会继续遍历其他请求，让后续可运行请求利用剩余预算。

这提高了资源利用率，但也意味着不能仅凭队列顺序推断每轮执行顺序。

---

## 8. 并发、异步与执行边界

### 8.1 同步路径的直观时序

```text
EngineCore
  ├─ Scheduler.schedule()
  ├─ Model Executor 执行 SchedulerOutput
  └─ Scheduler.update_from_output()
       └─ 更新 Request 状态并产生 EngineCoreOutputs
```

### 8.2 Async / Pipeline Parallel 下的差异

多个 step 可能处于 in-flight 状态。Scheduler 的调度进度可能领先于执行结果回传，因此会使用：

- `num_output_placeholders`：记录尚未回来的输出占位；
- `num_in_flight_tokens`：记录已调度但尚未完成回传的 token；
- `next_decode_eligible_step`：约束某些 PP + async decode 的调度 cadence；
- stale output 相关计数：区分旧执行结果和当前有效输出；
- deferred block free：避免正在执行的 step 仍读写 KV block 时，该 block 被过早复用。

这与 Linux 内核中的异步 I/O / DMA 生命周期有相似之处：提交工作、设备执行完成、完成事件回收资源是不同阶段；不能在提交时就把资源视为已经安全回收。

### 8.3 KV Connector 与 Scheduler 的关系

启用 KV Connector 时，Scheduler 还需协调远端 KV 的加载、保存与本地 block 生命周期。调度器可能因为远端 KV load 状态而暂缓请求，也可能在 connector 结果返回后调整计算进度。

但 Scheduler 并不负责网络传输本身。它组织 connector metadata 和调度时机；具体传输与 Worker 侧行为属于 connector / executor 边界。

---

## 9. 从 Linux 内核开发视角理解 Scheduler

| vLLM Scheduler 概念 | 可类比的系统软件概念 | 类比边界 |
|---|---|---|
| running / waiting 队列 | runnable / wait queue | 请求调度不是 CPU 线程调度 |
| token budget | 每轮工作配额 / quota | token 不是 CPU 时间片 |
| KV allocation | 页框 / 内存资源申请 | KV block 具有模型层和序列生命周期语义 |
| preemption | 任务抢占 / 资源回收 | 被抢占请求可能需要重新计算 KV |
| SchedulerOutput | 提交给执行后端的 work descriptor | 不等于硬件命令队列 |
| update_from_output | completion path / completion processing | 还要处理采样和请求协议语义 |
| deferred block free | 延迟释放 / RCU-like lifetime discipline | 具体同步机制不同，不能视为 RCU 实现 |

建议重点关注三个系统问题：

1. **资源所有权：** 一个 KV block 什么时候分配、什么时候可被复用？
2. **异步生命周期：** 请求被取消或抢占时，已提交执行的工作如何处理？
3. **调度公平性：** 如何在长 Prefill、短 Decode 和新请求之间分配有限 token 与 KV 容量？

---

## 10. 性能分析：应该观察什么

| 指标 / 现象 | 可能说明的问题 | 进一步检查 |
|---|---|---|
| 每轮 scheduled tokens 很低 | token budget 未用满，或请求被资源/状态条件阻塞 | waiting/running 数、KV blocks、connector 状态 |
| waiting 长队列持续增长 | 准入速度低于请求到达速度 | max active seqs、KV 容量、prefill 配额 |
| preemption 频繁 | KV 容量不足或请求工作集过大 | block 分配失败、请求长度分布 |
| 长 Prefill 持续切块 | chunked prefill 正在发挥作用，也可能阈值偏小 | threshold、batch token budget、吞吐/TTFT |
| Decode 延迟抖动 | 长 Prefill、PP cadence、KV transfer 或调度预算竞争 | 每轮调度明细、step latency |
| 大量请求处于 KV fetch wait | 远端 KV 传输成为瓶颈 | connector load stage、传输带宽与完成时间 |
| Scheduler CPU 时间偏高 | 每轮遍历与元数据组装成本可能过高 | 请求数、`num_scheduled_tokens` 数量、profile |

Scheduler 的性能不是只看 GPU 利用率。它决定 GPU 每轮收到怎样的工作集，因此 token budget 使用率、waiting 队列长度、KV 分配失败和调度耗时都值得一起观察。

---

## 11. 源码阅读路线

建议按以下顺序阅读固定分支源码：

1. [`Scheduler.__init__()` 与调度约束初始化](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：看队列、budget、KV manager、policy 和配置如何建立。
2. [`Scheduler.schedule()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449)：主调度算法入口。
3. [`Scheduler._preempt_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：理解抢占、释放和回队。
4. [`Scheduler._update_after_schedule()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：理解已调度 token 与 in-flight 状态记账。
5. [`Scheduler.update_from_output()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：理解执行结果回流、输出 token 更新和结束处理。
6. [`sched/output.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py)：逐字段理解 SchedulerOutput 数据合同。
7. [`kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：只先追 `allocate_slots()`、`get_computed_blocks()`、block free 等 Scheduler 调用边界；完整机制见第 05 篇。
8. [`request_queue.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/request_queue.py)：理解队列和调度策略的具体实现。
9. [`request.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py)：核对请求状态和 token 记账字段。

### 11.1 关键函数入口索引

| 函数 / 结构 | 本篇阅读目的 | 源码 |
|---|---|---|
| `Scheduler.__init__` | 初始化配置、预算、队列、KV manager、connector | 见 §1.1 源码入口地图 |
| `Scheduler.schedule` | 每轮调度主入口 | 见 §1.1 源码入口地图 |
| `KVCacheManager.allocate_slots` | 检查并申请 KV slots | 见 §1.1 源码入口地图 |
| `Scheduler._preempt_request` | 抢占请求并放回 waiting | 见 §1.1 源码入口地图 |
| `Scheduler._update_after_schedule` | 推进 scheduled / in-flight token 记账 | 见 §1.1 源码入口地图 |
| `Scheduler.update_from_output` | 处理执行结果并推进请求生命周期 | 见 §1.1 源码入口地图 |
| `SchedulerOutput` | Scheduler 到执行侧的数据合同 | 见 §1.1 源码入口地图 |
| `RequestQueue` / `SchedulingPolicy` | 队列与策略 | [request_queue.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/request_queue.py) |

> 行号策略：本篇只对已通过目标分支 GitHub Blob 页面确认的 `schedule()` 入口标注行号。其他函数仅提供固定分支文件链接，避免因页面渲染、分支更新或文件行号变化而给出未经核实的行号。

---

## 12. 本篇总结

Scheduler 的核心任务不是“把请求放进一个 batch”，而是每轮根据请求进度、token 配额、KV cache 可用性和执行约束，动态构造一个可执行的工作集合。

把主链记成：

```text
Request queues + Request state
          │
          ▼
Scheduler.schedule()
          │
          ├─ running requests
          ├─ waiting admission
          ├─ token/input budget
          ├─ KV slot allocation
          ├─ preemption / requeue
          ▼
SchedulerOutput
          │
          ▼
Model Executor / Workers
          │
          ▼
ModelRunnerOutput
          │
          ▼
Scheduler.update_from_output()
          │
          └─ Request state / output / resource lifecycle
```

对于 Linux 内核开发者，最值得深入的不是把它类比成某种“CPU 调度器”，而是理解它如何在异步执行环境下维护**请求状态、资源所有权、执行计划与完成反馈**的一致性。

**下一篇：05｜KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理。**

