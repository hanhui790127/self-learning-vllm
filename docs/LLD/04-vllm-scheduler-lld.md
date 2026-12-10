# vLLM V1：Scheduler：请求调度、Token Budget 与 Continuous Batching（详细设计 LLD）

> 对应 HLD：`04-scheduler.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

把活跃请求集合转换为每轮可执行的 SchedulerOutput，统筹 token budget、请求槽位、KV slots、公平性和抢占。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![Scheduler：请求调度、Token Budget 与 Continuous Batching架构边界](assets/04-scheduler-architecture.svg)

把活跃请求集合转换为每轮可执行的 SchedulerOutput，统筹 token budget、请求槽位、KV slots、公平性和抢占。

### 1.1 主要源码入口

- [`vllm/v1/core/sched/scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)
- [`vllm/v1/core/sched/output.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py)
- [`vllm/v1/request.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py)
- [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| Request | 单请求的 token 进度、状态、优先级、输出 token、KV block 等调度状态载体 |
| token_budget | 本轮可处理 token 的总预算 |
| request slots | 本轮/批次可容纳的请求槽位，不等于 token budget |
| SchedulerOutput | 本轮执行描述，是 Executor 的输入契约 |
| ModelRunnerOutput | 执行结果，按 request_id 回写，不能按数组位置想当然匹配 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `Scheduler.schedule()` | 1 | 以固定分支源码定义/调用点为准 |
| `Scheduler._update_after_schedule()` | 2 | 以固定分支源码定义/调用点为准 |
| `Scheduler.update_from_output()` | 3 | 以固定分支源码定义/调用点为准 |
| `Scheduler._preempt_request()` | 4 | 以固定分支源码定义/调用点为准 |
| `KVCacheManager.allocate_slots()` | 5 | 以固定分支源码定义/调用点为准 |
| `RequestQueue` | 6 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![Scheduler：请求调度、Token Budget 与 Continuous Batching核心生命周期](assets/04-scheduler-lifecycle.svg)

1. EngineCore.step() 调用 Scheduler.schedule()
2. 初始化本轮 token_budget、请求槽位和输出累积结构
3. 优先遍历 RUNNING 请求，计算本轮可继续执行的 token 数
4. 按剩余 budget、模型长度和 chunked prefill 规则裁剪工作量
5. 向 KVCacheManager 请求 slots；资源不足时尝试释放/抢占
6. 再遍历 WAITING 队列，依据优先级/队列策略准入新请求
7. 把本轮请求、token 数、block IDs 和辅助元数据写入 SchedulerOutput
8. _update_after_schedule() 先登记已安排状态，避免异步窗口内状态失配
9. 模型输出按 request_id 对齐，update_from_output() 推进 token、完成/抢占状态

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. Scheduler ↔ KVCacheManager：调度准入必须同时满足 token 预算与 KV slot 可用性
2. Scheduler ↔ EngineCore：前者输出执行计划和状态更新，后者驱动迭代
3. Scheduler ↔ Model Runner：通过 SchedulerOutput / ModelRunnerOutput 交换批次描述与结果
4. Scheduler ↔ KV Connector：远端 KV 等待/加载状态影响请求是否能被安排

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

- RUNNING 与 WAITING 是不同准入阶段，不能把调度简化为单一 FCFS 队列
- token_budget 与请求槽位是两类约束；满足其一不代表能调度
- allocate_slots() 返回 None 表示资源条件不满足，不是普通空结果
- 异步执行下可能收到 stale output，必须结合 request_id 和状态校验
- Chunked Prefill 改变的是长 prompt 的分段调度，不是把模型输入语义切坏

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

1. [`vllm/v1/core/sched/scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)
2. [`vllm/v1/core/sched/output.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py)
3. [`vllm/v1/request.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py)
4. [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)

### 10.2 本地检索命令

1. `rg -n "def schedule|def _update_after_schedule|def update_from_output|def _preempt_request" vllm/v1/core/sched/scheduler.py`
2. `追踪 SchedulerOutput 定义及其字段写入点`
3. `检查 Request 状态枚举和 RUNNING/WAITING 队列迁移`
4. `对照 KVCacheManager.allocate_slots() 的失败分支理解 preemption`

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

把活跃请求集合转换为每轮可执行的 SchedulerOutput，统筹 token budget、请求槽位、KV slots、公平性和抢占。

必须牢牢记住：

- RUNNING 与 WAITING 是不同准入阶段，不能把调度简化为单一 FCFS 队列
- token_budget 与请求槽位是两类约束；满足其一不代表能调度
- allocate_slots() 返回 None 表示资源条件不满足，不是普通空结果
- 异步执行下可能收到 stale output，必须结合 request_id 和状态校验

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. Scheduler 在 V1 架构中的位置
- 1.1 上游输入
- 1.2 下游输出
- 2. 核心调度模型：不是 Prefill 阶段与 Decode 阶段二选一
- 2.1 用一个简化例子理解
- 3. 关键数据结构与状态
- 3.1 Request：单个请求的调度状态载体
- 3.2 两类预算：Token 预算与请求槽位
- 3.3 `token_budget` 与 `input_budget` 为什么同时存在？
- 4. `schedule()`：每一轮如何形成执行计划
- 4.1 初始化本轮状态
- 4.2 先处理 RUNNING 队列
- 4.3 长 Prefill 的公平性与 Chunked Prefill
- 4.4 预算裁剪与模型长度限制
- 4.5 KV slots 分配：资源可用性决定是否能真正调度
- 4.6 分配失败与 Preemption
- 4.7 再处理 WAITING 队列
- 4.8 构造 `SchedulerOutput`
- 4.9 `_update_after_schedule()`：先登记已安排工作
- 5. `update_from_output()`：执行结果如何反馈给 Scheduler
- 5.1 为什么输出要按 request ID 对齐？
- 5.2 Stale Output：异步执行下的旧结果
- 6. Continuous Batching：动态批处理的真实含义
- 6.1 与静态 Batch 的区别
- 6.2 一个请求的典型状态变化
- 6.3 Chunked Prefill 对吞吐和延迟的意义
- 7. 调度策略与公平性
- 7.1 FCFS 与 Priority 的边界
- 7.2 为什么会跳过队首请求？
- 8. 并发、异步与执行边界

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `Scheduler.schedule()` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/v1/core/sched/scheduler.py` |
| 2 | `Scheduler._update_after_schedule()` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/v1/core/sched/output.py` |
| 3 | `Scheduler.update_from_output()` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/request.py` |
| 4 | `Scheduler._preempt_request()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_manager.py` |
| 5 | `KVCacheManager.allocate_slots()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_manager.py` |
| 6 | `RequestQueue` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_manager.py` |

## 附录 B：配套 SVG 资源

- `assets/04-scheduler-architecture.svg`：子系统架构边界图。
- `assets/04-scheduler-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
