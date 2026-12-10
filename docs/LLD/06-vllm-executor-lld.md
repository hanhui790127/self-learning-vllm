# vLLM V1：Executor：执行编排、SchedulerOutput 消费与 Worker 调度（详细设计 LLD）

> 对应 HLD：`06-executor.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

解释 EngineCore 如何把 SchedulerOutput 交给单进程/多进程执行后端，如何管理 Worker、Future、batch queue 与执行结果。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![Executor：执行编排、SchedulerOutput 消费与 Worker 调度架构边界](assets/06-executor-architecture.svg)

解释 EngineCore 如何把 SchedulerOutput 交给单进程/多进程执行后端，如何管理 Worker、Future、batch queue 与执行结果。

### 1.1 主要源码入口

- [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor/)
- [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
- [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/)
- [`vllm/v1/outputs.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| SchedulerOutput | 执行计划输入，Executor 不重新决定调度策略 |
| Future | 执行完成句柄，抽象提交与完成之间的时间差 |
| ModelRunnerOutput | Worker 执行结果，可能需要 rank 聚合 |
| Worker RPC 消息 | 控制调用、初始化参数和执行任务的传输载体 |
| KVCacheConfig | EngineCore 计算、Executor 分发、Worker 落地的资源配置 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `Executor.execute_model()` | 1 | 以固定分支源码定义/调用点为准 |
| `Executor.sample_tokens()` | 2 | 以固定分支源码定义/调用点为准 |
| `Executor.collective_rpc()` | 3 | 以固定分支源码定义/调用点为准 |
| `Executor.get_kv_cache_layer_configs()` | 4 | 以固定分支源码定义/调用点为准 |
| `Executor.determine_available_memory()` | 5 | 以固定分支源码定义/调用点为准 |
| `Executor.initialize_from_config()` | 6 | 以固定分支源码定义/调用点为准 |
| `Executor.compile_or_warm_up_model()` | 7 | 以固定分支源码定义/调用点为准 |
| `Executor.shutdown()` | 8 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![Executor：执行编排、SchedulerOutput 消费与 Worker 调度核心生命周期](assets/06-executor-lifecycle.svg)

1. EngineCore 初始化时接收 executor_class 并创建执行后端
2. 通过 collective_rpc / 初始化接口启动 Worker、加载模型和查询 KV cache 能力
3. EngineCore 统筹 KV cache config，再通过 Executor 同步到 Worker
4. Scheduler.schedule() 产生 SchedulerOutput
5. EngineCore 调用 execute_model(scheduler_output, non_block=True)
6. Executor 按后端类型调用单进程 Worker 或多进程 RPC/消息通道
7. Worker 将计划交给 Model Runner 执行
8. Executor 收集/聚合各 rank 结果并完成 Future
9. EngineCore 等待结果，必要时独立触发 sample_tokens()
10. EngineCore 将 ModelRunnerOutput 交回 Scheduler.update_from_output()

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. EngineCore ↔ Executor：稳定执行接口，屏蔽不同 Worker 组织方式
2. Executor ↔ Worker：初始化、RPC、execute、sampling、shutdown
3. Worker ↔ Model Runner：本地设备执行入口
4. Executor ↔ Distributed：rank topology、collective 和进程通信
5. Batch queue ↔ EngineCore：多个 in-flight batch 的 Future 与 scheduler state 配对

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

- Executor 不负责 Transformer forward 的具体层实现
- non_block=True 只描述调用等待语义，不等于执行已经启动或完成
- max_concurrent_batches 是在途 batch 上限，不是 batch size
- Pipeline Parallel 下 batch queue/deferred_step 处理执行和采样依赖
- execute_model() 与 sample_tokens() 可能分离，不能假定一次调用直接返回最终 token
- Worker failure callback 与 shutdown 必须覆盖子进程、设备和通信资源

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

1. [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor/)
2. [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
3. [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/)
4. [`vllm/v1/outputs.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)

### 10.2 本地检索命令

1. `rg -n "class .*Executor|def execute_model|def collective_rpc|def shutdown" vllm/v1/executor`
2. `追踪 EngineCore.__init__ 中 executor_class 的注入与创建`
3. `检查 multiproc executor 的 worker spawn、rank mapping、message queue 和 result gather`
4. `沿 step_with_batch_queue() 检查 Future、队列容量和 deferred_step`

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

解释 EngineCore 如何把 SchedulerOutput 交给单进程/多进程执行后端，如何管理 Worker、Future、batch queue 与执行结果。

必须牢牢记住：

- Executor 不负责 Transformer forward 的具体层实现
- non_block=True 只描述调用等待语义，不等于执行已经启动或完成
- max_concurrent_batches 是在途 batch 上限，不是 batch size
- Pipeline Parallel 下 batch queue/deferred_step 处理执行和采样依赖

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. Executor 在整体架构中的位置
- 1.1 为什么需要 Executor 抽象？
- 1.2 Executor 的职责边界
- 2. EngineCore 如何创建 Executor
- 2.1 KV Cache 初始化为什么也经过 Executor？
- 3. Executor 的核心执行接口
- 3.1 `execute_model()` 的输入不是 token list
- 3.2 `non_block=True` 与 Future
- 4. 一次执行的端到端控制流
- 4.1 第一步：Scheduler 形成工作计划
- 4.2 第二步：EngineCore 提交执行
- 4.3 第三步：Worker 接收并执行
- 4.4 第四步：执行结果回传
- 5. 单进程与多进程 Executor
- 5.1 单进程执行模型
- 5.2 多进程执行模型
- 5.3 不要混淆 TP / PP / DP
- 6. Pipeline Parallel 与 Batch Queue
- 6.1 没有 batch queue 的直观流程
- 6.2 启用 batch queue 后
- 6.3 为什么还存在 `deferred_step`？
- 6.4 `max_concurrent_batches` 不等于 batch size
- 7. Sampling 为什么可能与 `execute_model()` 分开
- 7.1 Structured Output
- 7.2 Speculative Decoding
- 8. Worker 与 Model Runner 的边界
- 8.1 Worker 的职责
- 8.2 Model Runner 的职责
- 9. 异常处理与生命周期
- 9.1 Worker 执行失败

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `Executor.execute_model()` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/v1/executor/` |
| 2 | `Executor.sample_tokens()` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/v1/engine/core.py` |
| 3 | `Executor.collective_rpc()` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/worker/` |
| 4 | `Executor.get_kv_cache_layer_configs()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/outputs.py` |
| 5 | `Executor.determine_available_memory()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/v1/outputs.py` |
| 6 | `Executor.initialize_from_config()` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/v1/outputs.py` |
| 7 | `Executor.compile_or_warm_up_model()` | 对应主流程第 7 阶段，详见第 3/4 节 | `vllm/v1/outputs.py` |
| 8 | `Executor.shutdown()` | 对应主流程第 8 阶段，详见第 3/4 节 | `vllm/v1/outputs.py` |

## 附录 B：配套 SVG 资源

- `assets/06-executor-architecture.svg`：子系统架构边界图。
- `assets/06-executor-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
