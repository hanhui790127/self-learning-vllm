# 06｜Executor：执行编排、SchedulerOutput 消费与 Worker 调度

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **EngineCore 核心入口：** [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)  
> **Executor 包：** [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor)  
> **Worker 包：** [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)

本篇承接第 04 篇 Scheduler 的 `SchedulerOutput`，向下追踪执行计划如何从 EngineCore 交给 Executor，再被分发给一个或多个 Worker，最终进入 Model Runner。

**核心认识：Executor 不等于 Model Runner。** Executor 解决“在哪里、以什么进程 / rank 拓扑执行、如何广播调用、如何收集结果”；Worker 负责本地设备与模型执行入口；Model Runner 才负责把 SchedulerOutput 转换成模型输入并组织 forward / logits / sampling 等执行步骤。

---

## 1. Executor 在整体架构中的位置

![Executor 架构](assets/executor-architecture.svg)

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

![Executor 执行控制流](assets/executor-dispatch-flow.svg)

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

![Batch Queue 时间轴](assets/executor-batch-queue.svg)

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
| `EngineCore.__init__` | 创建 Executor、初始化 KV cache 和 Scheduler | [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| `_initialize_kv_caches` | 通过 Executor 获取设备 KV 能力并初始化 | [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| `EngineCore.step` | 单轮 schedule / execute / update 主链 | [core.py#L656](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656) |
| `EngineCore.step_with_batch_queue` | 多 batch 在途与 Future 队列 | [core.py#L712](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L712) |
| `_wait_for_output` | 等待执行 Future，期间可处理输入 | [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| `post_step` | 更新 speculative draft token 信息 | [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| `Executor.execute_model` | 执行计划 dispatch | [executor/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor) |
| `Executor.collective_rpc` | Worker 集合 RPC / 广播 | [executor/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor) |
| `Worker.execute_model` | Worker 侧执行入口 | [worker/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker) |
| `ModelRunnerOutput` | 执行结果数据结构 | [outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py) |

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
