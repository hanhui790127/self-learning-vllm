# 03｜Engine Core：引擎核心与请求生命周期管理

> **文档定位：子系统详细设计 / HLD + LLD**  
> 承接 `01｜Entrypoints` 与 `02｜Input Processing`，从已经完成输入转换的 `EngineCoreRequest` 出发，分析请求如何进入 Engine Core、被 Scheduler 接纳、参与模型执行迭代，并形成可交付给前端的 Engine Core 输出。  
> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> **核验边界：** 使用该分支 GitHub Blob 文件链接。未能可靠核对的行号不标注，避免将网页抽取位置误当成源文件行号。

---

## 1. 本篇要回答的问题

前两篇建立了请求进入 vLLM 的前端路径：

```text
HTTP Request
  -> API Router
  -> Serving Handler
  -> Renderer / Input Processor
  -> AsyncLLM
```

输入处理完成后，系统已经拥有模型可消费的请求表示，但这不意味着模型立即开始执行。在线推理 Runtime 还必须解决：

1. 请求如何从 AsyncLLM 前端交给 Engine Core？
2. Engine Core 如何把请求交给 Scheduler？
3. 为什么 Engine Core 需要持续循环，而不是每个请求单独执行一次 Forward？
4. 一次 Engine Step 内部发生什么？
5. 模型执行结果如何反馈给 Scheduler？
6. 请求完成、取消或发生错误时，状态如何推进？
7. Engine Core 与 AsyncLLM、Executor、Worker 如何分工？

本篇重点是 Engine Core 的职责边界和主循环。Scheduler 队列策略、Token Budget、Prefill/Decode 调度，以及 KV Cache Block 的具体分配机制将在后续专篇展开。

## 2. Engine Core 在整体架构中的位置

Engine Core 位于 AsyncLLM 与 Executor 之间，是控制请求执行节奏的核心组件。

![Engine Core 在 vLLM V1 中的架构位置](assets/vllm-v1-engine-core-architecture.svg)

| 层次 | 主要组件 | 核心职责 |
|---|---|---|
| API / Serving | OpenAI API、Serving Handler | 接收外部请求，处理协议和响应 |
| Frontend Runtime | AsyncLLM、InputProcessor、OutputProcessor | 输入转换、请求登记、输出分发 |
| Engine Control | EngineCore、EngineCoreProc | 接收请求、驱动迭代、管理 Engine 生命周期 |
| Scheduling | Scheduler、KV Cache Manager | 决定本轮执行哪些请求、管理缓存资源 |
| Execution | Executor、Worker、Model Runner | 执行模型计算并返回结果 |

必须区分三个概念：

- **AsyncLLM**：面向前端的异步请求接口，负责请求输入处理、输出收集和请求与结果之间的关联。
- **EngineCore**：推理 Runtime 的核心控制逻辑，组织 Scheduler 和模型执行之间的迭代。
- **Executor / Worker**：负责把 Engine Core 形成的执行任务送到实际执行设备，并运行模型。

Engine Core 决定“本轮要做什么”；底层执行组件负责“如何真正执行”。

## 3. Engine Core 的核心对象

### 3.1 `EngineCore`

源码：[`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

`EngineCore` 是引擎内部迭代逻辑的主体，源码类注释将其描述为 Engine 的 inner loop。

| 对象 | 作用 |
|---|---|
| `vllm_config` | 模型、并行、调度、缓存等配置 |
| `model_executor` | 执行模型任务的抽象接口 |
| `scheduler` | 决定本轮运行哪些请求 |
| `structured_output_manager` | 管理结构化输出相关状态 |
| `batch_queue` | 可选的批次队列，用于特定配置下的异步批次组织 |
| `step_fn` | 根据 Batch Queue 是否启用，选择实际迭代函数 |
| `aborts_queue` | 接收请求中止信息 |

初始化阶段需要准备 Executor、模型运行环境、KV Cache 配置，再构造 Scheduler，并根据配置决定是否启用批次队列。

### 3.2 `EngineCoreProc`

同一源码文件中还存在 Engine Core 的进程运行封装：

- `EngineCore`：核心调度与执行迭代逻辑。
- `EngineCoreProc`：将 Engine Core 放入后台进程运行，处理进程间输入输出、消息队列和生命周期事件。
- `DPEngineCoreProc`：面向特定 Data Parallel 场景的扩展运行形式。

在多进程运行模式下，前端并不是在同一个 Python 调用栈里直接调用 `EngineCore.step()`。请求需要经过 Engine Core Client / IPC 边界，进入后台 Engine Core 运行环境。

**不要把进程封装和引擎算法本体混为一谈。** 前者解决运行隔离、消息传递和生命周期；后者解决请求调度、模型执行和状态更新。

## 4. 从 AsyncLLM 到 Engine Core：请求交接

### 4.1 `AsyncLLM.add_request()`

源码：[`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)

`AsyncLLM.add_request()` 是前端将请求纳入异步推理 Runtime 的重要入口。输入可能是：

- 已经构造好的 `EngineCoreRequest`；
- Renderer 生成的 `EngineInput`；
- 仍需 Input Processor 处理的 Prompt；
- 流式输入场景下的 `AsyncGenerator[StreamingInput, None]`。

普通请求的逻辑可以概括为：

1. 检查 Engine 是否已经处于错误状态。
2. 判断是否为流式输入。
3. 必要时调用 Input Processor 完成转换。
4. 分配或确认内部 Request ID。
5. 首次添加请求时启动后台 Output Handler。
6. 创建该请求对应的输出收集器。
7. 调用 `_add_request()`，登记输出状态并提交 Engine Core。

### 4.2 `_add_request()`：先登记输出侧，再提交 Engine

其关键顺序是：

```python
self.output_processor.add_request(
    request, prompt, parent_req, index, queue
)
await self.engine_core.add_request_async(request)
```

这里体现了重要的并发设计：**先在前端 OutputProcessor 登记请求，再把请求提交给 Engine Core。**

Engine Core 可能很快产生输出。如果前端尚未建立 Request ID 到输出收集器之间的关联，输出到达时就可能无法正确路由。因此前端先准备接收结果的状态，再跨越 Engine Core 边界提交请求。

![AsyncLLM 到 Engine Core 的请求交接流程](assets/vllm-v1-engine-core-request-handoff.svg)

请求交接涉及两套相关但不同的状态：

| 状态归属 | 主要内容 | 管理者 |
|---|---|---|
| 前端输出状态 | Request ID、输出收集器、父子请求关系、增量输出 | OutputProcessor / RequestOutputCollector |
| Engine 执行状态 | Request 对象、调度队列、运行状态、KV Cache 资源 | EngineCore / Scheduler |

前端需要知道“输出交给谁”；Engine Core 需要知道“请求当前处于什么执行状态”。

## 5. `EngineCore.add_request()`：请求进入 Scheduler

源码：[`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

Engine Core 收到请求后，由 `EngineCore.add_request()` 将请求交给 Scheduler。该函数不是直接执行模型，而是先做必要检查，再调用：

```python
self.scheduler.add_request(request)
```

进入 Scheduler 前，Engine Core 会检查或处理请求属性，例如：

- Request ID 类型；
- Pooling 请求的任务类型是否受当前模型支持；
- 请求是否携带 KV Transfer 参数，以及是否存在对应 Connector；
- 请求是否携带 Encoder-Cache Transfer 参数，以及是否存在对应 Connector。

Connector 缺失时，相关 Transfer 能力可能被禁用并记录警告；这不等同于整个请求必然失败。

如果请求带有 `abort_immediately` 标记，Engine Core 在加入 Scheduler 后还会触发中止处理，以执行必要的请求清理逻辑。

**关键结论：`EngineCore.add_request()` 的职责是接纳和登记请求，不负责执行模型 Forward。**

## 6. Engine Core 为什么需要主循环

在线推理系统通常同时存在大量请求：

- 有些请求正在进行 Prefill；
- 有些请求已经进入 Decode；
- 有些请求等待 KV Cache 资源；
- 有些请求等待远端 KV 数据；
- 有些请求已经完成模型计算，但仍需状态更新和输出处理；
- 有些请求可能在执行期间被取消。

因此，Engine Core 不能简单地为每个请求单独启动一次完整模型执行。它需要持续驱动 Scheduler，根据当前请求集合和资源状态决定每轮工作。

> **Engine Core 以迭代为单位推进整个请求集合，而不是以单个 HTTP 请求为单位独占一次模型执行。**

一次迭代可以服务一个或多个请求；一个请求也可能跨越多个迭代。

## 7. `EngineCore.step()`：一次 Engine 迭代的核心

### 7.1 函数职责

源码：[`EngineCore.step()`（core.py）](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

源码 Docstring 明确说明，`step()` 负责 Schedule、Execute、Make output。它返回：

```python
tuple[dict[int, EngineCoreOutputs], bool]
```

- `outputs`：本轮形成的 Engine Core 输出，按 Client Index 等信息组织。
- `model_executed`：本轮是否真正执行了模型。

### 7.2 一次 Step 的主要阶段

![EngineCore.step 一次迭代的执行流程](assets/vllm-v1-engine-core-step.svg)

**阶段一：检查 Scheduler 是否还有请求**

```python
if not self.scheduler.has_requests():
    return {}, False
```

如果 Scheduler 当前没有需要继续处理的请求，直接返回空输出，并说明本轮没有执行模型。这里检查的是 Scheduler 管理的请求集合，而不是 API Server 是否还有 HTTP 连接。

**阶段二：调用 Scheduler 生成调度结果**

```python
scheduler_output = self.scheduler.schedule(
    self._should_throttle_prefills()
)
```

Scheduler 根据当前请求状态、资源可用情况和调度策略，生成本轮 `SchedulerOutput`。它描述本轮要执行的工作，而不是模型最终生成的 Token。

调度结果可能包含本轮被选中的请求、每个请求本轮需要处理的 Token 数、KV Cache Block 分配和映射信息，以及模型执行所需的其他元数据。具体字段和构造过程属于 Scheduler 专题。

**阶段三：判断本轮是否有实际模型工作**

```python
if scheduler_output.total_num_scheduled_tokens > 0:
    self.num_executed_steps += 1
```

`total_num_scheduled_tokens` 是判断本轮是否有 Token 计算任务的重要依据。Scheduler 可能因为等待远端 KV、资源释放延迟或其他原因而没有安排 Token 执行。此时 Engine Step 仍可能承担推进状态或等待条件变化的作用，但不应把它描述成一次 GPU Forward。

**阶段四：调用 Model Executor**

```python
future = self.model_executor.execute_model(
    scheduler_output, non_block=True
)
```

Engine Core 将 `SchedulerOutput` 交给 Model Executor，并以非阻塞方式发起执行。`non_block=True` 说明 Engine Core 与模型执行结果之间存在 Future 异步边界；调用 `execute_model()` 不意味着模型执行已经同步完成。

**阶段五：准备结构化输出约束并等待执行结果**

```python
grammar_output = self.scheduler.get_grammar_bitmask(
    scheduler_output
)
model_output = self._wait_for_output(future)
```

Engine Core 获取本轮 Grammar Bitmask，并通过 `_wait_for_output()` 等待模型执行结果。该等待路径还可能处理允许在等待期间处理的新输入，例如新增请求或中止请求；具体行为受执行模式和输入类型约束。

如果执行结果没有包含最终采样结果，Engine Core 还可能调用：

```python
model_output = self.model_executor.sample_tokens(
    grammar_output
)
```

因此必须区分模型执行、Token Sampling 和 Scheduler 状态更新。它们逻辑上连续，但不是同一个动作。

**阶段六：处理执行期间到达的 Abort**

```python
self._process_aborts_queue()
```

模型执行期间可能有请求被取消。Engine Core 在处理模型输出之前，会处理 Abort Queue 中的中止信息，以免忽略执行期间发生的请求生命周期变化。

**阶段七：将模型输出反馈给 Scheduler**

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

这是一次 Engine Step 中关键的状态反馈点。Scheduler 根据本轮调度结果和模型输出推进内部请求状态，并生成 Engine Core 输出。

模型执行结果不是直接返回 HTTP 客户端，而是先反馈给 Scheduler，由 Scheduler 更新请求生命周期和调度状态。

**阶段八：附加迭代信息并返回**

Engine Core 可能在输出中附加迭代统计信息、权重版本等元数据，最后返回：

```python
return (
    engine_core_outputs,
    scheduler_output.total_num_scheduled_tokens > 0,
)
```

调用者据此知道本轮有哪些输出，以及本轮是否实际执行了模型。

## 8. 一次 Step 与一个请求的关系

一个 Prompt 可能包含很多 Token，生成阶段还需要连续产生多个 Token。请求不会独占一个从头到尾的同步调用。

```text
Request A 进入 Scheduler
       |
       v
Engine Step 1：可能处理 Prompt 的一部分
       |
       v
Engine Step 2：继续 Prefill，或与其他请求组成 Batch
       |
       v
Engine Step 3：进入 Decode
       |
       v
Engine Step 4：生成后续 Token
       |
       v
       ...
       |
       v
满足停止条件，Scheduler 标记完成
       |
       v
Engine Core 输出完成信息
```

实际调度可能采用 Chunked Prefill、Continuous Batching、Prefix Cache、异步调度等策略。上图只表达“一个请求跨越多个 Engine Step”的生命周期概念，不代表固定执行次数或固定调度序列。

| 概念 | 含义 |
|---|---|
| HTTP Request | 客户端发起的一次 API 请求 |
| Engine Request | Engine Runtime 管理的请求对象 |
| Scheduler Iteration | Scheduler 生成一次调度结果 |
| Engine Step | 完成一次调度、执行和状态反馈 |
| Model Forward | Worker / Model Runner 实际执行模型计算 |
| Output Event | 前端收到并处理的一次输出更新 |

一个 HTTP 请求可能映射为一个或多个 Engine Request；一个 Engine Request 通常跨越多个 Engine Step；一个 Engine Step 又可能同时服务多个请求。

## 9. 输出如何离开 Engine Core

Engine Core 产生的 `EngineCoreOutputs` 不是最终 OpenAI API 响应。AsyncLLM 前端存在独立的 Output Handler 任务，它持续接收 Engine Core 输出，再交给 OutputProcessor 处理，并分发给对应请求的输出收集器。

```text
EngineCore.step()
      |
      v
Scheduler.update_from_output()
      |
      v
EngineCoreOutputs
      |
      v
Engine Core 输出通道 / IPC
      |
      v
AsyncLLM Output Handler
      |
      v
OutputProcessor
      |
      v
RequestOutputCollector
      |
      v
Serving Handler
      |
      v
HTTP JSON / SSE
```

请求提交和输出回传是方向相反、职责不同的两条通道。它们通过 Request ID 等标识关联，但不是同一条同步函数调用链。

源码入口：

- [`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

## 10. 请求取消与异常边界

### 10.1 请求取消

取消请求不是简单地关闭 HTTP 连接即可。前端到 Engine Core 的取消需要影响两侧状态：

1. OutputProcessor 清理或标记对应请求的输出状态；
2. AsyncLLM 将中止请求提交给 Engine Core；
3. Engine Core / Scheduler 将对应请求标记为中止；
4. 执行期间到达的 Abort 在合适的迭代边界处理；
5. 与请求关联的资源按各模块生命周期规则释放。

AsyncLLM 的 `abort()` 会先处理 OutputProcessor 中的请求状态，再调用 Engine Core Client 的异步中止接口。Engine Core 中则有面向 Scheduler 的 `abort_requests()` 路径。

源码入口：[`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) · [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

### 10.2 执行异常

`log_error_detail()` 是围绕模型执行过程的异常辅助上下文。当执行路径抛出普通 Exception 时，它会尝试 dump 当前配置、调度输出和 Scheduler 统计信息，再重新抛出异常。

这说明异常处理不仅关注“捕获异常”，还需要尽可能保留当时的调度现场，帮助定位模型执行失败原因。

### 10.3 Engine 进程生命周期

进程封装模式还需要考虑 Engine Core 启动和初始化失败、前端与 Engine Core 之间的消息通道、异常退出、SIGTERM / SIGINT、正常关闭时的请求排空或中止，以及 Executor、Worker、分布式通信资源清理。

这些属于 EngineCoreProc 的运行管理职责，不应全部归到 `EngineCore.step()` 中。

## 11. 并发与执行边界

| 边界 | 机制 / 对象 | 需要理解的问题 |
|---|---|---|
| API 协程 | asyncio Task | 请求提交和输出等待如何并发 |
| 前端输出处理 | Output Handler | 如何持续接收和分发结果 |
| Engine Core 进程 | Process / IPC | 前端请求如何跨进程进入 Engine |
| 模型执行 | Future | Engine 如何非阻塞发起执行并等待结果 |
| Worker 执行 | Executor / Worker | 执行任务如何派发到设备 |
| GPU 执行 | CUDA Stream / Kernel | CPU 侧调用与 GPU 侧执行的区别 |
| 分布式执行 | Collective / IPC / Network | 多卡、多进程、多节点如何协同 |

**不要把 Future 等同于线程。** Future 是对异步计算结果的表示；其背后的执行方式可能是线程池、进程、设备异步执行或其他机制，必须沿 Executor / Worker 的具体实现继续核验。

CUDA Stream 也不是 CPU 线程，它表示 GPU 侧工作提交与执行的有序队列。

## 12. Engine Core 的性能观察点

1. **请求进入 Engine 的等待时间**：请求是否在前端排队，是否受输入处理影响。
2. **Scheduler 调度耗时**：每轮构造调度结果需要多少 CPU 时间。
3. **本轮实际调度 Token 数**：是否存在大量空调度或过小 Batch。
4. **Executor 提交与 Future 等待时间**：区分任务派发开销和模型执行耗时。
5. **模型执行期间的新请求处理能力**：等待输出时能否及时接纳请求或处理 Abort。
6. **输出回传延迟**：模型结果产生后，是否被 IPC、Output Handler 或 Detokenization 阻塞。
7. **Batch Queue / Pipeline Parallel**：吞吐提升是否伴随更高排队延迟或更多在途状态。

从 Linux 系统软件工程视角，可以把它类比为一个用户态 Runtime：请求接收和分发类似入口队列；Scheduler 类似多任务调度决策；Engine Step 类似一次运行周期；Executor 类似下游执行后端；Future 和 IPC 构成异步完成通知路径；Output Handler 类似完成事件回收与分发。

这只是系统结构类比。Scheduler 不是 Linux CFS，KV Cache 也不是 CPU 页缓存，不能把算法和语义直接等同。

## 13. 建议的源码阅读顺序

| 顺序 | 文件 / 入口 | 阅读目标 |
|---|---|---|
| 1 | `async_llm.py`：`AsyncLLM.add_request()` | 理解前端如何登记请求 |
| 2 | `async_llm.py`：`AsyncLLM._add_request()` | 理解 OutputProcessor 与 Engine Core 的提交顺序 |
| 3 | `core.py`：`EngineCore.__init__()` | 理解 Executor、KV Cache、Scheduler 初始化 |
| 4 | `core.py`：`EngineCore.add_request()` | 理解请求如何进入 Scheduler |
| 5 | `core.py`：`EngineCore.step()` | 理解一次调度、执行和状态反馈 |
| 6 | `core.py`：`EngineCore._wait_for_output()` | 理解 Future 等待与等待期间输入处理 |
| 7 | `async_llm.py`：Output Handler 相关逻辑 | 理解 Engine 输出如何回到请求级输出流 |
| 8 | `async_llm.py`：`AsyncLLM.abort()` | 理解取消如何影响前端和 Engine |
| 9 | `core.py`：`EngineCore.abort_requests()` | 理解 Scheduler 侧中止入口 |

本地检索命令：

```bash
git branch --show-current
git rev-parse HEAD
find vllm/v1/engine -maxdepth 2 -type f | sort
rg -n "class EngineCore|def add_request|def step\\(|def abort_requests" vllm/v1/engine
rg -n "async def add_request|async def generate|def _add_request|output_handler|async def abort" \
  vllm/v1/engine/async_llm.py
```

## 14. 核心函数索引

| 函数 / 方法 | 所属文件 | 职责 |
|---|---|---|
| `AsyncLLM.add_request()` | `async_llm.py` | 接收前端请求，完成必要输入处理并组织登记 |
| `AsyncLLM._add_request()` | `async_llm.py` | 先登记 OutputProcessor，再提交 Engine Core |
| `AsyncLLM.generate()` | `async_llm.py` | API Server 使用的生成主入口之一 |
| `EngineCore.__init__()` | `core.py` | 初始化 Executor、KV Cache、Scheduler 等 |
| `EngineCore.add_request()` | `core.py` | 检查并接纳请求，调用 Scheduler 添加请求 |
| `EngineCore.abort_requests()` | `core.py` | 将请求中止状态传递给 Scheduler |
| `EngineCore.step()` | `core.py` | 完成一次调度、模型执行、输出反馈迭代 |
| `EngineCore._wait_for_output()` | `core.py` | 等待执行 Future，并处理允许的输入 |
| `EngineCore.log_error_detail()` | `core.py` | 模型执行异常时记录调度上下文 |
| `AsyncLLM.abort()` | `async_llm.py` | 协调前端输出状态和 Engine Core 中止 |

本表是本篇学习入口索引，不是全部内部调用关系清单。尤其应继续跟进 Engine Core Client、进程通信和 Executor 的具体实现。

## 15. 本篇总结

```text
AsyncLLM 接收请求
    |
    v
OutputProcessor 登记请求
    |
    v
Engine Core Client 提交请求
    |
    v
EngineCore.add_request()
    |
    v
Scheduler.add_request()
    |
    v
EngineCore.step() 循环
    |
    +--> Scheduler.schedule()
    |
    +--> ModelExecutor.execute_model()
    |
    +--> Future / Model Output
    |
    +--> Scheduler.update_from_output()
    |
    v
EngineCoreOutputs
    |
    v
AsyncLLM Output Handler
    |
    v
OutputProcessor / RequestOutputCollector
```

需要记住五个结论：

1. **Engine Core 是 Runtime 控制核心，不是 API Server，也不是 GPU Worker。**
2. **请求进入 Scheduler，不代表请求立即执行模型。**
3. **Engine Step 是迭代单位，一个请求通常跨越多个 Step。**
4. **每轮执行结果必须反馈给 Scheduler，才能推进请求状态。**
5. **输出回传是独立的异步路径，不能把 Engine Core 输出直接等同于 HTTP 响应。**

下一篇：**04｜Scheduler：请求调度、Token Budget 与 Continuous Batching**。
