# 03｜Engine Core：详细设计（LLD）与源码走读融合版

> **文档类型：** LLD + Code Walkthrough 融合文档  
> **专题：** 03｜Engine Core  
> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study)，固定分支 `v0.35.0-study`  
> **融合原则：** 原 LLD 与原代码走读两份文档的正文全部保留；在正文之前增加统一的设计—实现映射、执行路径解释和源码证据索引。原文全文收录于文末附录，便于逐段核对，不以摘要替代原文。

## 0. 如何阅读这份融合文档

这份文档不是把 LLD 和代码走读简单合并成两个互不相关的部分。阅读主线采用“设计问题 → 代码实现 → 运行时证据 → 状态/数据结果”的顺序：

- **LLD 视角回答：** Engine Core 为什么存在、模块边界如何划分、对象由谁拥有、输入输出合同是什么、有哪些并发/异常/资源约束。
- **源码走读视角回答：** 这些设计在固定分支中由哪些类和函数实现、执行顺序是什么、对象如何转换、哪些操作是直接调用、哪些是队列/IPC/Future 的异步交接。
- **融合视角回答：** 设计中的每个责任如何落到真实执行路径；代码中的每个关键步骤又对应哪项设计约束。

推荐先读本篇第 1 部分的融合主线，再按需查阅文末两份原文。原文附录保留全部章节、表格、代码块和既有说明；本篇新增的融合分析不覆盖或删改原文。

### 0.1 固定源码基准与行号校正

所有新增加的行号链接均指向 `v0.35.0-study` 分支。原始 LLD / Code Walkthrough 附录为内容保留区，其中未重新核验的旧行号仅作历史线索，不作为本版源码定位依据；应以本节核验表和正文源码链接为准。此前 LLD 中遗留的 `core.py:L3113`、`core.py:L3364` 等行号与当前固定分支文件不一致，不能继续作为定位依据。融合正文统一采用当前核验位置：

| 符号 | 当前核验位置 | 说明 |
|---|---|---|
| `EngineCore` / `__init__()` | [`core.py#L128-L180`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L130) | 类与初始化入口、Executor/KV Cache 初始化起点 |
| Scheduler 初始化 | [`core.py#L181-L265`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L181) | Scheduler、batch queue、step function 选择 |
| `_initialize_kv_caches()` | [`core.py#L277`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L277) | KV Cache 初始化入口；内部细节属于 KV Cache 专题 |
| `EngineCore.add_request()` | [`core.py#L520`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520) | Engine 侧接纳请求 |
| `EngineCore.abort_requests()` | [`core.py#L561`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L561) | Engine 侧 abort 入口 |
| `EngineCore.step()` | [`core.py#L656`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656) | 普通 step 主体 |
| `_wait_for_output()` | [`core.py#L693`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L693) | Future/执行结果等待 |
| `step_with_batch_queue()` | [`core.py#L712`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L712) | batch queue 执行路径 |
| `EngineCore.shutdown()` | [`core.py#L841`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L841) | EngineCore 资源关闭 |
| `preprocess_add_request()` | [`core.py#L1189`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1189) | 输入请求预处理 |
| `EngineCoreProc` / `__init__()` | [`core.py#L1264`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1264) | 进程运行封装 |
| `run_busy_loop()` | [`core.py#L1708`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708) | Engine 主循环 |
| `_process_input_queue()` | [`core.py#L1731`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731) | 输入队列处理 |
| `_process_engine_step()` | [`core.py#L1769`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769) | 主循环与 EngineCore.step 的连接 |
| `_handle_client_request()` | [`core.py#L1871`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1871) | 客户端消息分发 |
| `AsyncLLM.add_request()` | [`async_llm.py#L396`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396) | 前端请求入口 |
| `AsyncLLM._add_request()` | [`async_llm.py#L553`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553) | 请求登记与 Engine 提交路径 |
| `AsyncLLM.generate()` | [`async_llm.py#L702`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702) | 请求输出消费 |
| `_run_output_handler()` | [`async_llm.py#L820`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820) | 后台输出处理 |
| `AsyncLLM.abort()` | [`async_llm.py#L909`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L909) | 前端取消入口 |
| `AsyncMPClient` | [`core_client.py#L1097`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1097) | 异步多进程客户端 |
| `add_request_async()` / `abort_requests_async()` | [`core_client.py#L1271-L1275`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1271) | ADD/ABORT 异步提交接口 |

> **重要：** 上表只确认函数/类定义入口，不代表每一条跨模块箭头都是同步直接调用。队列、ZMQ、Future、后台 task 和执行器派发必须按各自机制理解。

### 0.2 两份原文的内容保留范围

| 原文 | 保留方式 | 在融合文档中的作用 |
|---|---|---|
| `03-vllm-engine-core-lld.md` | 文末附录 A 全文收录 | 设计目标、模块边界、对象合同、状态/并发、异常与性能、内核视角、设计取舍 |
| `03-engine-core-code-walkthrough.md` | 文末附录 B 全文收录 | 初始化、请求转换、输入队列、busy loop、step、Future、batch queue、输出、abort、异常、shutdown 的函数级执行路径 |
| 本文新增融合部分 | 正文第 1 部分 | 把设计章节与实际代码执行路径逐项对应，解释两份文档之间的连接关系 |

---

## 1. LLD 与源码走读的统一主线

### 1.1 Engine Core 的设计定位：控制面，而不是单请求 Forward

**LLD 设计结论：** Engine Core 位于前端请求管理与后端模型执行之间，持续推进当前活跃请求集合；它负责协调调度、执行提交、结果等待、请求状态更新和输出形成，而不是为每个 HTTP 请求单独执行一次模型 Forward。

**源码落点：** `EngineCore` 实现执行迭代算法；`EngineCoreProc` 在多进程模式下为其提供输入输出通道、队列、I/O 线程和 busy loop。两者不能合并成一个“Engine 主类”概念。

**设计—实现映射：**

| LLD 设计职责 | 实际实现对象 | 代码走读位置 | 边界说明 |
|---|---|---|---|
| 执行迭代与请求状态协调 | `EngineCore` | 走读 §1、§2、§7 | 管理 Scheduler/Executor 协作，执行一次或多次 step |
| 多进程运行容器 | `EngineCoreProc` | 走读 §5、§6、§12 | 输入输出队列、I/O 线程、busy loop、shutdown |
| 前端请求协程和输出处理 | `AsyncLLM` | 走读 §9、§10 | 不负责 Scheduler 的核心调度算法 |
| 前端与 Engine 的消息代理 | `AsyncMPClient` | 走读 §9、§10 | 负责消息交接，不等同于 EngineCore 本体 |
| 调度计划与请求状态 | `Scheduler` | 走读 §7 | 本篇追踪接口和反馈点，不展开调度算法 |
| 模型执行 | `Executor` / Worker | 走读 §7 | EngineCore 提交执行并消费结果，不实现具体 GPU kernel |

### 1.2 初始化：为什么 EngineCore 同时创建 Executor、Scheduler 并选择 step 路径

**LLD 设计问题：** EngineCore 初始化时需要建立哪些长期存在的对象？它如何知道后端执行能力、KV Cache 状态、调度器和执行模式？

**源码走读路径：** [`EngineCore.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L130) → Executor 构造与 KV Cache 初始化 → Scheduler 初始化 → batch queue/step function 选择；KV Cache 初始化入口见 [`_initialize_kv_caches()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L277)。

这里需要把“初始化先后顺序”与“模块职责”对应起来：

1. Executor 提供执行能力，是 EngineCore 后续提交模型工作的后端接口。
2. KV Cache 初始化建立模型执行所依赖的缓存资源环境；具体 block 分配策略不属于本篇。
3. Scheduler 在资源/执行环境准备后承担请求状态与本轮执行计划管理。
4. EngineCore 根据配置选择普通 step 或 batch queue 相关执行路径；因此不能把 `step()` 解释成所有运行模式唯一的实现。

**LLD 对应：** 原 LLD §1 子系统边界、§2 核心对象与数据合同、§6 资源生命周期。  
**源码走读对应：** 原代码走读 §2、§8。

### 1.3 请求进入：从前端登记到 Scheduler 内部 Request

**LLD 设计问题：** 输入请求跨越 AsyncLLM、Client、EngineCoreProc、EngineCore、Scheduler 时，谁拥有哪一份对象？何时从传输对象变成运行时状态？

**统一执行路径：**

```text
AsyncLLM.add_request()
  -> AsyncLLM._add_request()
      -> EngineCoreClient / AsyncMPClient
          -> ADD message (ZMQ)
              -> EngineCoreProc input I/O
                  -> preprocess_add_request()
                      -> input_queue
                          -> run_busy_loop()
                              -> _process_input_queue()
                                  -> _handle_client_request(ADD)
                                      -> EngineCore.add_request()
                                          -> Scheduler.add_request()
```

**关键设计解释：**

- `EngineCoreRequest` 是跨前后端边界传递的请求表示；Scheduler 管理的 `Request` 是 Engine 内部运行时状态。两者不能当作同一对象。
- `_add_request()` 先建立前端输出关联，再提交请求，避免 Engine 输出过快时前端还没有对应的 collector/processor 状态。
- 多进程路径中，I/O 线程负责接收/解码/预处理消息；Engine 主循环负责把请求正式交给 EngineCore/Scheduler。消息到达不等于 Scheduler 已经接纳。
- `EngineCore.add_request()` 是接纳动作，不等于开始执行模型。

**源码证据：** [`AsyncLLM.add_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396)、[`AsyncLLM._add_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553)、[`EngineCoreProc.process_input_sockets()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2074)、[`preprocess_add_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1189)、[`EngineCore.add_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520)。

**LLD 对应：** 原 LLD §1.2、§2、§3、§4.1–§4.2。  
**源码走读对应：** 原代码走读 §3–§5。

### 1.4 主循环：EngineCoreProc 如何把输入处理和执行迭代组织起来

**LLD 设计问题：** 为什么 Engine Core 需要常驻循环？输入队列和 Engine Step 为什么不是同一件事？

**源码执行关系：**

```text
run_busy_loop()
  ├─ has_work()
  ├─ _process_input_queue()
  │    └─ _handle_client_request()
  └─ _process_engine_step()
       └─ EngineCore.step() / step_with_batch_queue()
```

`run_busy_loop()` 是进程控制循环；`_process_input_queue()` 消费已经进入进程的控制消息；`_process_engine_step()` 决定何时推进 Engine 算法。这个拆分让请求接入、取消、故障通知和模型执行迭代可以在一个长期运行的 Engine 进程中协作。

**并发边界：** 不要把 I/O 线程收到消息等同于 Engine 主线程已经处理；也不要把主循环调用 `step()` 等同于模型执行已经完成。后者还包含 Executor 提交、Future 完成和 Scheduler 状态回写。

**源码证据：** [`run_busy_loop()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708)、[`_process_input_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731)、[`_process_engine_step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769)、[`_handle_client_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1871)。

**LLD 对应：** 原 LLD §3、§4、§5.2、§6.2。  
**源码走读对应：** 原代码走读 §5–§6。

### 1.5 一次 Engine Step：设计闭环如何映射到具体函数顺序

**LLD 设计问题：** EngineCore 怎样把 Scheduler 计划转化为一次执行，并将执行结果反馈回请求状态？

**普通 step 的主线：**

```text
EngineCore.step()
  -> 检查 Scheduler 是否有请求
  -> Scheduler.schedule()
  -> 判断本轮是否有 scheduled work
  -> Executor.execute_model(non_block=True)
  -> 等待/取得 Future 结果（必要时处理采样路径）
  -> 处理 abort 队列
  -> Scheduler.update_from_output()
  -> 形成 EngineCoreOutputs 与 step 统计
```

**设计—实现映射：**

| 设计阶段 | 代码动作 | 设计含义 | 不能误解为 |
|---|---|---|---|
| 选择本轮工作 | `Scheduler.schedule()` | 产生本轮调度计划 | 执行模型计算 |
| 提交执行 | `Executor.execute_model(non_block=True)` | 把工作交给执行后端，允许提交与完成分离 | GPU kernel 已经完成 |
| 等待结果 | `_wait_for_output()` / Future | 获取执行侧完成结果 | Future 就是 CUDA Event |
| 处理取消 | `_process_aborts_queue()` | 在合适的状态边界处理请求取消 | 一定同步打断已提交 kernel |
| 回写状态 | `Scheduler.update_from_output()` | 根据模型输出推进请求状态 | 只把 Tensor 返回给调用者 |
| 形成 Engine 输出 | `EngineCoreOutputs` | 供后续输出通道消费 | OpenAI HTTP/SSE 响应 |

**源码证据：** [`EngineCore.step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656)、[`_wait_for_output()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L693)、[`step_with_batch_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L712)。

**LLD 对应：** 原 LLD §3.2、§4.3–§4.7、§5.2、§6。  
**源码走读对应：** 原代码走读 §7–§8。

### 1.6 普通 step 与 batch queue：同一设计目标下的不同执行组织

LLD 中“EngineCore 推进一次迭代”的抽象仍然成立，但具体运行时可能选择不同的 step 组织方式。普通 `step()` 直接体现一次调度—执行—回写闭环；`step_with_batch_queue()` 则引入在途 batch、Future 和 deferred step 的组织逻辑。

因此，文档中描述执行流程时必须标明运行路径，不能把 batch queue 的异步重叠机制写成普通 step 的必经步骤，也不能只看普通 `step()` 就断言所有配置都如此运行。

**源码证据：** [`step_with_batch_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L712)，其选择条件和 `step_fn` 配置见 [`EngineCore.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L215)。  
**LLD 对应：** 原 LLD §4、§6.2、§11。  
**源码走读对应：** 原代码走读 §8。

### 1.7 输出回传：Engine 输出与用户可见响应之间还有异步处理层

**LLD 设计问题：** EngineCore 输出由谁消费？如何关联到最初的请求？为什么 `step()` 返回不代表 API 调用方已经收到 token？

**输出路径：**

```text
EngineCoreOutputs
  -> EngineCoreProc output_queue
  -> output I/O thread / ZMQ
  -> AsyncMPClient output queue task
  -> AsyncLLM._run_output_handler()
  -> OutputProcessor / RequestOutputCollector
  -> AsyncLLM.generate() yield
  -> Serving / API response encoding
```

这是数据/消息交接与异步消费链，不应简化成 `EngineCore.step()` 直接调用 `generate()`。EngineCore 负责形成引擎输出；前端负责将其按 request/client 关联，转成请求级输出。

**源码证据：** [`AsyncMPClient`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1097)、[`AsyncLLM._run_output_handler()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820)、[`AsyncLLM.generate()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702)。  
**LLD 对应：** 原 LLD §1.2、§3、§4.5、§5。  
**源码走读对应：** 原代码走读 §9。

### 1.8 Abort：请求取消是状态管理和消息交接，不等于设备级强制中断

**取消路径：**

```text
AsyncLLM.abort()
  -> AsyncMPClient.abort_requests_async()
  -> ABORT message / input path
  -> EngineCoreProc queue handling
  -> EngineCore abort processing
  -> Scheduler/request state update
```

这里必须区分三件事：前端停止等待/消费、Engine 收到取消消息、执行后端已提交的工作真正完成。取消请求可以改变调度状态并阻止后续执行，但不能据此推断已提交的 GPU kernel 会被同步撤销。

**源码证据：** [`AsyncLLM.abort()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L909)、[`EngineCore.abort_requests()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L561)、[`_process_aborts_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L833)。  
**LLD 对应：** 原 LLD §6、§7。  
**源码走读对应：** 原代码走读 §10。

### 1.9 异常与 shutdown：故障路径也属于模块设计

LLD 中的异常处理、资源回收和 teardown 不能只作为附属说明。EngineCore 的运行生命周期包括初始化失败、执行器故障回调、请求预处理失败、step 执行异常、abort 和 shutdown。它们的差异在于异常发生阶段、状态 owner、是否已经提交执行以及是否需要 drain in-flight work。

**源码证据：** [`log_error_detail()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L568)、[`EngineCore.shutdown()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L841)、[`EngineCoreProc._handle_shutdown()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1792)。  
**LLD 对应：** 原 LLD §6、§7、§10。  
**源码走读对应：** 原代码走读 §11–§12。

### 1.11 ADD 消息的线程边界：预处理发生在 EngineCoreProc 的 I/O 线程

需要把“请求解码”“请求预处理”和“Scheduler 接纳”分成三个时点。`EngineCoreProc.process_input_sockets()` 在输入 socket 线程中接收并解码消息；当消息类型为 ADD 时，它先调用 `preprocess_add_request()`，随后把 `(request_type, request)` 放入 `input_queue`。主 busy loop 再从队列取出消息，经 `_handle_client_request()` 调用 `EngineCore.add_request()`，最终才进入 `Scheduler.add_request()`。

这解释了源码注释中为什么允许请求初始化与 Model forward 并行：多模态缓存特征替换、watermark 参数处理、frontend block hash 计算、`Request.from_engine_core_request()` 和 structured-output grammar 初始化位于预处理阶段；而调度器队列归属仍由 EngineCore 主循环维护。不能将 I/O 线程的预处理描述成 Scheduler 已经接纳请求。

| 阶段 | 函数 | 输入 / 输出 | 线程或执行上下文 | 状态影响 |
|---|---|---|---|---|
| 消息解码 | `process_input_sockets()` | ZMQ frames → `EngineCoreRequest` | EngineCoreProc input I/O thread | 尚未进入 Scheduler |
| 预处理 | `preprocess_add_request()` | `EngineCoreRequest` → `(Request, request_wave)` | input I/O thread | 构造内部 Request；可能初始化 grammar |
| 入队 | `input_queue.put_nowait()` | `(ADD, Request)` | input I/O thread | 形成跨线程交接 |
| 控制分发 | `_process_input_queue()` / `_handle_client_request()` | queue item → EngineCore handler | busy loop | 将 ADD 路由到 EngineCore |
| Scheduler 接纳 | `EngineCore.add_request()` | `Request` → Scheduler | busy loop | Scheduler 开始拥有运行时请求状态 |

**逐段源码：** [`process_input_sockets()` 的 ADD 解码、预处理与入队](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2126-L2172)；[`preprocess_add_request()` 的 Request 构造](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1189-L1230)；[`_handle_client_request()` 的 ADD 分发](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1870-L1902)；[`EngineCore.add_request()` 与 Scheduler 接纳](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520-L560)。

![EngineCoreProc 的输入预处理、busy loop 与输出回传边界](assets/03-04-enginecore-io-and-step-audited.svg)

### 1.12 EngineCoreOutputs 的形成与回传不是同一函数调用

`EngineCore.step()` 返回的是按 client index 分组的 `EngineCoreOutputs` 字典；`_process_engine_step()` 遍历该字典，将每个 `(client_index, outputs)` 放入 `output_queue`，并执行 post-step hook。EngineCoreProc 的独立 `process_output_sockets()` 线程随后从 `output_queue` 取出对象，编码并通过对应的 ZMQ PUSH socket 发送。前端 `AsyncMPClient` 的 output task 接收 frames、解码后放入 asyncio outputs queue；`AsyncLLM._run_output_handler()` 再调用 `OutputProcessor` 并把请求级结果写入 collector。

因此，EngineCore 的 step 完成、EngineCoreProc 的消息发送、AsyncMPClient 的消息接收、AsyncLLM 的输出处理和 `generate()` 的 yield 是多个可重叠的阶段。任何将它们画成单一同步调用栈的图都不准确。

**逐段源码：** [`_process_engine_step()` 的 EngineCoreOutputs 入队](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769-L1786)；[`process_output_sockets()` 的序列化与 ZMQ 发送](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2173-L2233)；[`AsyncMPClient` 的 socket 接收和 outputs queue](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1137-L1217)；[`AsyncLLM._run_output_handler()` 的 OutputProcessor 处理](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820-L907)。

### 1.10 整个模块的统一理解模型

将两份文档合并后，Engine Core 的完整理解模型可以归纳为四条相互关联但不能混为一谈的线：

1. **控制流：** busy loop → 输入分发 → Engine step → shutdown/异常分支。
2. **数据流：** EngineCoreRequest → Request → SchedulerOutput → ModelRunnerOutput → EngineCoreOutputs。
3. **执行流：** Scheduler 形成计划 → Executor 提交 → Worker/ModelRunner 执行 → Future/结果完成。
4. **生命周期流：** 请求接纳 → running/迭代推进 → finished/abort/error → 输出交付与资源回收。

四条线的交汇点是 EngineCore，但其执行上下文和状态 owner 并不相同。理解 Engine Core 的关键不是记住一条长调用链，而是能指出每个对象在哪个边界创建、由谁维护、通过什么机制交接、在哪个时点完成。

---

## 2. 统一设计—实现索引

| 设计主题 | LLD 原文位置 | 代码走读原文位置 | 核心源码 |
|---|---|---|---|
| 模块边界与角色 | §1 | §1 | `core.py`、`async_llm.py`、`core_client.py` |
| 初始化与资源建立 | §1、§2、§6 | §2 | `core.py` `__init__()` / `_initialize_kv_caches()` |
| 请求对象与数据合同 | §1.2、§2 | §3 | `preprocess_add_request()`、`add_request()` |
| 前端请求登记 | §3、§4 | §3–§4 | `AsyncLLM.add_request()` / `_add_request()` |
| Engine 进程主循环 | §4、§5、§6 | §5–§6 | `run_busy_loop()` / `_process_input_queue()` |
| 单次 Engine Step | §3、§4、§5 | §7 | `EngineCore.step()` |
| batch queue | §4、§6 | §8 | `step_with_batch_queue()` |
| 输出回传 | §1.2、§3、§5 | §9 | `AsyncMPClient`、Output Handler、`generate()` |
| Abort | §6、§7 | §10 | `abort()`、`abort_requests()`、`_process_aborts_queue()` |
| 异常处理 | §7 | §11 | `log_error_detail()`、failure callback |
| Shutdown | §6、§7、§10 | §12 | `_handle_shutdown()`、`shutdown()` |
| 性能与验证 | §8、§10、§11 | §13–§14 | 运行时指标、测试与日志 |

---

## 3. 阅读完成标准

读完融合文档后，应该能够不依赖流程图复述以下内容：

- `EngineCore` 与 `EngineCoreProc` 的职责差异；
- `EngineCoreRequest` 转换成 Scheduler 内部 `Request` 的位置与原因；
- 前端登记输出状态与 Engine 提交请求的先后关系；
- I/O 线程、Engine 主循环、Executor/Worker 之间的并发边界；
- 一次 `step()` 的 schedule、execute、wait、abort、update 顺序；
- 普通 step 与 batch queue 路径的差别；
- EngineCoreOutputs 如何通过异步消息通道回到请求调用方；
- abort、执行异常和 shutdown 的不同语义；
- 哪些关系是直接调用，哪些是数据传递、消息传递或异步完成依赖。

如果只能说出“EngineCore 调用 Scheduler，再调用 Executor”，但说不清楚对象如何跨边界、Future 代表什么、输出如何回到前端，那么还没有真正掌握这个模块。

---

## 附录 A：原始 LLD 文档（全文保留）

以下内容为原 `03-vllm-engine-core-lld.md` 的完整正文。除本附录标题外，不对原文做删减或改写。原文中存在的历史行号/图资源引用问题已在融合正文 §0.1 说明；为保证内容完整，附录仍保留原样。

---

# vLLM V1：Engine Core：引擎核心与请求生命周期管理（详细设计 LLD · 深化修订版）

> 对应 HLD：`03-engine-core.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 把前端请求转化为持续推进的 Engine 迭代，并把执行结果、取消和故障反馈回请求状态。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Engine Core：引擎核心与请求生命周期管理架构图](assets/03-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
- [vllm/v1/engine/async_llm.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- [vllm/v1/engine/core_client.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py)
- [vllm/v1/engine/output_processor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py)
- [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['EngineCoreRequest', 'Request', 'SchedulerOutput'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | EngineCoreRequest；Request；SchedulerOutput；ModelRunnerOutput；EngineCoreOutputs；request_id；client_index；Future；finished_req_ids | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `EngineCoreRequest` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Request` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `SchedulerOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ModelRunnerOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `EngineCoreOutputs` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `request_id` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `client_index` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Future` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `finished_req_ids` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | `AsyncLLM.add_request()` | 前端请求登记入口；接收已规范化的请求数据，建立请求输出关联并进入内部提交路径。 | 见 §1.1 源码入口地图 |
| 2 | `AsyncLLM._add_request()` | 组织 OutputProcessor/RequestState 登记与 EngineClient 提交的先后顺序。 | 见 §1.1 源码入口地图 |
| 3 | `EngineCore.add_request()` | Engine 侧接纳请求，建立/更新 Request 并交给 Scheduler 管理。 | 见 §1.1 源码入口地图 |
| 4 | `EngineCore.step()` | 单次迭代协调 schedule、execute、wait、update 和输出形成。 | 见 §1.1 源码入口地图 |
| 5 | `Scheduler.schedule()` | 为当前迭代形成 SchedulerOutput，而非执行模型本身。 | 见 §1.1 源码入口地图 |
| 6 | `Executor.execute_model()` | 把 SchedulerOutput 派发到 Worker/ModelRunner，常以 Future 表示异步完成。 | 见 §1.1 源码入口地图 |
| 7 | `Scheduler.update_from_output()` | 将 ModelRunnerOutput 反馈到请求状态并生成 EngineCoreOutputs。 | 见 §1.1 源码入口地图 |
| 8 | `EngineCore.abort_requests()` | 把取消信号传递到 Engine 请求状态与调度资源管理。 | 见 §1.1 源码入口地图 |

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
接收与登记 -> EngineCore.add_request -> Scheduler.schedule -> Executor.execute_model -> 等待/聚合输出 -> Scheduler.update_from_output -> 输出回传/释放
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Engine Core：引擎核心与请求生命周期管理主流程图](assets/03-02-main-flow.svg)

### 3.1 请求接纳：先建立输出所有权，再进入 Engine
`AsyncLLM` 同时承担在线请求协程接口和前端状态协调。阅读 `_add_request()` 时要把两条动作拆开：一条是前端输出侧为 request ID 建立 collector/processor 状态；另一条是通过 EngineCoreClient 把请求消息提交给 EngineCore。先登记后提交的原因是 Engine 可能很快完成一个 step，若输出先于 collector 建立，前端就会出现无法路由的输出事件。

### 3.2 EngineCore.add_request：从消息变成调度状态
Engine 侧接收的是 EngineCoreRequest，而不是 HTTP Request。这里的关键不是“再解析一次用户输入”，而是建立调度器拥有的 Request 状态：请求状态、token 序列、采样参数、到达时间、优先级、block hash/多模态元数据等。状态 owner 从入口层的请求对象转为 EngineCore/Scheduler 内部对象。

### 3.3 step 的控制算法
一次 step 可按五个逻辑阶段阅读：① Scheduler.schedule 生成本轮工作集；② 判断是否有实际 scheduled token；③ Executor 提交执行；④ 处理同步/异步结果、异常、abort 和 speculative sampling 等分支；⑤ Scheduler.update_from_output 更新请求进度并产生 EngineCoreOutputs。注意这不是每个请求各执行一次，而是一个 step 同时服务当前 batch 中多个 request。

### 3.4 Future 的语义
`non_block=True` 的核心价值是把执行提交与执行完成解耦。Engine loop 可以先提交工作，再在适当时机消费 Future；Future 是 CPU 侧完成通知对象，不是 CUDA event 的同义词。分析延迟时应区分 submit latency、Future wait、GPU stream execution 和 output postprocess。

### 3.5 输出回传和 client 关联
EngineCoreOutputs 需要经过 EngineCoreProc/Client 的消息通道回到 AsyncLLM，再由 OutputProcessor 按 request/client 关联并形成异步输出。Engine 内部输出结构与 OpenAI API 响应结构不同；后续 detokenize、finish reason、logprobs 和 streaming chunk 仍属于输出处理/Serving 路径。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 接收与登记 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | EngineCore.add_request | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | Scheduler.schedule | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | Executor.execute_model | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | 等待/聚合输出 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | Scheduler.update_from_output | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | 输出回传/释放 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Engine Core：引擎核心与请求生命周期管理协作闭环](assets/03-03-collaboration.svg)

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

本篇重点对象：`EngineCoreRequest；Request；SchedulerOutput；ModelRunnerOutput；EngineCoreOutputs；request_id；client_index；Future；finished_req_ids`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
2. [vllm/v1/engine/async_llm.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
3. [vllm/v1/engine/core_client.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py)
4. [vllm/v1/engine/output_processor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py)
5. [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)

### 10.2 本地检索命令

```bash
rg -n "add_request|_add_request|add_request|step|schedule" vllm/
rg -n "class .*|def .*" vllm/v1/engine/core.py vllm/v1/engine/async_llm.py vllm/v1/engine/core_client.py vllm/v1/engine/output_processor.py vllm/v1/core/sched/scheduler.py
```

### 10.3 建议验证场景

分别验证无请求 step、正常请求、多个请求 continuous batching、abort 与执行异常；记录 request_id、step、scheduled token 数、Future 提交/完成时间和 finished request。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

把前端请求转化为持续推进的 Engine 迭代，并把执行结果、取消和故障反馈回请求状态。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？


## 源码行级定位：本轮已核验的定义入口

以下行号来自固定分支 `v0.35.0-study` 的 GitHub 源码页面；它们只标记已实际定位的函数定义，不代表所有间接调用点。

| 符号 | 固定分支源码位置 | 核验说明 |
|---|---|---|
| `EngineCore.add_request()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) | EngineCore 接收 Request 并交给 Scheduler 的定义入口。 |
| `EngineCore.step()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656) | step 的 schedule → execute_model(non_block=True) → wait/sample → update_from_output 主体。 |
| `Executor.execute_model()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py#L266) | 抽象 Executor 的 execute_model 重载与 non_block Future 契约。 |

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `AsyncLLM.add_request()` | 前端请求登记入口；接收已规范化的请求数据，建立请求输出关联并进入内部提交路径。 | 见 §1.1 源码入口地图 |
| `AsyncLLM._add_request()` | 组织 OutputProcessor/RequestState 登记与 EngineClient 提交的先后顺序。 | 见 §1.1 源码入口地图 |
| `EngineCore.add_request()` | Engine 侧接纳请求，建立/更新 Request 并交给 Scheduler 管理。 | 见 §1.1 源码入口地图 |
| `EngineCore.step()` | 单次迭代协调 schedule、execute、wait、update 和输出形成。 | 见 §1.1 源码入口地图 |
| `Scheduler.schedule()` | 为当前迭代形成 SchedulerOutput，而非执行模型本身。 | 见 §1.1 源码入口地图 |
| `Executor.execute_model()` | 把 SchedulerOutput 派发到 Worker/ModelRunner，常以 Future 表示异步完成。 | 见 §1.1 源码入口地图 |
| `Scheduler.update_from_output()` | 将 ModelRunnerOutput 反馈到请求状态并生成 EngineCoreOutputs。 | 见 §1.1 源码入口地图 |
| `EngineCore.abort_requests()` | 把取消信号传递到 Engine 请求状态与调度资源管理。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/03-01-architecture.svg`：架构边界与状态归属。
- `assets/03-02-main-flow.svg`：主流程阶段图。
- `assets/03-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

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



---

## 附录 B：原始代码走读文档（全文保留）

以下内容为原 `03-engine-core-code-walkthrough.md` 的完整正文。为满足“保留两份文档所有内容”，本附录不以融合正文摘要替代原走读内容。

---

# 03｜Engine Core：vLLM V1 引擎核心源码走读

> **文档类型：** 单模块代码走读（Code Walkthrough）  
> **专题编号：** 03｜Engine Core  
> **源码仓库：** [hanhui790127/vllm-v0.35.0-study](https://github.com/hanhui790127/vllm-v0.35.0-study)  
> **固定分支：** `v0.35.0-study`  
> **核心源码：** [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)  
> **关联源码：** [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)、[`core_client.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py)  
> **走读范围：** EngineCore 初始化、请求转换与接入、输入队列、主循环、Engine Step、Future 等待、输出回传、Abort、异常与关闭。

---

## 0. 本篇怎么读：从“看模块”改为“跟着代码执行”

这篇不再重复介绍 vLLM 的整体架构，也不试图把 Scheduler、KV Cache、Executor、GPU Worker 的内部实现全部塞进 Engine Core 文档。我们只沿着 Engine Core 自己的代码，把一个请求从进入 EngineCore 进程开始，追踪到一次或多次 Engine Step，再追踪结果离开 EngineCore 的过程。

建议阅读时始终打开三个源码文件：

1. [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)：本篇主角，EngineCore 算法本体与进程运行封装都在这里。
2. [`core_client.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py)：前端如何把 ADD/ABORT 消息发进 EngineCore，以及如何接收输出。
3. [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)：请求级协程和后台 Output Handler 如何与 EngineCoreClient 协作。

### 0.1 本文只分析哪条运行模式

本文以在线 `AsyncLLM` + 多进程 `EngineCoreProc` 的常见 V1 路径作为主线。`EngineCore` 是核心算法类；`EngineCoreProc` 继承它，在后台进程中增加 ZMQ、输入/输出队列、I/O 线程和 busy loop。某些离线或调试配置可以使用 `InprocClient`，Data Parallel 场景还会进入 `DPEngineCoreProc` 的扩展路径。

因此，阅读时要区分：

- `EngineCore`：执行核心，知道 Scheduler、Executor，负责一次 step 的控制逻辑。
- `EngineCoreProc`：运行容器，负责后台进程、消息输入输出和主循环。
- `EngineCoreClient`：前端代理接口；AsyncLLM 通常持有的是 `AsyncMPClient`，而不是直接持有 EngineCore 对象。

### 0.2 源码证据规则

本文链接使用固定分支的 GitHub 行号。行号以当前 `v0.35.0-study` 分支的 `core.py`、`async_llm.py` 和 `core_client.py` 文件为基准。之前旧版笔记中出现过的 `core.py:L3113`、`L3364` 等位置，与当前分支文件内容不一致，不能继续沿用；本篇重新按当前文件定位。

每个代码关系都区分：

- **直接调用**：函数体中确实调用另一个函数。
- **消息传递**：通过 ZMQ/Queue 把消息交给另一个执行上下文。
- **数据传递**：对象由一端构造、另一端消费，不代表同步调用。
- **异步完成关系**：Future、队列或输出任务决定何时能继续。

---

## 1. 先建立核心执行模型：EngineCore 并不是一个请求处理函数

EngineCore 的职责可以压缩成一句话：**持续把 Scheduler 当前管理的请求集合推进一个个执行迭代，并把每轮执行结果反馈给 Scheduler。**

它不是“收到一个 HTTP 请求就调用一次模型 forward”的函数。它维护的是一组请求的运行状态；一次 `step()` 可以服务多个请求，一个请求也通常跨越多个 step。

主链路如下：

```text
AsyncLLM
   │  EngineCoreRequest
   ▼
EngineCoreClient / AsyncMPClient
   │  ADD 消息（ZMQ）
   ▼
EngineCoreProc.process_input_sockets()       [I/O 线程]
   │  decode + preprocess_add_request()
   ▼
EngineCoreProc.input_queue                  [进程内 Queue]
   │
   ▼
EngineCoreProc.run_busy_loop()              [Engine 主线程]
   ├── _process_input_queue()
   │      └── _handle_client_request(ADD)
   │              └── EngineCore.add_request()
   │                      └── Scheduler.add_request()
   │
   └── _process_engine_step()
          └── EngineCore.step()
                 ├── Scheduler.schedule()
                 ├── Executor.execute_model(non_block=True)
                 ├── _wait_for_output(Future)
                 ├── _process_aborts_queue()
                 └── Scheduler.update_from_output()
                         │
                         ▼
                 EngineCoreOutputs
                         │
                         ▼
EngineCoreProc.output_queue → output I/O thread → ZMQ
                         │
                         ▼
AsyncMPClient → AsyncLLM._run_output_handler()
                         │
                         ▼
OutputProcessor → RequestOutputCollector → generate() 的调用方
```

这里有一个很重要的边界：`EngineCore.step()` 负责形成和更新引擎输出；它不负责把输出转换成最终的 OpenAI ChatCompletion JSON 或 SSE 文本块。后者属于 AsyncLLM Output Handler、OutputProcessor 和 Serving 层。

**本节源码入口：** [`EngineCore` 类定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L130)、[`EngineCoreProc` 类定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1264)、[`AsyncMPClient` 类定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1098)。

## 2. 第一个关键点：EngineCore 初始化时究竟创建了什么

### 2.1 入口：`EngineCore.__init__()`

源码：[`core.py：EngineCore.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L130)

初始化函数的参数值得先看清楚：

| 参数 | 含义 | 为什么 EngineCore 需要它 |
|---|---|---|
| `vllm_config` | 完整引擎配置 | 决定模型、并行、Scheduler、KV Cache、结构化输出等行为 |
| `executor_class` | Executor 实现类 | 由 EngineCore 创建实际执行后端 |
| `collect_stats` | 是否收集统计 | 决定 Scheduler/Engine 是否构造相关统计信息 |
| `executor_fail_callback` | 执行器失败回调 | 把 Executor 故障转换成 EngineCore 可处理的输入事件 |
| `include_finished_set` | 是否在输出中携带 finished 请求集合 | 影响 EngineCore 输出的完成请求信息 |

不要把 `executor_class` 理解成一个已经运行的 Worker。EngineCore 在初始化时通过它构造 `self.model_executor`，后续由这个对象提供执行接口。

### 2.2 初始化顺序：先执行后端，再建立 Scheduler

初始化的核心顺序可以从源码直接读出：

1. 初始化 checkpoint、KV cache reclaim 等 Engine 状态。
2. 保存 `vllm_config`、统计开关和 weight version。
3. `self.model_executor = executor_class(vllm_config)`，创建执行器。
4. 调用 `_initialize_kv_caches(vllm_config)`，通过 Executor 获取模型 KV 层配置、进行内存 profiling、确定 KV Cache 配置，并初始化 Worker 侧缓存。
5. 创建 `StructuredOutputManager`。
6. 根据配置取得 Scheduler 类并实例化 `self.scheduler`。
7. 初始化 effective attention block size、speculative decoding 相关开关、connector aggregator 等。
8. 根据 `max_concurrent_batches` 决定是否创建 `batch_queue`。
9. 选择 `step_fn`：普通模式绑定 `self.step`；批次队列模式绑定 `self.step_with_batch_queue`。
10. 创建 `aborts_queue`，初始化统计与 GC 相关状态。

关键源码位置：[`__init__()` 中 Executor 创建与 KV 初始化](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L159-L180)、[Scheduler 初始化](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L181-L201)、[batch_queue 与 step_fn 选择](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L215-L265)。

### 2.3 `_initialize_kv_caches()`：EngineCore 初始化中为什么会碰 KV Cache

源码：[`core.py：_initialize_kv_caches()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L277)

虽然 KV Cache 的运行时 block 分配属于 Scheduler/KV Cache Manager 专题，但 EngineCore 初始化时必须先完成全局缓存配置，Scheduler 才能使用这套配置工作。

该函数的关键动作包括：

- 向 Executor 查询 `get_kv_cache_layer_configs()`，获得模型层对 KV Cache 的需求。
- 解析 Mamba block size、KV Cache layout，以及 global KV cache groups。
- 通过 `determine_available_memory()` 测量可供 KV Cache 使用的显存预算。
- 调用 `get_kv_cache_configs()` 生成各 Worker 侧配置。
- 生成 Scheduler 使用的 KV Cache 配置，并同步 block size、hash block size、pipeline stages 等参数。
- 调用 `model_executor.initialize_from_config(kv_cache_configs)` 初始化执行侧缓存。
- 执行模型 warmup/compile；启用 extensible KV cache 时再完成扩容/容量最终确定。

从职责上看，EngineCore 在启动时负责把“模型侧 KV 需求、设备可用内存、Scheduler 的资源管理配置”对齐；它并不意味着 EngineCore 自己持有 GPU KV Tensor 并逐 token 写入。真正的设备缓存分配与读写继续由 Executor/Worker/ModelRunner 和模型 Attention 路径承担。

**读源码时要区分两类动作：**

- 初始化配置：EngineCore 调用 Executor，测量容量并建立缓存配置。
- 请求运行期分配：Scheduler 在 `schedule()` 过程中根据请求进度申请/释放逻辑 KV blocks。后者留给 04/05 专题深入。

---

## 3. 第二个关键点：`EngineCoreRequest` 如何变成 Scheduler 管理的 `Request`

这是旧版文档里最容易一句话带过、但实际非常值得逐行读的边界。

### 3.1 前端提交的不是 Scheduler 内部 `Request`

`AsyncLLM` 的 `add_request()` 最终提交的是 `EngineCoreRequest`。当前常见多进程路径中，`AsyncMPClient.add_request_async()` 会先设置 `request.client_index`，然后调用 `_send_input(EngineCoreRequestType.ADD, _with_packed_prompt(request))`，并确保输出队列接收任务已经启动。

源码：[`AsyncMPClient.add_request_async()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1271)

这个过程有三个重要点：

1. `client_index` 是 Engine Core 输出回送给哪个前端 client 的路由信息，不是模型请求的 request ID。
2. `_with_packed_prompt()` 在适用情况下将长 token ID 列表打包成 int32 ndarray，减少逐 token Python int 序列化开销；前端保留原始对象。
3. `_send_input()` 把消息发送到 EngineCore 进程，不等于 EngineCore 主线程已经把请求加入 Scheduler。

### 3.2 EngineCoreProc 的输入 I/O 线程先解码消息

源码：[`EngineCoreProc.process_input_sockets()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2075)

`EngineCoreProc.__init__()` 创建 `input_queue`、`output_queue` 和 `_deferred_inputs`，随后启动输入与输出 I/O 线程。源码注释明确说明，这些线程用于让 ZMQ socket I/O 与 GPU 执行重叠，并让部分序列化/反序列化与模型 forward 重叠。

输入线程收到消息后：

1. 从 multipart frames 中读取消息类型和 payload。
2. 将消息类型转换成 `EngineCoreRequestType`。
3. 对 ADD 消息，使用 `MsgpackDecoder(EngineCoreRequest, ...)` 解码成 `EngineCoreRequest`。
4. 调用 `preprocess_add_request(req)`，把输入消息转换成内部 `Request`。
5. 将 `(request_type, request)` 放入进程内 `input_queue`，交给 EngineCore busy loop。

关键代码位置：[`process_input_sockets()` 解码与预处理](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2082-L2172)。

### 3.3 `preprocess_add_request()`：把协议对象转换成运行时对象

源码：[`EngineCore.preprocess_add_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1189)

这是 EngineCore 输入边界的核心转换函数。它的 Docstring 特别说明：这个函数可以直接在 input processing thread 中执行，让请求初始化与 Model forward 并行。

逐项看它做了什么：

**第一步：处理多模态 receiver cache。** 如果 EngineCore 有 `mm_receiver_cache`，并且请求携带 `mm_features`，就通过 `get_and_update_features()` 取回/更新对应特征。这是前端多模态输入与 Engine 进程侧接收缓存之间的衔接。

**第二步：验证 LoRA 与 prompt logprobs 参数。** 如果启用了 LoRA 配置且请求带有 sampling params，就调用 `validate_prompt_logprobs()`。这一步是请求进入 Scheduler 前的参数约束检查。

**第三步：执行 Engine 侧 watermarking 约束。** 当配置要求强制 watermarking，且不是 greedy decoding 或 trace replay 等例外时，可能将 `params.watermarking` 强制置为 True。

**第四步：计算前端 block hashes。** `frontend_block_hashes(request, self.prefix_hash_config)` 取得前端提供的 block hash 信息。后续 Request 构造时会结合 Engine 侧 block hasher 使用。

**第五步：构造内部 `Request`。**

```python
req = Request.from_engine_core_request(
    request, self.request_block_hasher, frontend_hashes
)
```

这行是对象边界的核心：`EngineCoreRequest` 是跨前端/Engine 边界的请求载体；`Request` 是 Engine/Scheduler 侧管理请求生命周期的内部对象。两者不能混称。

**第六步：初始化 structured output grammar。** 如果 `req.use_structured_output`，调用 `structured_output_manager.grammar_init(req)`。源码注释说明 grammar compilation 是异步的，Scheduler 在调度请求前会检查编译状态。

函数最终返回 `(req, request.current_wave)`。`request_wave` 是 Data Parallel 调度语义的一部分，普通单 DP 场景可以先把它理解为 wave 元数据。

### 3.4 为什么预处理放在 I/O 线程

这不是把所有 Engine 算法搬到 I/O 线程。它只是把相对独立的请求解码/预处理提前做掉，使主 Engine loop 不必等到模型执行结束后才开始构造 `Request`。

从并发结构上看：

```text
Input I/O Thread                         Engine Main Thread
----------------                         ------------------
recv ZMQ ADD
  -> decode EngineCoreRequest
  -> preprocess_add_request()
  -> Request
  -> input_queue.put()  ----------------> _process_input_queue()
                                           -> _handle_client_request(ADD)
                                           -> add_request(Request)
                                           -> Scheduler.add_request()

                                         EngineCore.step() / GPU work
```

注意：输入预处理线程不直接调用 `Scheduler.add_request()`；它构造 `Request` 后把消息放进队列，最终由 EngineCore 主循环完成 Scheduler 接纳。这样可以把请求对象准备与调度状态修改分开。

---

## 4. 第三个关键点：`EngineCore.add_request()` 只负责接纳，不负责执行

源码：[`EngineCore.add_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520)

主循环从输入队列取到 ADD 消息后，最终会进入 `EngineCore.add_request(request, request_wave)`。

这个函数的实际职责包括：

1. 检查 `request.request_id` 必须是字符串。
2. 如果是 pooling 请求，验证任务类型是否属于模型支持的 pooling tasks。
3. 如果请求带有 KV transfer 参数但没有配置 KV Connector，记录 warning，禁用该请求的 KV transfer 能力。
4. 如果请求带有 encoder-cache transfer 参数但没有 EC Connector，记录 warning，禁用对应 transfer 能力。
5. 调用 `self.scheduler.add_request(request)`，把内部 Request 交给 Scheduler。
6. 对 `abort_immediately` 请求，加入 Scheduler 后立即调用 `abort_requests()`，以便触发 Connector 请求完成钩子，释放 admission 前已经占用的 transfer 资源。

可以把函数的核心部分理解为：

```python
self.scheduler.add_request(request)
if request.abort_immediately:
    self.abort_requests([request.request_id])
```

但不要只看这两行就忽略前面的校验和资源边界。

### 4.1 `abort_immediately` 为什么不是直接丢弃

源码注释给出的原因是：Connector 可能已经为请求预留了 KV-transfer 相关资源。即使请求不应正常进入调度，也要让它经过请求完成/中止钩子，从而回收 admission 之前持有的远端资源。因此它不是简单的“忽略请求”，而是走一条能触发资源清理的受控路径。

### 4.2 `abort_requests()` 的职责非常窄

源码：[`EngineCore.abort_requests()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L561)

函数本身将 request IDs 交给：

```python
self.scheduler.finish_requests(
    request_ids, RequestStatus.FINISHED_ABORTED
)
```

EngineCore 并不在这里自行实现 running/waiting 队列删除、KV block 释放等细节；这些状态和资源动作属于 Scheduler 的职责。EngineCore 只把终止语义传递给 Scheduler。

---

## 5. 第四个关键点：EngineCoreProc 的主循环如何运行

现在进入 `core.py` 的进程运行层。前面看到 `EngineCore` 是核心算法；但多进程模式下，它被 `EngineCoreProc` 包装在后台进程中。

### 5.1 `EngineCoreProc.__init__()`：建立队列和 I/O 线程

源码：[`EngineCoreProc.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1264)

初始化时先创建：

- `input_queue`：输入线程向 Engine 主循环交付消息的进程内队列。
- `output_queue`：Engine 主循环向输出线程交付结果的队列。
- `_deferred_inputs`：在模型 step 等待期间取出、但必须延迟到 step 完成后处理的消息。
- `aborts_queue`：来自输入线程的请求中止信息，可在执行期间更快地处理。

之后通过 `super().__init__(...)` 初始化 EngineCore 本体，再启动 `process_input_sockets` 和 `process_output_sockets` 两个 daemon thread。

源码注释强调，这两条 I/O 线程让 ZMQ socket I/O 与 GPU 工作重叠，也让序列化/反序列化的一部分工作与模型 forward 重叠。换句话说，EngineCoreProc 不只是“多包了一层进程”，它还把 socket I/O 与主循环隔离开。

### 5.2 `run_busy_loop()`：引擎主循环入口

源码：[`EngineCoreProc.run_busy_loop()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708)

核心代码结构：

```python
while self._handle_shutdown():
    self._process_input_queue()
    self._maybe_publish_request_counts()
    self._process_engine_step()
    self._maybe_publish_request_counts()
```

逐句理解：

**`_handle_shutdown()`**：先检查是否有 shutdown 请求。如果仍需运行则继续循环；如果已经进入关闭阶段且没有待处理工作，则退出。

**`_process_input_queue()`**：在推进模型 step 前处理输入消息。若当前没有 work，会阻塞等待新消息；如果已有 work，则消费已经到达的消息，然后返回给主循环。

**`_maybe_publish_request_counts()`**：在 step 前后按需发布 Scheduler 请求计数和 KV cache 使用情况。它是可观测性/DP load balancing 的辅助动作，不是模型执行的必要步骤。

**`_process_engine_step()`**：真正调用 `step_fn()` 推进一次引擎迭代，并把本轮输出放入 `output_queue`。

所以主循环的控制模型是：**先处理控制消息，再推进一个 Engine step，再把结果交给输出通道，然后进入下一轮。**

### 5.3 `has_work()` 决定 Engine 是否应该继续推进

源码：[`EngineCoreProc.has_work()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1697)

```python
return (
    self.engines_running
    or self.scheduler.has_requests()
    or bool(self.batch_queue)
)
```

这里至少有三种“引擎需要继续运行”的原因：

- `engines_running`：运行控制状态要求引擎继续执行（例如 DP wave/同步场景）。
- `scheduler.has_requests()`：Scheduler 中还有请求需要推进或尚未移出 batch 的完成请求。
- `batch_queue` 非空：异步 batch pipeline 中仍有在途 batch。

这也解释了为什么“当前没有新 HTTP 请求”不等于 EngineCore 可以退出：只要已有请求还没完成，或者 batch queue 里仍有未回收结果，引擎就必须继续推进。

### 5.4 `_process_input_queue()`：为什么既有 deferred 又有普通队列

源码：[`EngineCoreProc._process_input_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731)

函数先处理 `_deferred_inputs`，再根据 `has_work()` 决定是否阻塞等新消息。如果没有 work 且 Engine 仍处于运行状态，它会：

1. 通知等待 Engine idle 的回调；
2. 在输入队列为空时清理 aborts queue 中的冗余项；
3. 根据 `process_input_queue_block` 决定阻塞或非阻塞读取；
4. 取出消息并调用 `_handle_client_request()`；
5. 当不需要阻塞时退出等待；
6. 最后继续 drain 当前已到达的其他消息。

`_deferred_inputs` 的意义在于：有些消息在模型执行期间被输入线程送来，但它们不允许在当前 step 尚未完成时处理。EngineCoreProc 会先把它们缓存起来，等下一次进入 `_process_input_queue()` 时优先处理，保证这些消息不会被丢弃，也不会破坏 step 内部状态的一致性。

### 5.5 `_handle_client_request()`：按消息类型分发

源码：[`EngineCoreProc._handle_client_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1871)

当前代码至少处理这些消息类型：

| 消息类型 | 处理行为 | 走向 |
|---|---|---|
| `WAKEUP` | 不执行请求逻辑，作为唤醒事件 | 让 idle loop 从输入等待中醒来 |
| `ADD` | 解包 `(req, request_wave)`，检查 shutdown/paused 状态，再调用 `add_request()` | Scheduler 接纳请求 |
| `ABORT` | 调用 `abort_requests()` | Scheduler 将请求标记为 aborted |
| `UTILITY` | 解析 client index、call id、方法名和参数，调用 Utility 方法并回传结果 | 控制/管理类 API |
| `EXECUTOR_FAILED` | 抛出 RuntimeError | 进入 Engine 故障处理路径 |

这里要注意，`UTILITY` 与 `ADD`/`ABORT` 不同。它不是生成请求，而是管理 Engine 的调用（例如 profile、sleep/wakeup、cache reset 等）。

### 5.6 ADD 请求可能在进入 Scheduler 前被拒绝

`_handle_client_request(ADD)` 并不是无条件调用 `add_request()`。它先经过：

- `_reject_add_in_shutdown()`：Engine 正在 shutdown 时拒绝新请求，并向对应 client 发送 abort output。
- `_reject_add_while_paused()`：引擎暂停并设置 `reject_new_requests` 时，返回 retryable `engine_paused` 错误；若请求带有 KV transfer 参数，仍可能通过 `abort_immediately` 路径触发 Connector 清理。

源码：[`_handle_client_request()` 与拒绝逻辑](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1871-L1933)。

---

## 6. 第五个关键点：`_process_engine_step()` 是 busy loop 与 EngineCore.step 的连接处

源码：[`EngineCoreProc._process_engine_step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769)

它做的事情不复杂，但非常关键：

1. feed watchdog，表明 Engine loop 正在推进；
2. 调用 `self.step_fn()`；
3. 将返回的 `EngineCoreOutputs` 逐个放入 `output_queue`；
4. 调用 `post_step(model_executed)`；
5. 如果本轮没有执行模型，但 Scheduler 仍有请求（例如等待远端 KV 或延迟释放），短暂 `sleep(0.001)`，让后台 transfer thread 有机会运行。

这意味着 `EngineCore.step()` 不直接把结果发到 ZMQ socket。它返回 Python 侧的 outputs；`_process_engine_step()` 把 outputs 放到 `output_queue`；另一个 output I/O thread 再从队列取出并通过 ZMQ 发送。

### 6.1 为什么要有 `_process_engine_step()` 这一层

职责拆分非常清楚：

- `step()`：一次 Engine 迭代的算法逻辑。
- `_process_engine_step()`：busy loop 对 step 的驱动、输出入队和 post-step hook。
- `process_output_sockets()`：输出队列到 ZMQ socket 的传输。

如果把三者混为一个“EngineCore 执行函数”，就会误以为 `step()` 自己负责 IPC 发送，也会忽略输出 I/O 与 GPU 计算之间的并发。

---

## 7. 第六个关键点：逐句走读 `EngineCore.step()`

源码：[`EngineCore.step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656)

这是本篇最核心的函数。源码 Docstring 已经给出它的三件事：Schedule、Execute、Make output。

### 7.1 函数签名与返回值

```python
def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
```

返回两个值：

- `dict[int, EngineCoreOutputs]`：按 client index 分组的输出。EngineCore 可能同时服务多个前端 client，因此输出需要保留路由归属。
- `bool`：本轮是否执行了模型工作。这个标志后续会传给 `post_step()`，也被 EngineCoreProc 用于判断是否需要让出 GIL。

### 7.2 第一步：检查 Scheduler 是否还有请求

```python
if not self.scheduler.has_requests():
    return {}, False
```

这里检查的是 Scheduler 内部是否还有请求，而不是输入队列里有没有消息，也不是 HTTP Server 当前有多少连接。

为什么要检查“finished but not yet removed from batch”的请求？源码注释指出，Scheduler 可能仍保留已经完成但尚未从 batch 中移除的请求。因此 `has_requests()` 的语义不能简单理解成“还有用户请求正在生成 token”。

若没有请求，返回空输出和 `False`，主循环可以继续等待新工作。

### 7.3 第二步：Scheduler 生成本轮 `SchedulerOutput`

```python
scheduler_output = self.scheduler.schedule(
    self._should_throttle_prefills()
)
```

EngineCore 将调度决策委托给 Scheduler。`_should_throttle_prefills()` 决定本轮是否应延后 Prefill，以满足 prefill schedule interval 等节奏控制。

此处只记录 EngineCore 与 Scheduler 的接口合同：

- EngineCore 提供是否 throttle prefill 的控制参数；
- Scheduler 读取内部 waiting/running 请求状态、token budget、KV Cache 资源等信息；
- Scheduler 返回 `SchedulerOutput`，描述本轮应该执行的工作。

`SchedulerOutput` 的具体字段、waiting/running 队列推进、KV block 分配和抢占策略不在这里展开，留给 04 Scheduler 和 05 KV Cache Manager。

### 7.4 第三步：更新 `num_executed_steps`

```python
if scheduler_output.total_num_scheduled_tokens > 0:
    self.num_executed_steps += 1
```

这不是简单的 step 计数器。源码注释明确说明，它统计的是“调度了 token 的 steps”，空的 `schedule()` 调用不计入。

这个计数会影响 `_should_throttle_prefills()`：

```python
interval > 1 and self.num_executed_steps % interval != 0
```

因此它参与 Prefill 节奏控制，而不是单纯用于日志展示。

### 7.5 第四步：非阻塞提交模型执行

```python
future = self.model_executor.execute_model(
    scheduler_output, non_block=True
)
```

这里是 EngineCore 控制层与 Executor 执行层之间最重要的调用边界。

`non_block=True` 表明 EngineCore 请求 Executor 提交本轮模型执行时，不要求当前调用点同步等待执行结束。返回的 `future` 表示这次执行的完成结果。

需要避免三个误解：

1. `execute_model()` 返回 Future，不代表 GPU kernel 已经执行完毕。
2. Future 不是 CUDA Event 的同义词；它是 Python 侧执行完成/结果的抽象。
3. EngineCore 并不直接调用 Transformer 每一层；具体执行由 Executor、Worker、ModelRunner 接手。

### 7.6 第五步：取得 Grammar 输出约束

```python
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
```

EngineCore 从 Scheduler 获取与本轮执行关联的 grammar bitmask。它与结构化输出约束有关，供采样路径使用。

这一步放在模型执行提交之后，体现了 EngineCore 在组织异步执行的同时，准备后续采样所需的控制数据。

### 7.7 第六步：等待模型结果，必要时单独采样

```python
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
```

这是一个重要分支：

- `_wait_for_output(future)` 取得执行结果；
- 如果结果为 `None`，EngineCore 再调用 `sample_tokens(grammar_output)`。

所以不能把模型 forward 与 token sampling 简化为“Executor.execute_model 一次就返回最终 token”。某些执行路径会把 sampling 放在单独的接口中；具体何时返回 `None`、何时在 worker 执行路径中完成采样，取决于执行模式与配置。

整个等待过程包在 `log_error_detail(scheduler_output)` 上下文中。若模型执行期间抛出普通 Exception，该上下文会 dump 当前配置、SchedulerOutput 和 Scheduler stats，再重新抛出异常。

### 7.8 `_wait_for_output()` 不只是 `future.result()`

源码：[`EngineCore._wait_for_output()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L693)

```python
def _wait_for_output(self, future):
    self._handle_inputs_while_waiting(future)
    return future.result()
```

这两行很关键。EngineCore 在等待模型执行完成时，先调用 `_handle_inputs_while_waiting()`，给 EngineCoreProc 一个机会处理某些新到达的输入消息。

在基础 `EngineCore` 类中，这个函数是空实现；`EngineCoreProc` 覆盖它，实际检查 Future 的 `poll()` / `wait_briefly()` 能力，并在等待期间处理允许即时处理的消息类型。

### 7.9 第七步：模型执行期间的 Abort 在状态回写前处理

```python
self._process_aborts_queue()
```

EngineCoreProc 的输入线程会把 ABORT 消息放进 `aborts_queue`，同时也放进普通 `input_queue`。双队列的设计目的：

- `aborts_queue`：允许 EngineCore 在 step 等待期间尽早处理 abort；
- `input_queue`：保留消息顺序，避免请求消息被跳过或造成资源泄漏。

源码注释指出 Scheduler 的 abort 操作是幂等的，因此同一个 abort 在两个路径被触及不会造成重复状态破坏。

`_process_aborts_queue()` 会把队列中的 request IDs 合并成一批，再调用 `abort_requests()`，由 Scheduler 统一标记为 `FINISHED_ABORTED`。

源码：[`_process_aborts_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L833)。

### 7.10 第八步：Scheduler 根据执行结果推进状态

```python
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

这是 Engine Step 的状态闭环。

输入有两个：

- `scheduler_output`：本轮计划，描述哪些请求参与本轮、各自执行多少 token，以及对应执行元数据；
- `model_output`：Executor/Worker 返回的执行结果。

Scheduler 用这两个对象匹配“本轮原计划”和“实际执行结果”，推进请求 token 进度、完成状态及相关资源状态，并形成 `EngineCoreOutputs`。

**这里是 EngineCore 与 Scheduler 的责任分界：** EngineCore 负责调度调用顺序和执行结果反馈；Scheduler 负责理解请求调度状态并完成状态更新。

### 7.11 第九步：附加迭代统计与权重版本

```python
self._attach_iteration_details(engine_core_outputs, iteration_details)
self._attach_weight_version(engine_core_outputs)
```

这两步不改变模型 token 计算结果，但为输出补充观测与版本上下文：

- iteration details：在配置允许时，将本轮 ctx/generation request 数、token 数、工作负载等记录附加到统计信息；
- weight version：将当前 `_weight_version` 写入每个 `EngineCoreOutputs`。

随后返回：

```python
return (
    engine_core_outputs,
    scheduler_output.total_num_scheduled_tokens > 0,
)
```

第二个返回值不是“请求是否完成”，而是“本轮是否安排了 token 执行”。请求是否结束要看 Scheduler 更新后产生的输出/finished 信息。

### 7.12 把 `step()` 归纳成可检查的执行顺序

| 顺序 | 代码动作 | 输入 | 输出/副作用 | 状态 owner |
|---:|---|---|---|---|
| 1 | `scheduler.has_requests()` | Scheduler 当前状态 | 决定是否空返回 | Scheduler |
| 2 | `scheduler.schedule()` | 当前请求集合、throttle 标志 | `SchedulerOutput` | Scheduler |
| 3 | 更新 `num_executed_steps` | scheduled token 数 | EngineCore 计数变化 | EngineCore |
| 4 | `model_executor.execute_model()` | `SchedulerOutput` | Future | Executor |
| 5 | `get_grammar_bitmask()` | SchedulerOutput | grammar output | Scheduler/structured output |
| 6 | `_wait_for_output()` | Future | ModelRunnerOutput 或 None | Executor/Worker |
| 7 | 必要时 `sample_tokens()` | grammar output | 采样结果 | Executor/Worker |
| 8 | `_process_aborts_queue()` | Abort request IDs | Scheduler 终止请求 | EngineCore → Scheduler |
| 9 | `scheduler.update_from_output()` | SchedulerOutput + model_output | EngineCoreOutputs | Scheduler |
| 10 | attach stats/version | outputs + metadata | 完整 EngineCoreOutputs | EngineCore |

---

## 8. 特殊执行路径：`step_with_batch_queue()` 为什么存在

源码：[`EngineCore.step_with_batch_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L712)

初始化时，EngineCore 根据 `vllm_config.max_concurrent_batches` 决定是否创建 `batch_queue`。如果队列不存在，`step_fn = self.step`；如果队列存在，`step_fn = self.step_with_batch_queue`。

`step_with_batch_queue()` 的 Docstring 描述了它的策略：

1. batch queue 没满时，优先尝试 schedule 新 batch；
2. 如果成功提交新 batch，当前调用可以先返回空输出；填充 batch queue 的优先级高于立刻取回模型输出；
3. 如果不能再提交新 batch（队列满或没有可调度请求），就等待队首 batch 完成；
4. 根据完成的输出更新 Scheduler。

### 8.1 这和普通 `step()` 有什么不同

普通 `step()` 的逻辑近似：提交一个执行任务 → 等待它完成 → 更新 Scheduler → 返回结果。

批次队列模式则允许多个 batch 在途：

```text
时间 ───────────────────────────────────────────────>

Batch A: schedule ── execute(Future A) ───────────────┐
Batch B:       schedule ── execute(Future B) ─────────┤
Batch C:              schedule ── execute(Future C) ──┤
                                                      ▼
                                           按队列顺序取回/更新 Scheduler
```

这是一种执行流水化/在途 batch 管理，不是让同一个 Scheduler 状态被任意并发修改。代码通过 batch queue、deferred step 和 Future 约束先后关系。

### 8.2 `deferred_step` 的存在说明什么

源码注释指出，Worker 在下一轮 step 之前可能需要 deferred step 的 `sample_tokens()` 结果。因此某些执行分支会先保留 `SchedulerOutput` 和执行 Future，待必要 token/grammar 信息准备好后再完成采样。

这一机制进一步说明：不能把“一个 Engine step”想象成一段完全同步的函数调用栈。批次队列模式有明确的提交、等待、采样和状态更新时序。

本篇只解释 EngineCore 如何管理批次 Future；Pipeline Parallel 下具体如何消除 pipeline bubble，以及各 stage 的执行细节，留给 Executor/Worker/ModelRunner 专题。

---

## 9. EngineCore 输出如何离开进程

### 9.1 `step()` 返回不等于前端已经收到

`step()` 返回 `dict[int, EngineCoreOutputs]`。`_process_engine_step()` 将这些输出逐个放入 `output_queue`。随后 `process_output_sockets()` 线程从 `output_queue` 取出消息，编码并发送到相应 ZMQ output socket。

源码：[`_process_engine_step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769)、[`process_output_sockets()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2173)。

### 9.2 `AsyncMPClient` 接收 EngineCoreOutputs

`AsyncMPClient` 创建 `outputs_queue`，并通过 `_ensure_output_queue_task()` 启动独立 asyncio task。该任务从 output socket 接收 multipart frames，验证 Engine 是否仍存活，解码成 `EngineCoreOutputs`，再交给前端 asyncio 队列。

源码：[`AsyncMPClient._ensure_output_queue_task()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1137)。

### 9.3 AsyncLLM 的后台 Output Handler 再做请求级处理

源码：[`AsyncLLM._run_output_handler()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820)

后台任务持续执行：

1. `await engine_core.get_output_async()` 获取 EngineCore 输出；
2. 将输出按 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 分块，避免一次处理过多结果长时间占用 event loop；
3. 调用 `output_processor.process_outputs(...)`；
4. 如果 stop string 等条件导致请求需要 abort，调用 `engine_core.abort_requests_async(...)`；
5. 更新 Scheduler stats，并记录日志。

这里有两个非常重要的并发事实：

- EngineCore busy loop 可以继续推进后续 step；
- AsyncLLM Output Handler 同时消费先前 step 产生的输出，并把它们分发给请求级 Collector。

所以模型侧执行与前端输出处理是可重叠的两条路径，不应画成严格串行的单线程链。

### 9.4 `generate()` 是请求调用方消费输出的地方

源码：[`AsyncLLM.generate()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702)

`generate()` 先调用 `add_request()` 得到 `RequestOutputCollector`，再循环从 Collector 取结果并 `yield` 给调用方，直到 `out.finished`。因此：

- Output Handler 是生产者：EngineCoreOutputs → RequestOutput → Collector；
- `generate()` 是消费者：Collector → `yield`；
- Serving 是更上层的消费者：把 RequestOutput 转成 HTTP/SSE。

### 9.5 输出链路的对象不要混淆

| 对象 | 所属层 | 主要含义 |
|---|---|---|
| `ModelRunnerOutput` | Executor/Worker → EngineCore | 模型执行侧结果 |
| `EngineCoreOutputs` | EngineCore → EngineCoreClient | 引擎侧封装的输出，可按 client index 路由 |
| `RequestOutput` | OutputProcessor → AsyncLLM 调用方 | 请求级、可供上层消费的结果 |
| OpenAI ChatCompletion / SSE chunk | Serving/API | 协议层响应 |

---

## 10. Abort：取消请求时到底发生了什么

取消路径至少涉及两个入口：前端请求协程取消，以及 OutputProcessor 识别出请求已经因 stop string 等原因应停止继续执行。

### 10.1 AsyncLLM 侧的取消

`AsyncLLM.generate()` 捕获 `asyncio.CancelledError` 或 `GeneratorExit` 时，如果已经创建 Collector，就调用 `abort(q.request_id, internal=True)`，随后重新抛出取消异常。

源码：[`AsyncLLM.generate()` 的取消分支](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L773)。

`AsyncLLM.abort()` 负责协调前端输出状态和 EngineCoreClient 的 abort 请求。其作用不是“直接杀掉 GPU kernel”，而是把 request ID 的中止语义传给 EngineCore。

源码：[`AsyncLLM.abort()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L909)。

### 10.2 Core Client 把 ABORT 消息发送给 EngineCore

`AsyncMPClient.abort_requests_async()` 在 request IDs 非空且 Engine 尚未死亡时，发送 `EngineCoreRequestType.ABORT` 消息。

源码：[`AsyncMPClient.abort_requests_async()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py#L1275)。

### 10.3 EngineCoreProc 的输入线程双写两个队列

在 `process_input_sockets()` 中，ABORT 消息被解码后：

- 放进 `aborts_queue`，允许 step 等待期间尽快处理；
- 同时放进 `input_queue`，确保输入消息顺序和常规分发路径仍然完整。

源码：[`process_input_sockets()` 的 ABORT 双队列逻辑](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2165)。

### 10.4 EngineCore 在合适的 step 边界处理 abort

`_process_aborts_queue()` 合并 request IDs，再调用 `abort_requests()`；后者调用 `scheduler.finish_requests(..., FINISHED_ABORTED)`。

源码：[`_process_aborts_queue()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L833)、[`abort_requests()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L561)。

### 10.5 为什么说取消不是同步打断正在运行的 GPU kernel

从上述代码可以确认的是：ABORT 作为控制消息进入 EngineCore，EngineCore 在可处理的时机将请求终止状态交给 Scheduler。不能仅凭这条路径断言 GPU 上已经提交的 kernel 会被逐请求中断。更准确的理解是：引擎在后续状态推进/输出处理边界识别取消请求，并阻止该请求继续占用后续调度生命周期；已提交的设备工作仍需遵循执行后端的完成语义。

---

## 11. 异常路径：执行失败如何被 EngineCore 感知

### 11.1 Executor failure callback

在 `EngineCoreProc.__init__()` 中，传给 EngineCore 的 `executor_fail_callback` 会把 `EXECUTOR_FAILED` 消息放进 `input_queue`。因此 Executor 故障被转换成 EngineCore 输入事件，而不是由外部线程直接修改 Scheduler 状态。

源码：[`EngineCoreProc.__init__()` 中的 executor_fail_callback](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1276)。

### 11.2 `_handle_client_request(EXECUTOR_FAILED)`

输入消息分发遇到 `EXECUTOR_FAILED` 时会抛出 `RuntimeError("Executor failed.")`。这会使 EngineCore busy loop 进入故障处理/进程退出路径。

源码：[`_handle_client_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1871)。

### 11.3 `log_error_detail()`：保留模型执行失败现场

源码：[`EngineCore.log_error_detail()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L568)

它是一个 context manager。模型执行等待期间若抛出普通 `Exception`，函数会调用 `dump_engine_exception(vllm_config, scheduler_output, scheduler.make_stats())`，然后重新抛出原异常。

它不吞掉异常，也不是请求级重试器。它的价值是把失败时的调度现场保存下来，帮助分析某个 batch 为什么失败。

### 11.4 请求预处理失败与模型执行失败是两条不同路径

在 `process_input_sockets()` 里，`preprocess_add_request()` 可能抛出：

- `MultiModalCacheMissError`：走多模态缓存 miss 处理；
- `VLLMValidationError`：向请求返回 validation error，不让整个 Engine 进程退出；
- 其他异常：走 request preprocessing error 处理。

这些是请求接入阶段的错误，不应与 `execute_model()` 失败混为一谈。

---

## 12. Shutdown：EngineCore 如何结束运行

### 12.1 Shutdown 状态

源码定义 `EngineShutdownState`：

- `RUNNING`：正常运行；
- `REQUESTED`：收到关闭请求，准备进入 shutdown；
- `SHUTTING_DOWN`：不再接受新工作，等待/清理剩余工作。

源码：[`EngineShutdownState`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1240)。

### 12.2 `_handle_shutdown()` 决定 abort 还是 drain

源码：[`EngineCoreProc._handle_shutdown()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1792)

当状态为 `REQUESTED` 时，读取 `shutdown_timeout`：

- `shutdown_timeout == 0`：abort 模式，Scheduler 将未完成请求标记为 `FINISHED_ABORTED`，并向相应 client 发送 abort outputs；
- `shutdown_timeout > 0`：drain 模式，等待在途请求处理完成。

随后状态进入 `SHUTTING_DOWN`。当 `has_work()` 为 False 时，busy loop 结束并进入资源 teardown。

### 12.3 `EngineCore.shutdown()` 清理本进程资源

源码：[`EngineCore.shutdown()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L841)

主要动作：

1. 清理 structured output backend；
2. 关闭 Model Executor；
3. 关闭 Scheduler；
4. `gc.unfreeze()`，恢复 GC 对 Engine 初始化期间冻结对象的可见性；
5. 清理 distributed 环境和缓存内存。

这里要把“请求级 abort”和“进程级 shutdown”区分开。前者终止某些请求；后者负责整个 EngineCore 运行环境的生命周期结束。

---

## 13. 把整个模块串成一条真实代码走读路线

下面按源码阅读顺序排列。建议不要一次读完整个 `core.py`，而是按调用链分段跟读。

| 顺序 | 文件/函数 | 阅读时要回答的问题 |
|---:|---|---|
| 1 | `AsyncLLM.add_request()` | 输入是 EngineCoreRequest 还是 Prompt/EngineInput？何时转换？ |
| 2 | `AsyncLLM._add_request()` | 为什么先登记 OutputProcessor，再 await EngineCoreClient？ |
| 3 | `AsyncMPClient.add_request_async()` | client_index 如何设置？ADD 消息如何发送？ |
| 4 | `EngineCoreProc.process_input_sockets()` | ZMQ frame 如何解码？预处理在哪个线程？ |
| 5 | `EngineCore.preprocess_add_request()` | EngineCoreRequest 如何变成 Request？有哪些输入侧副作用？ |
| 6 | `EngineCoreProc._process_input_queue()` | deferred 输入为何优先？何时阻塞？ |
| 7 | `EngineCoreProc._handle_client_request()` | ADD/ABORT/UTILITY/EXECUTOR_FAILED 如何分流？ |
| 8 | `EngineCore.add_request()` | 请求经过哪些校验后交给 Scheduler？ |
| 9 | `EngineCoreProc.run_busy_loop()` | 为什么主循环是“输入处理 + step + 输出发布”？ |
| 10 | `EngineCoreProc._process_engine_step()` | step 返回值如何进入 output_queue？ |
| 11 | `EngineCore.step()` | schedule、execute、wait、abort、update 的精确顺序？ |
| 12 | `EngineCore._wait_for_output()` | Future 等待期间能否处理输入？ |
| 13 | `EngineCoreProc._handle_inputs_while_waiting()` | 哪些消息能即时处理，哪些必须 deferred？ |
| 14 | `EngineCore.step_with_batch_queue()` | 在途 batch、Future 和 deferred_step 如何协作？ |
| 15 | `EngineCoreProc.process_output_sockets()` | EngineCoreOutputs 如何编码并发出？ |
| 16 | `AsyncMPClient._ensure_output_queue_task()` | 前端如何收取并解码输出？ |
| 17 | `AsyncLLM._run_output_handler()` | 输出如何进入 OutputProcessor？ |
| 18 | `AsyncLLM.generate()` | Collector 如何把结果逐次 yield 给调用方？ |
| 19 | `AsyncLLM.abort()` / `EngineCore.abort_requests()` | 取消如何跨前后端传递？ |
| 20 | `EngineCoreProc._handle_shutdown()` / `EngineCore.shutdown()` | 退出时如何 drain/abort 和释放资源？ |

---

## 14. 本篇应当真正掌握的几个源码结论

1. **EngineCore 与 EngineCoreProc 不是同一个职责层。** 前者负责推理迭代，后者负责进程运行、输入输出队列和主循环。
2. **EngineCoreRequest 与 Request 是两个不同边界的对象。** 前者通过 Client/IPC 进入；后者由 `preprocess_add_request()` 构造并交给 Scheduler 管理。
3. **请求预处理可以与模型 forward 重叠。** `preprocess_add_request()` 被放在输入 I/O 线程调用，但 Scheduler 接纳仍由 Engine 主循环执行。
4. **`add_request()` 只接纳请求。** 它做类型/能力检查并调用 `scheduler.add_request()`，不执行模型。
5. **`run_busy_loop()` 是持续运行的控制循环。** 它处理输入、推进 Engine step，并在前后发布必要的请求统计。
6. **`step()` 是一次调度执行闭环。** Scheduler 产生计划，Executor 异步执行，EngineCore 等待结果、处理 abort，再由 Scheduler 更新请求状态。
7. **Future 不等于 GPU kernel 完成的直接同义词。** 它是 Python 执行接口的完成结果抽象；底层可能包含 Worker、进程、设备流等多层机制。
8. **输出回传是另一条异步路径。** `step()` 不直接返回 HTTP；输出经 output_queue、ZMQ、AsyncMPClient、Output Handler、OutputProcessor 后才成为请求级结果。
9. **Abort 是请求状态管理，不是保证中断已提交的 GPU kernel。** EngineCore 把终止语义交给 Scheduler，实际执行完成遵循 Executor/Worker 的完成语义。
10. **普通 step 与 batch queue step 是两种不同执行组织方式。** 是否使用由初始化配置决定，不能只围绕 `step()` 一个函数解释所有模式。

---

## 附录 A：本篇涉及的核心源码索引

| 源码文件 | 关键符号 | 本篇用途 |
|---|---|---|
| [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) | `EngineCore` | 初始化、请求接纳、step 算法 |
| [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) | `EngineCoreProc` | 进程包装、队列、主循环、ZMQ I/O |
| [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | `AsyncLLM.add_request()` / `_add_request()` | 请求登记和提交 |
| [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | `generate()` / `_run_output_handler()` / `abort()` | 请求输出消费、后台输出处理和取消 |
| [`core_client.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py) | `AsyncMPClient` | 前端与 EngineCore 之间的异步多进程客户端 |
| [`scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py) | `Scheduler` | 本篇只追踪接口；调度算法留给专题 04 |
| [`abstract.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py) | `Executor` | 本篇只追踪 execute_model 接口；执行后端留给专题 06 |

## 附录 B：本篇范围边界

本篇刻意没有深入以下模块的内部算法，避免把 03 Engine Core 写成整套 V1 的重复总览：

- Scheduler 的 waiting/running 队列、token budget、抢占和 chunked prefill：专题 04。
- KV Cache Manager 的 block 分配、释放、block table 和 prefix caching：专题 05。
- Executor 的同步/异步执行实现、worker 派发和结果聚合：专题 06。
- GPU Worker 生命周期、设备初始化与模型加载：专题 07。
- GPU Model Runner 的 Tensor/Attention metadata 准备、CUDA Graph 和采样衔接：专题 08。

本篇的目标是让读者能够独立解释：**请求如何进入 EngineCore，EngineCore 如何持续驱动一次次 step，执行结果如何闭环更新 Scheduler，以及输出/取消/异常如何穿过 EngineCore 边界。**
