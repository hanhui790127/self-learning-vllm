# vLLM V1：从接收到一个用户 Prompt 到最终输出的完整执行流程

> **源码版本**：`hanhui790127/vllm-v0.35.0-study`
> **固定 Ref / Tag**：`v0.35.0-study`
> **源码仓库**：<https://github.com/hanhui790127/vllm-v0.35.0-study>
>
> 本文中的源码链接均固定到
> `v0.35.0-study`，避免切换分支或后续提交造成行号漂移。阅读时建议以链接打开的
> GitHub Blob
> 页面为准；如果本地检出的代码与网页显示不一致，应先确认检出的 tag /
> commit，不要混用不同版本的行号。

------------------------------------------------------------------------

## 1. 本章要解决的问题

本文以一次典型的 OpenAI Chat Completions 请求为主线，追踪一个用户 Prompt
从 HTTP 接入开始，经过请求解析、Chat Template 渲染、输入处理、Engine
Core 调度、KV Cache 管理、GPU 模型执行、Token 采样、输出处理和增量
Detokenization，最终转换成 HTTP JSON 或 SSE 流式响应的完整过程。

阅读完本章，应能回答以下问题：

1.  用户发来的 HTTP 请求首先进入哪个 Router 函数？
2.  Chat 请求如何转换为模型能够处理的 Token / EngineInput？
3.  `AsyncLLM`、`EngineCore`、`Scheduler` 分别承担什么职责？
4.  Scheduler 如何决定本轮执行哪些请求、每个请求计算多少 Token？
5.  KV Cache 的分配发生在什么阶段？
6.  `GPUModelRunner.execute_model()` 与 `sample_tokens()`
    为什么是两个不同阶段？
7.  模型生成的 Token ID 如何变成文本？
8.  vLLM 如何把每个请求的输出交还给 HTTP 层？
9.  Prefill 和 Decode 在调度循环中是什么关系？

本文聚焦普通 V1 Engine 的主路径。多模态、工具调用、Speculative
Decoding、Prefix Caching、Chunked Prefill、Pipeline Parallel、Data
Parallel
等路径会影响部分细节，但不改变本文所描述的核心模块职责。涉及这些变体时，不能将基础路径中的函数调用关系机械地套用到所有配置。

------------------------------------------------------------------------

## 2. 完整主流程图

下面的流程图以一次 Chat Completions
请求为例。它展示的是**逻辑主链路**，并非所有函数都在同一个线程中严格串行执行。特别是
Engine Core 的模型执行循环与 AsyncLLM 的输出处理任务存在并发关系。

![vLLM V1 从用户 Prompt 到最终 HTTP 响应的完整执行流程图](./vllm-v1-prompt-to-output-flow-v0.35.0-study.svg)

#### 图 2-1 的可复制文本版：Prompt 到 HTTP Response 主流程

以下内容与上方主流程图对应。函数名和源码文件路径均以固定版本 `v0.35.0-study` 为准；图中的箭头表示主要逻辑数据流，不代表所有函数都在同一线程中同步串行执行。

| 顺序 | 阶段 / 节点 | 函数或组件 | 所在源码文件 |
|---:|---|---|---|
| 1 | HTTP API Router | `create_chat_completion()` | `vllm/entrypoints/openai/chat_completion/api_router.py` |
| 2 | Chat Serving | `render_chat_request()`、`create_chat_completion()`、`_create_chat_completion()` | `vllm/entrypoints/openai/chat_completion/serving.py` |
| 3 | Online Renderer | `OnlineRenderer.render_chat()` | `vllm/renderers/online_renderer.py` |
| 4 | AsyncLLM 前端 | `AsyncLLM.generate()`、`AsyncLLM.add_request()`、`AsyncLLM._add_request()` | `vllm/v1/engine/async_llm.py` |
| 5 | 输入处理 | `InputProcessor.process_inputs()` / `process_inputs_async()` | `vllm/v1/engine/input_processor.py` |
| 6 | Engine Core 请求接入 | `EngineCore.add_request()` | `vllm/v1/engine/core.py` |
| 7 | Engine Core 主循环 | `EngineCoreProc.run_busy_loop()`、`_process_input_queue()`、`_handle_client_request()` | `vllm/v1/engine/core.py` |
| 8 | Scheduler | `Scheduler.add_request()`、`Scheduler.schedule()` | `vllm/v1/core/sched/scheduler.py` |
| 9 | KV Cache 分配 | `KVCacheManager.allocate_slots()`（由调度过程调用） | `vllm/v1/core/kv_cache_manager.py` |
| 10 | Engine Step | `EngineCore.step()` | `vllm/v1/engine/core.py` |
| 11 | GPU 模型执行 | `GPUModelRunner.execute_model()` | `vllm/v1/worker/gpu/model_runner.py` |
| 12 | Token 采样 | `GPUModelRunner.sample_tokens()`、`Sampler.__call__()` | `vllm/v1/worker/gpu/model_runner.py`；`vllm/v1/worker/gpu/sample/sampler.py` |
| 13 | 调度状态更新 | `Scheduler.update_from_output()` | `vllm/v1/core/sched/scheduler.py` |
| 14 | Engine Step 结果处理 | `_process_engine_step()` | `vllm/v1/engine/core.py` |
| 15 | 后台输出处理 | `AsyncLLM._run_output_handler()` | `vllm/v1/engine/async_llm.py` |
| 16 | 输出状态处理 | `OutputProcessor.process_outputs()` | `vllm/v1/engine/output_processor.py` |
| 17 | 增量 Detokenization | `BaseIncrementalDetokenizer.update()` / `get_next_output_text()` | `vllm/v1/engine/detokenizer.py` |
| 18 | 请求级输出队列 | `RequestOutputCollector` | `vllm/v1/engine/output_processor.py` |
| 19 | Chat 响应生成 | `chat_completion_stream_generator()` / `chat_completion_full_generator()` | `vllm/entrypoints/openai/chat_completion/serving.py` |
| 20 | HTTP 响应 | `StreamingResponse` / `JSONResponse`（响应构造位于 Router） | `vllm/entrypoints/openai/chat_completion/api_router.py` |

**主链路（可复制）**：

`HTTP Router` → `Chat Serving` → `OnlineRenderer` → `AsyncLLM` → `InputProcessor` → `EngineCore.add_request()` → `Engine Core 主循环` → `Scheduler.schedule()`（内部请求 `KVCacheManager.allocate_slots()`）→ `EngineCore.step()` → `GPUModelRunner.execute_model()` → `GPUModelRunner.sample_tokens()` / `Sampler.__call__()` → `Scheduler.update_from_output()` → `OutputProcessor / Detokenizer / RequestOutputCollector` → `Chat Serving Generator` → `StreamingResponse / JSONResponse`。

**循环与并发边界**：请求尚未完成时，Scheduler 会继续安排后续 Engine Step；`AsyncLLM._run_output_handler()` 在后台处理 Engine Core 已产生的输出，可以与后续调度和 GPU 执行重叠。


> 流程图采用独立 SVG 文件，部署时请将本 Markdown 文件与 SVG 文件放在同一目录。

### 2.1 详细双列执行流程图

下图在端到端主流程基础上，进一步展开 HTTP 请求提交、Engine Core 调度、
GPU 模型执行、Token 采样和异步输出处理。图中保留关键函数、功能节点及源码行号。
Engine Core 执行与 AsyncLLM 后台输出处理是并发协作关系，不应理解为单线程严格串行调用。

![vLLM V1 详细双列端到端执行流程图](./vllm-v1-detailed-end-to-end-execution.svg)

#### 图 2-2 的可复制文本版：详细双列端到端执行流程

| 步骤 | 执行节点 | 关键函数 | 所在源码文件 |
|---:|---|---|---|
| 01 | HTTP 路由接收请求 | `create_chat_completion()` | `vllm/entrypoints/openai/chat_completion/api_router.py` |
| 02 | Chat Serving 参数检查与渲染分发 | `OpenAIServingChat.create_chat_completion()`、`render_chat_request()` | `vllm/entrypoints/openai/chat_completion/serving.py` |
| 03 | Chat Template 与输入渲染 | `OnlineRenderer.render_chat()` | `vllm/renderers/online_renderer.py` |
| 04 | Serving 调用 Engine Client | `engine_client.generate()` 调用点 | `vllm/entrypoints/openai/chat_completion/serving.py` |
| 05 | AsyncLLM 异步生成接口 | `AsyncLLM.generate()` | `vllm/v1/engine/async_llm.py` |
| 06 | 输入处理与请求登记 | `AsyncLLM.add_request()`、`InputProcessor.process_inputs()` | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/input_processor.py` |
| 07 | 请求提交到 Engine Core | `AsyncLLM._add_request()` | `vllm/v1/engine/async_llm.py` |
| 08 | Engine Core 接收请求 | `EngineCore.add_request()` | `vllm/v1/engine/core.py` |
| 09 | Engine Core 主循环启动 | `EngineCoreProc.run_busy_loop()` | `vllm/v1/engine/core.py` |
| 10 | 处理客户端输入队列 | `_process_input_queue()` | `vllm/v1/engine/core.py` |
| 11 | 按请求类型分发 | `_handle_client_request()` | `vllm/v1/engine/core.py` |
| 12 | 加入 Scheduler 等待 / 运行集合 | `Scheduler.add_request()` | `vllm/v1/core/sched/scheduler.py` |
| 13 | 生成本轮调度计划并申请 KV | `Scheduler.schedule()` → `KVCacheManager.allocate_slots()` | `vllm/v1/core/sched/scheduler.py`；`vllm/v1/core/kv_cache_manager.py` |
| 14 | EngineCore 驱动本轮执行 | `EngineCore.step()` | `vllm/v1/engine/core.py` |
| 15 | GPU 输入与执行元数据准备 | `GPUModelRunner.execute_model()` | `vllm/v1/worker/gpu/model_runner.py` |
| 16 | Transformer 前向计算 | `GPUModelRunner.execute_model()` 内部 forward 分支 | `vllm/v1/worker/gpu/model_runner.py`（具体模型 forward 由模型实现及配置决定） |
| 17 | 采样并选择下一个 Token | `GPUModelRunner.sample_tokens()` → `Sampler.__call__()` | `vllm/v1/worker/gpu/model_runner.py`；`vllm/v1/worker/gpu/sample/sampler.py` |
| 18 | Scheduler 更新请求进度 | `Scheduler.update_from_output()` | `vllm/v1/core/sched/scheduler.py` |
| 19 | Engine Core 处理本轮结果 | `_process_engine_step()` | `vllm/v1/engine/core.py` |
| 20 | 后台输出处理与增量解码 | `AsyncLLM._run_output_handler()` → `OutputProcessor.process_outputs()` → `Detokenizer.update()` | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/output_processor.py`；`vllm/v1/engine/detokenizer.py` |
| 21 | 结果回到 Serving 并输出 HTTP | `AsyncLLM.generate()` → `chat_completion_stream_generator()` / `chat_completion_full_generator()` | `vllm/v1/engine/async_llm.py`；`vllm/entrypoints/openai/chat_completion/serving.py` |

**执行关系补充**：第 13 步的 KV Cache 分配属于 `Scheduler.schedule()` 调度过程内部；第 15、16 步由 GPU Model Runner 组织输入并执行模型；第 17 步是独立采样阶段。第 20 步的后台输出处理与 Engine Core 后续轮次可以并发。


> 此图为主流程图的详细展开，不替代后续章节的函数逐项说明和完整函数入口索引表。


### 2.2 按 21 个步骤展开的端到端执行过程

下面以一次典型 OpenAI Chat Completions 请求为主线，将图中的 21 个节点逐步展开。每一步不仅说明“调用了哪个函数”，还说明输入从哪里来、内部完成什么工作、产生什么结果，以及结果交给谁。

这里描述的是普通 V1 Engine 的逻辑主路径。步骤编号用于帮助理解数据流，不代表所有动作都在同一线程中同步串行执行。尤其要注意：Engine Core 的调度/模型执行循环，与 `AsyncLLM._run_output_handler()` 后台输出任务是并发协作关系；第 20 步处理某一轮输出时，Engine Core 可能已经开始下一轮调度。

![vLLM V1 21 步端到端执行流程图](./vllm-v1-21-step-execution-flow.svg)

#### 图 2-3 的可复制文本版：21 步端到端执行过程

| 步骤 | 图中节点 / 功能 | 函数或调用点 | 所在源码文件 |
|---:|---|---|---|
| 01 | HTTP 路由接收请求 | `create_chat_completion()` | `vllm/entrypoints/openai/chat_completion/api_router.py` |
| 02 | Chat Serving 入口、参数检查与渲染分发 | `OpenAIServingChat.create_chat_completion()` / `render_chat_request()` | `vllm/entrypoints/openai/chat_completion/serving.py` |
| 03 | Chat Template 与输入渲染 | `OnlineRenderer.render_chat()` | `vllm/renderers/online_renderer.py` |
| 04 | Serving 调用 Engine Client | `engine_client.generate()` 调用点 | `vllm/entrypoints/openai/chat_completion/serving.py` |
| 05 | AsyncLLM 异步生成接口 | `AsyncLLM.generate()` | `vllm/v1/engine/async_llm.py` |
| 06 | 输入处理与请求登记 | `AsyncLLM.add_request()` / `InputProcessor.process_inputs()` | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/input_processor.py` |
| 07 | 请求提交到 Engine Core | `AsyncLLM._add_request()` | `vllm/v1/engine/async_llm.py` |
| 08 | Engine Core 接收请求 | `EngineCore.add_request()` | `vllm/v1/engine/core.py` |
| 09 | Engine Core 主循环启动 | `EngineCoreProc.run_busy_loop()` | `vllm/v1/engine/core.py` |
| 10 | 处理客户端输入队列 | `_process_input_queue()` | `vllm/v1/engine/core.py` |
| 11 | 按请求类型分发 | `_handle_client_request()` | `vllm/v1/engine/core.py` |
| 12 | 加入 Scheduler 等待 / 运行集合 | `Scheduler.add_request()` | `vllm/v1/core/sched/scheduler.py` |
| 13 | 生成本轮调度计划并申请 KV | `Scheduler.schedule()` → `KVCacheManager.allocate_slots()` | `vllm/v1/core/sched/scheduler.py`；`vllm/v1/core/kv_cache_manager.py` |
| 14 | EngineCore 驱动本轮执行 | `EngineCore.step()` | `vllm/v1/engine/core.py` |
| 15 | GPU 输入与执行元数据准备 | `GPUModelRunner.execute_model()` | `vllm/v1/worker/gpu/model_runner.py` |
| 16 | Transformer 前向计算 | `GPUModelRunner.execute_model()` 内部 forward 分支 | `vllm/v1/worker/gpu/model_runner.py` |
| 17 | 采样并选择下一个 Token | `GPUModelRunner.sample_tokens()` → `Sampler.__call__()` | `vllm/v1/worker/gpu/model_runner.py`；`vllm/v1/worker/gpu/sample/sampler.py` |
| 18 | Scheduler 更新请求进度 | `Scheduler.update_from_output()` | `vllm/v1/core/sched/scheduler.py` |
| 19 | Engine Core 处理本轮结果 | `_process_engine_step()` | `vllm/v1/engine/core.py` |
| 20 | 后台输出处理与增量解码 | `AsyncLLM._run_output_handler()` → `OutputProcessor.process_outputs()` → `Detokenizer.update()` | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/output_processor.py`；`vllm/v1/engine/detokenizer.py` |
| 21 | 结果回到 Serving 并输出 HTTP | `AsyncLLM.generate()` → `chat_completion_stream_generator()` / `chat_completion_full_generator()` | `vllm/v1/engine/async_llm.py`；`vllm/entrypoints/openai/chat_completion/serving.py` |

**请求未结束时的执行循环**：`Scheduler.schedule()` → `EngineCore.step()` → `GPUModelRunner.execute_model()` → `GPUModelRunner.sample_tokens()` → `Scheduler.update_from_output()`。如果请求尚未达到停止条件，后续调度轮次会继续处理它；如果请求已经完成，则进入完成状态和输出交付路径。

**并发提示**：Engine Core 继续调度 / 执行时，`AsyncLLM._run_output_handler()` 可以并行消费先前已经产生的输出。不要把 21 个步骤理解成单线程、单协程、严格一进一出的同步调用栈。

---

#### 步骤 01：HTTP 路由接收请求

**核心入口**：`create_chat_completion()`  
**源码文件**：`vllm/entrypoints/openai/chat_completion/api_router.py`  
**源码位置**：[L39–L79](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39)

**这一层解决的问题：把网络请求接入 vLLM 的 OpenAI 兼容服务。**

1. 客户端向 `/v1/chat/completions` 发送 HTTP POST 请求，请求体通常包含 `model`、`messages`、`stream`、`temperature`、`max_tokens` 等字段。HTTP 层首先完成路由匹配，并把解析后的请求对象交给 `create_chat_completion()`。
2. Router 本身不是模型推理组件。它不负责套用 Chat Template、不负责 Tokenization，也不直接访问 GPU。它的职责是把 HTTP 层与 Chat Serving 层连接起来，避免将协议适配逻辑混入 Engine Core。
3. Router 调用 Chat Serving 的请求处理方法，并等待其返回结果。Serving 返回的可能是普通完成结果，也可能是一个异步迭代器形式的流式结果。
4. Router 根据结果类型构造 HTTP 响应：流式场景使用 `StreamingResponse`，普通场景使用 `JSONResponse`。因此，Router 是 HTTP 协议响应的入口和出口，但真正的生成工作在后续模块完成。

**本步骤的输入 / 输出**：输入是 HTTP 请求及解析后的 Chat Completion 请求对象；输出是交给 Serving 的处理结果，最终由 Router 封装为 HTTP Response。

**阅读重点**：区分“HTTP 路由”与“推理执行”。看到 `create_chat_completion()` 时，应沿着它调用的 Serving 方法继续阅读，而不是认为该函数本身已经开始模型计算。

---

#### 步骤 02：Chat Serving 入口、参数检查与渲染分发

**核心入口**：`OpenAIServingChat.create_chat_completion()` / `render_chat_request()`  
**源码文件**：`vllm/entrypoints/openai/chat_completion/serving.py`  
**源码位置**：[create_chat_completion L271–L294；render_chat_request L251–L270](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L251)

**这一层解决的问题：理解 OpenAI Chat 请求，并决定如何把它转换成模型输入。**

1. `OpenAIServingChat.create_chat_completion()` 是 Chat Serving 的请求入口。它接收 Router 传入的请求对象，并围绕请求参数、消息列表和服务配置开展后续处理。
2. Serving 需要检查请求是否满足当前服务支持的约束，例如消息结构是否合理、模型标识是否可用、采样参数是否有效，以及请求是否要求流式输出。参数校验失败时，应在进入模型执行之前返回相应错误，而不是把非法数据继续传给 Scheduler。
3. Chat 请求中的 `messages` 是带有角色和内容结构的消息序列，并不是模型可以直接执行的 Tensor。Serving 通过 `render_chat_request()` 把“请求处理”与“输入渲染”衔接起来。
4. 渲染阶段会根据请求内容和模型能力选择合适的 Renderer 路径。对于典型文本 Chat 请求，下一步进入 `OnlineRenderer.render_chat()`；涉及图像、音频或其他多模态内容时，还可能触发相应的模态数据处理分支。
5. Serving 还会准备后续生成所需的采样参数和请求上下文。需要注意，参数对象的准备不等于已经选出了 Token；真正的 Token 选择发生在模型前向之后的采样阶段。

**本步骤的输入 / 输出**：输入是 OpenAI Chat 请求对象及服务配置；输出是经过校验、准备进入渲染流程的消息与请求参数。

**阅读重点**：`create_chat_completion()` 负责组织 Chat 请求处理；`render_chat_request()` 负责请求渲染的衔接。不要把两者与底层 `AsyncLLM.generate()` 混为一个层次。

---

#### 步骤 03：Chat Template 与输入渲染

**核心入口**：`OnlineRenderer.render_chat()`  
**源码文件**：`vllm/renderers/online_renderer.py`  
**源码位置**：[L237–L332](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py#L237)

**这一层解决的问题：把结构化对话变成模型训练 / 推理时所使用的输入表示。**

1. 用户提交的消息通常是 `[{role: "system", content: ...}, {role: "user", content: ...}]` 这样的结构。模型并不直接理解 Python 字典中的 `role` 字段，需要按照模型约定的 Chat Template 把多轮消息序列化为模型对应的提示词格式。
2. Renderer 根据模型的 tokenizer / renderer 配置应用 Chat Template，组织角色边界、消息分隔符、assistant 起始位置以及必要的控制标记。不同模型的模板可能不同，因此不能假设所有模型都使用同一种固定字符串格式。
3. 对文本内容，渲染流程会准备后续 Tokenization 所需的文本或 Token 输入表示；对工具调用消息，需要保留工具调用相关结构；对多模态消息，则需要根据模态类型处理文本片段与非文本数据之间的对应关系。
4. 渲染完成后，形成 Engine 能够接收的输入对象（本文统称 EngineInput）。其中可能包含 Token IDs、相关多模态数据及输入元信息，而不再只是原始 HTTP JSON。
5. 在本文的典型 Chat 路径中，Renderer 已经完成 Chat 渲染，因此后续 `AsyncLLM.add_request()` 通常接收的是渲染后的 EngineInput。原始 Prompt 直通引擎的其他调用方式可能走不同的输入处理分支。

**本步骤的输入 / 输出**：输入是带角色的 Chat messages；输出是模型 / Engine 可消费的渲染后输入表示。

**阅读重点**：Renderer 是协议消息与模型输入之间的适配层。Chat Template 决定“消息如何拼接成模型上下文”，Tokenizer 决定“文本如何映射为 Token ID”；二者相关但不是同一个概念。

---

#### 步骤 04：Serving 调用 Engine Client

**核心入口**：`engine_client.generate()` 调用点  
**源码文件**：`vllm/entrypoints/openai/chat_completion/serving.py`  
**源码位置**：[L382–L410](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L382)

**这一层解决的问题：把 API 层准备好的模型输入交给统一的引擎客户端接口。**

1. Renderer 返回 EngineInput 后，Serving 将其与采样参数、请求 ID 以及请求级附加信息组合起来，形成一次生成调用所需的参数集合。
2. Serving 通过 `engine_client.generate()` 发起生成请求。这里的 `engine_client` 是 Serving 与底层引擎之间的抽象接口；Serving 不需要直接了解 Engine Core 内部的 Scheduler 队列或 GPU Worker 细节。
3. 这次调用把控制权从 API / Serving 层交给引擎前端。对于异步引擎，调用方获得的是可异步消费的生成结果，而不是必须阻塞等待完整文本的同步返回值。
4. 请求 ID 是后续关联状态的关键。一个服务进程可能同时处理多个请求，Engine Core 的执行结果和后台输出处理必须能够根据请求标识找到对应请求状态。
5. 采样参数在这里随请求向下传递，但它们不会在此刻直接作用于 GPU。参数会在后续模型执行和采样阶段参与 logits 处理与 Token 选择。

**本步骤的输入 / 输出**：输入是渲染后的 EngineInput、采样参数和请求标识；输出是引擎客户端提供的异步生成结果接口 / 迭代器。

**阅读重点**：这是 Serving 与 Engine Client 的边界。沿调用关系继续追踪时，应进入 `AsyncLLM.generate()`，不要从 Serving 直接跳到 Scheduler，忽略中间的异步前端。

---

#### 步骤 05：AsyncLLM 异步生成接口

**核心入口**：`AsyncLLM.generate()`  
**源码文件**：`vllm/v1/engine/async_llm.py`  
**源码位置**：[L702–L772](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702)

**这一层解决的问题：为上层提供异步、逐步消费生成结果的接口。**

1. `AsyncLLM.generate()` 是异步生成接口。它允许调用方通过 `async for` 等方式逐步取得输出，而不是必须等到整个请求结束后才一次性获得最终文本。
2. 生成接口会把输入、采样参数和请求标识交给内部请求登记逻辑，并建立调用方与请求输出之间的关联。具体请求进入 Engine Core 的工作由后续 `add_request()` / `_add_request()` 路径完成。
3. 异步生成器的语义需要特别理解：调用方开始迭代后，协程会在需要结果时挂起等待；当后台输出处理任务把某个增量结果放入请求级 collector 后，等待中的生成协程便可以继续执行并 yield 结果。
4. 这意味着“提交请求”和“消费请求输出”是两个不同时间点。请求提交后，GPU 可能还在执行；输出产生后，生成器再把结果逐步交给 Serving。
5. AsyncLLM 还承担前端请求状态与后台输出处理之间的协调工作。它不是 GPU Worker，也不直接执行 Transformer，而是管理异步请求生命周期的前端组件。

**本步骤的输入 / 输出**：输入是请求输入、采样参数和请求 ID；输出是供 Serving 异步迭代的 RequestOutput 序列。

**阅读重点**：区分 `async def` 普通协程与异步生成器。`generate()` 的价值不只是“异步调用”，还在于能够随着生成进度持续 yield 增量结果。

---

#### 步骤 06：输入处理与请求登记

**核心入口**：`AsyncLLM.add_request()` / `InputProcessor.process_inputs()`  
**源码文件**：`vllm/v1/engine/async_llm.py`；`vllm/v1/engine/input_processor.py`  
**源码位置**：[AsyncLLM.add_request L396–L552](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396)

**这一层解决的问题：将上层输入规范化为 Engine Core 所需的内部请求数据。**

1. `AsyncLLM.add_request()` 接收请求输入、采样参数和请求 ID。它首先需要判断传入的是已经渲染的 EngineInput，还是仍需要进一步处理的原始 Prompt。
2. 对本文的典型 Chat 路径，`OnlineRenderer.render_chat()` 已经完成消息渲染，输入通常以 EngineInput 形式到达，因此会进入 `InputProcessor.process_inputs()` 的同步处理路径。
3. 对尚未完成输入处理的原始 Prompt，可能需要使用 `process_inputs_async()`。这条路径可能涉及异步 Tokenization 或其他输入准备；不要把它与已渲染 Chat 输入的常见路径混为一谈。
4. InputProcessor 的工作是检查并规范化输入结构，准备内部请求所需的数据和元信息，例如输入 Token、Prompt 相关信息以及请求处理需要的配置。它不负责调度 GPU，也不决定本轮计算多少 Token。
5. 输入处理完成后，AsyncLLM 还需要准备请求级状态，使后续 Engine Core 输出能够映射回该请求。请求 ID 是 Engine Core 与输出侧状态关联的重要键。

**本步骤的输入 / 输出**：输入是原始 Prompt 或 Renderer 产生的 EngineInput；输出是经过规范化的内部请求输入及后续登记所需状态。

**阅读重点**：`InputProcessor` 解决“输入如何变成引擎内部可用的数据结构”；`Scheduler` 解决“这些请求何时、以多少 Token 参与执行”。二者职责不同。

---

#### 步骤 07：请求提交到 Engine Core

**核心入口**：`AsyncLLM._add_request()`  
**源码文件**：`vllm/v1/engine/async_llm.py`  
**源码位置**：[L553–L572](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553)

**这一层解决的问题：把已准备好的请求正式提交给 Engine Core，并维护前端请求关联状态。**

1. 输入处理完成后，AsyncLLM 将请求信息组织为 Engine Core 使用的请求对象（EngineCoreRequest 或对应内部消息结构），其中携带请求 ID、Prompt Token 信息、采样参数及请求元数据。
2. `_add_request()` 负责把请求提交到 Engine Core 通信 / 请求入口。具体传递方式取决于当前 Engine Client 与 Engine Core 的部署形态，但逻辑上都是把前端请求交给后端执行引擎。
3. 在提交后，前端还需要保留请求级状态，以便输出处理任务拿到 Engine Core 的结果时，可以根据 request_id 找到对应调用方及输出 collector。
4. 因此，这一步同时建立了两条关联：一条是请求向下进入 Engine Core 的执行路径；另一条是未来结果向上返回 AsyncLLM 的输出路径。
5. 如果请求被取消或客户端断开，前端也需要通过相应的请求控制消息通知引擎侧终止或清理相关状态。这里的取消控制与正常生成数据流不同。

**本步骤的输入 / 输出**：输入是规范化后的请求及前端状态；输出是提交给 Engine Core 的请求消息，并建立请求 ID 到前端输出状态的映射。

**阅读重点**：`_add_request()` 是 AsyncLLM 前端与 Engine Core 后端的衔接点。请求“已经提交”不代表请求“已经被 Scheduler 选中”，二者之间还存在队列和调度过程。

---

#### 步骤 08：Engine Core 接收请求

**核心入口**：`EngineCore.add_request()`  
**源码文件**：`vllm/v1/engine/core.py`  
**源码位置**：[L520–L560](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520)

**这一层解决的问题：把前端请求转换 / 登记为 Engine Core 管理的内部 Request。**

1. Engine Core 接收 AsyncLLM 提交的请求数据，并根据内部请求结构创建或登记相应的 Request 对象。该对象承载请求输入、Token 进度、采样配置和后续执行所需的状态。
2. Engine Core 是调度与执行的协调层。它把请求接入 Scheduler 管理，而不是在 `add_request()` 中立即运行模型前向。
3. 请求登记时需要保持 request_id 等标识一致，使得后续 Scheduler 输出、Model Runner 输出和 AsyncLLM 输出处理可以把数据归属到正确请求。
4. 新请求被 Scheduler 接收后，通常先处于等待 / 可调度状态。是否马上进入本轮执行，取决于 Scheduler 的预算、资源和调度策略。
5. 当请求进入 Engine Core 后，接下来由主循环不断处理客户端消息并推进 Engine Step。请求接入和请求执行因此是两个明确的阶段。

**本步骤的输入 / 输出**：输入是前端提交的 EngineCoreRequest；输出是 Engine Core / Scheduler 可管理的内部 Request 状态。

**阅读重点**：不要把 `EngineCore.add_request()` 理解成一次 GPU 调用。它完成的是请求接入和内部状态登记。

---

#### 步骤 09：Engine Core 主循环启动

**核心入口**：`EngineCoreProc.run_busy_loop()`  
**源码文件**：`vllm/v1/engine/core.py`  
**源码位置**：[L1708–L1718](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708)

**这一层解决的问题：持续驱动 Engine Core 处理请求、调度和执行。**

1. Engine Core 主循环负责让引擎持续向前运行。它需要处理客户端输入消息，并在合适的时机推进 Engine Step，使 Scheduler 和模型执行器能够不断处理活跃请求。
2. `run_busy_loop()` 是主循环驱动入口。它并不等同于 Transformer forward，也不意味着函数内部直接包含每一层 Attention / MLP 的计算代码。
3. 主循环需要协调“新请求到达”和“已有请求继续生成”两类工作：一方面从输入队列获取 ADD / ABORT 等消息，另一方面在有待执行请求时推进调度执行。
4. 当一个请求只生成了部分 Token 时，主循环不会因此退出；请求仍可能留在 Scheduler 的运行集合中，等待后续轮次继续计算。
5. Engine Core 的主循环与 AsyncLLM 的输出处理任务属于不同职责。主循环推动模型侧进展，输出后台任务消费已产生的结果；两者通过 Engine Core 输出通道和请求状态进行衔接。

**本步骤的输入 / 输出**：输入是客户端请求消息及当前引擎状态；输出是持续推进的请求处理、Engine Step 和结果事件。

**阅读重点**：把它看作推理引擎的控制循环，而不是某个模型算子的调用栈。

---

#### 步骤 10：处理客户端输入队列

**核心入口**：`_process_input_queue()`  
**源码文件**：`vllm/v1/engine/core.py`  
**源码位置**：[L1731–L1750](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731)

**这一层解决的问题：把异步到达的客户端消息从队列中取出，交给 Engine Core 内部处理。**

1. AsyncLLM 提交请求后，Engine Core 需要从输入队列或对应消息通道读取客户端消息。队列将请求生产者与 Engine Core 消费者解耦，避免 HTTP 请求处理协程直接控制后端调度线程。
2. `_process_input_queue()` 负责处理队列中的待处理消息，并把取出的消息交给后续分发函数。它是客户端请求进入 Engine Core 主循环的重要入口。
3. 队列消息不一定只有“新增请求”。运行期间还可能出现取消请求、控制消息或其他需要 Engine Core 响应的事件。
4. 将队列读取与消息分发分开，可以让 Engine Core 主循环统一处理不同类型的客户端事件，而具体业务动作由 `_handle_client_request()` 执行。
5. 如果当前没有新消息，主循环仍需要根据已有活跃请求继续推进执行；因此输入队列处理不是唯一的工作来源。

**本步骤的输入 / 输出**：输入是客户端消息队列中的消息；输出是待分发的具体消息对象。

**阅读重点**：队列解决跨协程 / 跨组件消息传递问题。不要将“从队列取到请求”误认为“请求已经完成 Scheduler 调度”。

---

#### 步骤 11：按请求类型分发

**核心入口**：`_handle_client_request()`  
**源码文件**：`vllm/v1/engine/core.py`  
**源码位置**：[L1870–L1885](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1870)

**这一层解决的问题：根据消息类型选择相应的 Engine Core 操作。**

1. `_handle_client_request()` 接收从输入队列取出的客户端消息，判断消息类型，并将它路由到对应处理逻辑。
2. 对 ADD 类消息，Engine Core 需要把新请求交给请求接入 / Scheduler 管理逻辑，使其成为后续可调度的 Request。
3. 对 ABORT 类消息，则需要识别被取消的请求，并触发相应的终止或清理流程，避免继续为已取消请求消耗调度和计算资源。
4. 消息分发层的存在，使 Engine Core 不必把新增请求、请求取消等不同业务处理混在一个函数中，也便于以后扩展其他控制消息类型。
5. 分发完成后，真正的请求状态变化由相应处理函数和 Scheduler 完成；`_handle_client_request()` 本身不是模型执行函数。

**本步骤的输入 / 输出**：输入是带类型标识的客户端消息；输出是对应的请求接入、取消或其他控制操作。

**阅读重点**：ADD 与 ABORT 是理解请求生命周期的两个重要方向：一个使请求进入执行系统，另一个使请求退出或清理执行系统。

---

#### 步骤 12：加入 Scheduler 等待 / 运行集合

**核心入口**：`Scheduler.add_request()`  
**源码文件**：`vllm/v1/core/sched/scheduler.py`  
**源码位置**：[L2971–L3005](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2971)

**这一层解决的问题：让 Scheduler 开始跟踪请求，并把它纳入后续批处理决策。**

1. Scheduler 接收 Engine Core 登记的 Request，并将其纳入自己的请求管理结构。此时请求拥有可被调度器追踪的状态，但不代表它一定在当前这一轮马上执行。
2. Scheduler 需要掌握请求的 Prompt Token、已计算 Token 数量、生成进度、采样相关信息和请求状态，以便后续判断还剩多少 Token 需要计算。
3. 对新请求而言，Prompt 部分通常尚未完成计算。Scheduler 会把它放入等待或待调度管理路径；当资源和预算允许时，再将其纳入本轮调度计划。
4. 对已经运行过的请求，Scheduler 还需要持续维护其运行状态和剩余工作量。多个请求可以处于不同阶段：有的正在处理 Prompt，有的已经进入逐 Token Decode，有的可能等待资源。
5. Scheduler 的职责是决定批次组成和计算进度，而不是执行 Tensor 运算。真正的模型计算稍后由 GPU Worker / Model Runner 完成。

**本步骤的输入 / 输出**：输入是 Engine Core 创建的 Request；输出是 Scheduler 内部可管理、等待被调度的请求状态。

**阅读重点**：`add_request()` 是请求进入 Scheduler 的登记动作；`schedule()` 才是每一轮真正决定“本轮执行谁、执行多少 Token”的核心决策入口。

---

#### 步骤 13：生成本轮调度计划并申请 KV

**核心入口**：`Scheduler.schedule()` → `KVCacheManager.allocate_slots()`  
**源码文件**：`vllm/v1/core/sched/scheduler.py`；`vllm/v1/core/kv_cache_manager.py`  
**源码位置**：[Scheduler.schedule L693–L850](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L693)

**这一层解决的问题：在有限 Token 计算预算和 KV Cache 资源下，决定本轮批次。**

1. 每轮调度开始时，Scheduler 检查等待请求和运行中请求的状态，估算每个请求当前还需要计算多少 Token，并结合本轮允许使用的 Token budget 形成候选调度计划。
2. 调度并不是简单地“取队列头部的一个请求”。Scheduler 需要综合请求优先级、当前已计算进度、剩余 Prompt / Decode 工作量、批次 Token 预算以及 KV Cache 可用空间等条件。
3. 对 Prefill 请求，待计算 Token 可能是一段 Prompt Token；对 Decode 请求，通常需要继续处理当前生成进度所对应的下一步计算。不同请求可以在同一调度循环中处于不同进度，调度器并不存在一个必须先把所有 Prefill 全部完成、再统一切换到 Decode 的简单两阶段主循环。
4. 在决定本轮 Token 数量时，Scheduler 会通过 KV Cache 管理组件申请本轮所需的缓存 Slot / Block。`KVCacheManager.allocate_slots()` 是调度过程中的资源申请动作：如果空间不足，调度器可能需要调整本轮安排，不能把它画成 `schedule()` 返回后才发生的独立串行阶段。
5. Prefix Caching、Chunked Prefill、请求抢占或其他配置会影响实际分配策略和本轮计划。理解基础路径时，应先掌握“调度器计算工作量 + 缓存管理器分配资源”的职责关系，再阅读具体配置分支。
6. 调度完成后，Scheduler 形成 SchedulerOutput 等本轮执行描述，其中包含本轮请求及 Token 计算安排，以及 Worker 执行所需的调度元信息。

**本步骤的输入 / 输出**：输入是 Scheduler 当前维护的等待 / 运行请求状态及资源状态；输出是本轮 SchedulerOutput 和相应 KV Cache 分配结果。

**阅读重点**：KV Cache 分配是 `Scheduler.schedule()` 内部调度决策的一部分。Scheduler 决定“做什么”，KVCacheManager 管理“缓存空间如何分配”；两者协作但职责不同。

---

#### 步骤 14：EngineCore 驱动本轮执行

**核心入口**：`EngineCore.step()`  
**源码文件**：`vllm/v1/engine/core.py`  
**源码位置**：[L656–L700](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656)

**这一层解决的问题：把 Scheduler 的计划交给模型执行器，并协调执行完成后的采样和状态更新。**

1. `EngineCore.step()` 是一次 Engine Step 的协调入口。它首先通过 Scheduler 获取本轮调度输出，得到本轮要执行的请求、Token 数量和相关元数据。
2. Engine Core 将调度结果传递给 Executor / Worker，调用模型执行接口发起计算。在该版本基础路径中，模型执行可以通过 `execute_model(..., non_block=True)` 发起，意味着调用方与底层执行之间存在异步 / 非阻塞协作，而不是把整个 GPU 计算简单看成普通 Python 函数立即同步返回。
3. Engine Core 需要等待或获取模型执行结果就绪，并处理执行过程所需的约束信息，例如 Grammar 等采样约束相关状态。具体等待方式与执行器配置有关。
4. 在基础 Engine Core 路径中，模型前向结果就绪后，Engine Core 再进入 `sample_tokens()` 阶段。模型执行与采样是两个清晰的阶段，不应把采样误写成 `execute_model()` 内部必然同步完成的动作。
5. 采样结果形成 ModelRunnerOutput 等执行结果后，Engine Core 将其交给 Scheduler 更新请求状态。这样一次 Engine Step 才完成从“制定计划”到“执行模型”再到“更新进度”的闭环。

**本步骤的输入 / 输出**：输入是 SchedulerOutput；输出是本轮模型执行和采样结果，以及更新后的 Scheduler 请求状态。

**阅读重点**：`EngineCore.step()` 是控制面 / 编排层；`GPUModelRunner.execute_model()` 是 Worker 侧模型执行入口；`sample_tokens()` 是后续采样入口。三者不要混成一个函数。

---

#### 步骤 15：GPU 输入与执行元数据准备

**核心入口**：`GPUModelRunner.execute_model()`  
**源码文件**：`vllm/v1/worker/gpu/model_runner.py`  
**源码位置**：[Input prep L1734–L2025](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1734)

**这一层解决的问题：把调度计划转换成 GPU 模型实际需要的输入张量和执行元数据。**

1. GPUModelRunner 接收 SchedulerOutput，依据本轮请求和 Token 安排更新内部批次状态。它需要知道哪些请求参与本轮、每个请求本轮处理哪些 Token，以及这些 Token 在各自序列中的位置。
2. 输入准备会组织 Token IDs、position IDs 或等价的位置表示，并准备本轮批次的长度、偏移和请求映射信息。模型前向需要这些数据才能正确区分不同请求的 Token 序列。
3. 对使用 KV Cache 的 Attention 路径，Runner 还需要准备请求 Token 与 KV Cache Slot / Block 之间的映射信息，例如 slot mapping / block table 等相关元数据。它们告诉 Attention 实现应从哪里读取历史 K/V，以及新计算出的 K/V 应写入何处。
4. Runner 需要构造 Attention Metadata。不同 Attention Backend 可能需要不同形式的序列长度、块表、上下文长度、Query / KV 分段等信息，因此 Metadata 的具体布局会受到模型、后端和执行模式影响。
5. 输入准备还需要考虑本轮批次形态、张量布局、设备位置和可能的图捕获执行要求。其目的，是让后续模型前向能够以批处理方式执行，而不是逐个请求由 Python 单独驱动。
6. 这一阶段主要是准备数据与元信息，并不等同于已经完成 Transformer 的全部计算。真正的模型前向位于后续执行分支。

**本步骤的输入 / 输出**：输入是 SchedulerOutput、请求状态及 KV Cache 映射信息；输出是模型输入张量、Attention Metadata 和本轮执行所需的批次上下文。

**阅读重点**：把这一阶段理解为“调度描述 → GPU 可执行输入”的转换。`slot mapping`、`block table` 和 Attention Metadata 是连接 Scheduler / KV Cache 与 Attention Kernel 的关键桥梁。

---

#### 步骤 16：Transformer 前向计算

**核心入口**：`GPUModelRunner.execute_model()` 内部 forward 分支  
**源码文件**：`vllm/v1/worker/gpu/model_runner.py`  
**源码位置**：[L2027–L2075](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2027)

**这一层解决的问题：根据本轮 Token 和缓存状态，执行模型的神经网络计算。**

1. 输入和 Metadata 准备完成后，GPUModelRunner 根据当前执行配置选择模型运行路径，并调用模型的 forward 逻辑。此处才进入 Transformer 模型的实际计算阶段。
2. 对典型 Decoder-only Transformer，模型前向通常包括 Embedding / 输入表示、多个 Transformer Layer，以及最终输出层等逻辑。每层内部可能包含 Attention、Residual、Norm、MLP 等计算，但具体模块组织取决于模型架构。
3. Attention 计算会结合当前 Query、历史 KV Cache 和本轮 Attention Metadata。Prefill 时可能一次处理多个 Prompt Token；Decode 时通常处理每个活跃序列当前要计算的少量新 Token。两种工作负载在张量形状和计算特征上不同，但可以由统一的调度 / 模型执行体系组织。
4. Linear、Attention、Norm、MLP 等高层模块最终可能调用 PyTorch 算子、vLLM 自定义算子、第三方 Kernel 或 CUDA Kernel。具体落到哪个 Kernel，取决于模型、数据类型、Attention Backend、硬件、编译和运行配置。
5. 该版本代码中的执行路径可能包括 Full Graph、Piecewise Graph 和 Eager 等方式。Full Graph / Piecewise Graph 代表不同的图执行组织方式；Eager 路径则直接调用模型前向。它们是执行方式的差异，不意味着 Transformer 数学结构发生改变。
6. 前向计算产生后续采样需要的模型结果，例如 hidden states 或 logits 相关结果。`execute_model()` 的主要职责是完成模型执行并返回后续阶段需要的数据，而不是代替 Engine Core 完成整个请求的文本输出。

**本步骤的输入 / 输出**：输入是 Token 张量、位置 / 序列信息、KV Cache 与 Attention Metadata；输出是模型前向结果，供采样阶段选择下一个 Token。

**阅读重点**：不要把 Attention、Linear、MLP 与 CUDA Kernel 画成所有模型都固定一致的一条 Python 调用链。应从 `execute_model()` 确认模型执行分支，再根据具体模型与 Backend 继续向下追踪。

---

#### 步骤 17：采样并选择下一个 Token

**核心入口**：`GPUModelRunner.sample_tokens()` → `Sampler.__call__()`  
**源码文件**：`vllm/v1/worker/gpu/model_runner.py`；`vllm/v1/worker/gpu/sample/sampler.py`  
**源码位置**：[sample_tokens L2127–L2195](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2127)

**这一层解决的问题：把模型输出分布转换成实际选中的 Token ID。**

1. Transformer 前向得到模型输出后，还需要决定下一步输出哪个 Token。模型输出通常表现为词表维度上的 logits 或采样所需的等价结果；logits 表示模型对候选 Token 的未归一化打分。
2. `GPUModelRunner.sample_tokens()` 负责组织本轮采样输入，并调用采样组件。它承接模型执行结果与请求采样参数，使每个请求能够按照自己的生成策略选择 Token。
3. `Sampler.__call__()` 是采样器的调用入口。采样过程可能先应用 logits processors 或其他约束，再根据温度、Top-k、Top-p 等策略调整候选分布，最后执行相应的 Token 选择。
4. Temperature 控制分布的平滑程度；Top-k 限制候选集合大小；Top-p 根据累计概率截取候选集合。不同参数组合会改变最终 Token 分布。若使用贪心解码，则选择策略与随机采样不同。
5. Grammar / Structured Output 等约束会进一步限制可选 Token，使输出满足指定语法或结构要求。约束处理需要与请求级状态配合，不能简单理解为对最终文本做字符串校验。
6. 采样结果是 Token ID，而不是已经完成的自然语言文本。Token ID 后续会进入 Scheduler 状态更新和 OutputProcessor / Detokenizer 流程。

**本步骤的输入 / 输出**：输入是模型输出、请求采样参数和可选约束状态；输出是本轮生成的 Token ID 及相关采样结果。

**阅读重点**：本版本应追踪 `Sampler.__call__()`，不要误写成 `Sampler.forward()`。同时要区分模型“计算 logits”与采样器“从分布中选 Token”这两个不同动作。

---

#### 步骤 18：Scheduler 更新请求进度

**核心入口**：`Scheduler.update_from_output()`  
**源码文件**：`vllm/v1/core/sched/scheduler.py`  
**源码位置**：[L2226–L2310](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2226)

**这一层解决的问题：把本轮模型执行和采样结果反馈给调度器，更新请求生命周期状态。**

1. Engine Core 将本轮 ModelRunnerOutput 交给 Scheduler。Scheduler 根据输出中的请求标识和 Token 结果，找到对应 Request，并更新请求内部状态。
2. Scheduler 需要更新本轮已经计算的 Token 数量、生成 Token 进度以及与本轮执行相关的状态信息。Prompt 计算进度和生成进度需要正确区分，因为它们影响下一轮需要计算的 Token 范围。
3. Scheduler 根据停止条件和请求状态判断请求是否已经完成。完成条件可能涉及最大生成 Token 数、停止 Token、其他停止规则或请求被取消等情况；具体判定受请求参数和执行路径影响。
4. 对尚未完成的请求，Scheduler 保留其运行状态，使其能够进入下一轮 `schedule()`。因此，Decode 阶段通常体现为多轮“调度—前向—采样—状态更新”的循环。
5. 对已经完成的请求，Scheduler 更新其完成状态，并为后续完成事件、资源释放或输出交付提供状态依据。KV Cache 的生命周期管理也需要与请求完成 / 取消等状态变化协调。
6. 调度器更新并不等于文本已经交给 HTTP 客户端。它更新的是引擎内部执行状态；对外输出还要经过 Engine Core 结果处理、AsyncLLM 输出后台任务和 Detokenizer 等步骤。

**本步骤的输入 / 输出**：输入是 ModelRunnerOutput；输出是更新后的 Request 状态、下一轮调度所需信息，以及完成请求相关状态。

**阅读重点**：Scheduler 不仅在请求开始时参与一次调度，而是在整个生成生命周期中持续维护进度。它决定请求是否继续参与后续轮次。

---

#### 步骤 19：Engine Core 处理本轮结果

**核心入口**：`_process_engine_step()`  
**源码文件**：`vllm/v1/engine/core.py`  
**源码位置**：[L1769–L1779](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769)

**这一层解决的问题：在 Engine Core 主循环中处理 Engine Step 产生的结果和事件。**

1. 一次 Engine Step 完成后，Engine Core 主循环还需要处理本轮执行结果及其伴随的输出 / 事件信息。`_process_engine_step()` 位于主循环结果处理路径中，承担的是引擎控制与结果推进职责。
2. 该函数不负责执行 Transformer forward，也不是 Token 采样器。模型前向由 GPUModelRunner 完成，Token 选择由采样阶段完成，Scheduler 状态更新也有独立入口。
3. Engine Core 需要把本轮结果推进到可被上层输出通道消费的状态，并处理与执行循环相关的事件或状态变化。
4. 当请求仍未完成时，Engine Core 可以继续驱动后续调度轮次；当请求产生可交付输出或完成事件时，这些结果会进入后续的 Engine Core 输出通道。
5. 因此，第 19 步是“引擎执行循环与结果输出通道之间”的衔接点。它与第 20 步 AsyncLLM 后台输出处理并非同一个函数，也不应将两者合并成一个同步步骤。

**本步骤的输入 / 输出**：输入是 Engine Step 结果及相关事件；输出是 Engine Core 后续循环状态和可被输出侧消费的结果。

**阅读重点**：`_process_engine_step()` 属于 Engine Core 主循环的结果处理环节，不是 GPU 计算入口。阅读时要把“模型计算完成”和“结果被上层消费”区分开。

---

#### 步骤 20：后台输出处理与增量解码

**核心入口**：`AsyncLLM._run_output_handler()` → `OutputProcessor.process_outputs()` → `Detokenizer.update()`  
**源码文件**：`vllm/v1/engine/async_llm.py`；`vllm/v1/engine/output_processor.py`；`vllm/v1/engine/detokenizer.py`  
**源码位置**：[output handler L820–L900](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820)

**这一层解决的问题：把 Engine Core 输出转换为请求级、可增量消费的结果。**

1. AsyncLLM 启动后台输出处理任务 `_run_output_handler()`，持续从 Engine Core 获取已经产生的输出。它不是等到整个请求全部生成完毕后才开始工作，而是在生成过程中持续消费结果。
2. 后台任务拿到 Engine Core 输出后，将其交给 `OutputProcessor.process_outputs()`。OutputProcessor 根据 request_id 找到对应 RequestState，把引擎侧结果关联到前端请求状态。
3. Model Runner / Engine Core 侧输出包含 Token ID 和请求执行状态等信息；HTTP 客户端需要的是文本或结构化 Chat Completion 内容。因此 OutputProcessor 会协调 Detokenizer，把新增 Token ID 转换为增量文本。
4. 增量 Detokenization 需要考虑 Tokenizer 的解码规则、特殊 Token、Token 边界以及文本稳定性。不能简单地认为每轮只对“刚生成的一个 Token”调用一次普通 decode 就一定能得到最终可见文本；某些 Token 的文本表现可能需要结合前后 Token 才能稳定确定。
5. OutputProcessor 根据请求状态组织 RequestOutput，并将增量结果放入对应的 `RequestOutputCollector`。Collector 是请求级结果缓冲 / 交付机制，使等待该请求结果的异步生成器能够取得属于自己的输出。
6. 如果输出表明请求完成，OutputProcessor 还需要更新完成状态并执行相应清理；若请求尚未完成，则继续等待下一轮 Engine Core 输出。
7. **并发关系非常重要**：`_run_output_handler()` 是后台任务，它消费的是已经产生的结果。Engine Core 可以继续调度其他请求或执行下一轮 GPU 工作，因此输出处理与模型执行可以重叠，不应画成严格的“GPU 停止 → 文本解码完成 → GPU 才能继续”。

**本步骤的输入 / 输出**：输入是 Engine Core 产生的请求级执行输出；输出是增量 Detokenized 文本、RequestOutput 和请求级 collector 中可消费的结果。

**阅读重点**：把这条链理解为 `Engine Core 输出 → OutputProcessor 更新请求状态 → Detokenizer 增量解码 → RequestOutputCollector 等待交付`。它是模型 Token ID 与上层文本 API 之间的关键桥梁。

---

#### 步骤 21：结果回到 Serving 并输出 HTTP

**核心入口**：`AsyncLLM.generate()` → `chat_completion_stream_generator()` / `chat_completion_full_generator()`  
**源码文件**：`vllm/v1/engine/async_llm.py`；`vllm/entrypoints/openai/chat_completion/serving.py`  
**源码位置**：[stream generator L449–L520](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L449)

**这一层解决的问题：把请求级生成结果转换成 OpenAI 兼容的 HTTP 响应。**

1. 当 `RequestOutputCollector` 中出现当前请求的新结果时，`AsyncLLM.generate()` 可以继续从异步生成器中 yield 对应的 RequestOutput。Serving 层因此能够逐步拿到生成增量，而不必等到全部 Token 生成结束。
2. 对 `stream=true` 的请求，Chat Serving 的流式生成器消费这些增量结果，将其组织为 OpenAI Chat Completion 的流式数据块（SSE chunks）。每个 chunk 携带本轮新增的内容或相关状态，并按协议格式序列化。
3. 流式响应通常以 `data: ...` 的形式发送数据块，并在请求完成时发送结束标记。客户端可以在生成过程中逐步展示文本，这也是流式接口降低用户感知等待时间的原因之一。
4. 对 `stream=false` 的请求，Serving 会持续消费生成结果，并在请求完成后组织完整的 Chat Completion 响应对象，再由 Router 包装成 JSON Response。
5. 两种响应模式共享底层生成过程：模型执行、采样、Scheduler 状态更新和输出处理并不会因为 `stream` 参数而变成两套完全不同的推理引擎；主要差异在于 Serving 如何消费结果以及如何组织 HTTP 响应。
6. 最终响应经过 Router 返回客户端。至此，一次请求从 HTTP 输入、模型执行、Token 生成、增量解码到 HTTP 输出形成完整闭环。

**本步骤的输入 / 输出**：输入是 AsyncLLM yield 的请求级 RequestOutput；输出是流式 SSE 响应或完整 JSON Chat Completion 响应。

**阅读重点**：AsyncLLM 负责把请求级结果异步交付给 Serving；Serving 负责把结果转换为 OpenAI API 格式；Router 负责 HTTP 响应封装。三层各自有明确边界。

---

#### 21 步完成后的整体数据流回顾

把整个过程压缩成一条数据流，可以得到：

`HTTP Request` → `API Router` → `Chat Serving` → `OnlineRenderer` → `Engine Client / AsyncLLM` → `InputProcessor` → `EngineCore.add_request()` → `Engine Core 主循环` → `Scheduler.add_request()` → `Scheduler.schedule()`（内部调用 `KVCacheManager.allocate_slots()`）→ `EngineCore.step()` → `GPUModelRunner.execute_model()`（输入准备 + Transformer Forward）→ `GPUModelRunner.sample_tokens()` / `Sampler.__call__()` → `Scheduler.update_from_output()` → `Engine Core 结果处理` → `AsyncLLM._run_output_handler()` → `OutputProcessor` → `Detokenizer` → `RequestOutputCollector` → `AsyncLLM.generate()` yield → `Chat Serving Generator` → `StreamingResponse / JSONResponse`。

从架构职责上看，可以归纳为五个连续但边界清晰的阶段：

1. **请求接入与渲染**：Router / Serving / Renderer 把 HTTP Chat 请求转换成模型输入。
2. **请求登记与调度**：AsyncLLM / Engine Core / Scheduler 管理请求，并决定本轮计算计划；KVCacheManager 在调度过程中提供缓存资源。
3. **模型执行与采样**：EngineCore 驱动 GPUModelRunner 完成输入准备和 Transformer 前向，再通过独立采样阶段选择 Token。
4. **状态更新与输出处理**：Scheduler 更新请求进度；Engine Core 处理结果；AsyncLLM 后台任务将结果交给 OutputProcessor 和 Detokenizer。
5. **结果交付**：请求级 collector 将增量结果交给 AsyncLLM / Serving，最终形成 SSE 或 JSON HTTP 响应。

**阅读时特别注意的边界**

- `Scheduler.schedule()` 内部会通过 KV Cache 管理器申请缓存；不要把 `allocate_slots()` 画成 Scheduler 完成后的独立串行阶段。
- `GPUModelRunner.execute_model()` 负责模型输入准备和模型前向；在基础 Engine Core 路径中，执行结果就绪后再进入 `sample_tokens()`。
- Attention、Linear、MLP 和 CUDA Kernel 的具体调用依模型架构、Attention Backend、编译模式和算子实现而变化；本章不把它们虚构成固定的单一 Python 调用链。
- `AsyncLLM._run_output_handler()` 是后台输出处理任务，可能与 Engine Core 后续调度 / 执行重叠。
- 第 21 步中的流式与非流式差异主要发生在 Serving 的结果组织与 HTTP 响应方式；底层调度、模型执行和 Token 采样仍由引擎完成。

### 2.3 如何正确理解这张图


这张图需要结合三个事实阅读：

-   **调度与执行是循环的。** 一个请求通常不会在一次 `EngineCore.step()`
    中就生成全部文本。模型每轮处理当前可计算的 Token，采样得到新
    Token，再由 Scheduler 更新请求状态；未完成的请求会进入后续调度轮次。
-   **KV Cache 分配属于调度过程的一部分。** `Scheduler.schedule()`
    在为请求安排本轮 Token 计算时，会通过 KV Cache
    管理组件申请所需缓存空间。不要把 KV Cache 分配理解成 Scheduler
    完成后一个完全独立的后置阶段。
-   **输出处理与模型执行并非简单串行。** `AsyncLLM`
    会启动输出处理后台任务，持续从 Engine Core 获取输出并交给
    OutputProcessor。GPU
    执行下一轮工作的同时，先前产生的输出可能正在被处理、反序列化或交付给请求协程。

------------------------------------------------------------------------

