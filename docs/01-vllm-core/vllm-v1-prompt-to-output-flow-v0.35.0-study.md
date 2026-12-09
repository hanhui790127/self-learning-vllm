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

## 3. 第一阶段：HTTP 请求进入 vLLM

### 3.1 API Router：接收 HTTP 请求

**文件**

`vllm/entrypoints/openai/chat_completion/api_router.py`

**入口函数**

`create_chat_completion()`

**功能**

1.  接收客户端发来的 `/v1/chat/completions` HTTP POST 请求。
2.  将请求交给 Chat Serving 层处理。
3.  根据 Serving 层返回结果，构造普通 JSON 响应或流式响应。
4.  流式请求通过 `StreamingResponse` 返回；非流式请求通过 `JSONResponse`
    返回。

**源码位置**

-   [api_router.py：路由定义及
    create_chat_completion()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39-L79)

### 3.2 OpenAIServingChat：处理 Chat 请求

**文件**

`vllm/entrypoints/openai/chat_completion/serving.py`

**主要入口**

-   `OpenAIServingChat.render_chat_request()`
-   `OpenAIServingChat.create_chat_completion()`
-   `OpenAIServingChat._create_chat_completion()`

**功能**

Chat Serving 层负责把 OpenAI 兼容格式的请求转换为 vLLM
内部可处理的请求，并组织最终的 Chat Completion 响应。

主要工作包括：

1.  检查请求参数及消息列表。
2.  处理模型、采样参数、停止条件等请求信息。
3.  调用请求渲染流程，将消息列表转换为模型输入。
4.  调用 Engine Client / AsyncLLM 提交生成请求。
5.  根据 `stream` 参数选择流式或非流式响应生成器。

**源码位置**

-   [render_chat_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L251-L270)
-   [create_chat_completion() 及
    \_create_chat_completion()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L271-L421)
-   [engine_client.generate()
    调用所在代码段](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L382-L410)

### 3.3 Chat 请求渲染：从 messages 到模型输入

**文件**

`vllm/renderers/online_renderer.py`

**入口函数**

`OnlineRenderer.render_chat()`

**功能**

用户提交的是结构化的 Chat 消息，例如 `system`、`user`、`assistant`
等角色消息，而模型执行需要的是模型对应的输入表示。Renderer
负责完成两者之间的转换。

典型工作包括：

1.  根据模型配置应用 Chat Template。
2.  将多轮消息组织成模型所需的对话文本格式。
3.  处理工具调用相关的消息结构。
4.  对多模态消息执行相应的输入预处理。
5.  完成或协调 Tokenization，形成供 Engine 使用的输入数据。

在典型 Chat 路径中，`render_chat_request()` 会调用
`OnlineRenderer.render_chat()`，得到已经渲染的 EngineInput，再交给
Engine Client。

**源码位置**

-   [OnlineRenderer.render_chat()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py#L237-L332)

------------------------------------------------------------------------

## 4. 第二阶段：AsyncLLM 接收并登记请求

### 4.1 AsyncLLM.generate()：对外提供异步生成接口

**文件**

`vllm/v1/engine/async_llm.py`

**入口函数**

`AsyncLLM.generate()`

**功能**

`generate()`
是上层调用生成能力时使用的异步生成接口。它负责把一次请求的输入、采样参数和请求标识交给
AsyncLLM 内部处理，并以异步迭代方式向调用方提供生成结果。

需要注意：它是一个异步生成器（Async
Generator），不是一个简单地同步返回最终字符串的普通函数。调用方可以逐步消费请求输出。

**源码位置**

-   [AsyncLLM.generate()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702-L772)

### 4.2 AsyncLLM.add_request()：输入处理与请求登记

**入口函数**

`AsyncLLM.add_request()`

**功能**

1.  接收请求输入、采样参数和请求 ID。
2.  判断输入是否已经由上层 Renderer 渲染。
3.  对已渲染的 EngineInput，调用 `InputProcessor.process_inputs()`
    进行同步输入处理。
4.  对原始 Prompt 输入，必要时走 `process_inputs_async()` 异步处理路径。
5.  创建或登记请求状态，并将请求提交给 Engine Core。

**源码位置**

-   [AsyncLLM.add_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396-L552)

**重要区别：Chat 请求与原始 Prompt 请求**

在本文的典型 OpenAI Chat 路径中，前面的 `OnlineRenderer.render_chat()`
已经完成渲染，因此 `AsyncLLM.add_request()` 通常接收的是渲染后的
EngineInput，并走 `process_inputs()`。

如果调用方传入的是尚未完成处理的原始 Prompt，则可能走
`process_inputs_async()`。这两条路径不要混为一谈。

### 4.3 InputProcessor：统一输入处理

**文件**

`vllm/v1/engine/input_processor.py`

**主要函数**

-   `process_inputs()`
-   `process_inputs_async()`

**功能**

InputProcessor 负责把上层传入的 Prompt / EngineInput 规范化为 Engine
内部使用的请求输入结构，并处理输入校验、输入数据整理及相关元信息。

**源码位置**

-   [process_inputs_async()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py#L91-L103)
-   [process_inputs()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py#L362-L430)

### 4.4 AsyncLLM.\_add_request()：提交到 Engine Core

**入口函数**

`AsyncLLM._add_request()`

**功能**

在输入完成处理后，`_add_request()` 将请求加入 AsyncLLM / Engine Core
的请求处理链路，并完成与请求输出状态相关的登记工作。

这一步是 AsyncLLM 前端与 Engine Core 后端之间的重要衔接点。

**源码位置**

-   [AsyncLLM.\_add_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553-L572)

------------------------------------------------------------------------

## 5. 第三阶段：Engine Core 接收请求并进入调度循环

### 5.1 EngineCore.add_request()：请求进入 Engine Core

**文件**

`vllm/v1/engine/core.py`

**入口函数**

`EngineCore.add_request()`

**功能**

Engine Core 是 V1 引擎的核心执行与调度协调层。`add_request()`
接收上层提交的请求，将请求交给 Scheduler
管理，使其进入后续的调度和执行过程。

**源码位置**

-   [EngineCore.add_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520-L560)

### 5.2 EngineCoreProc.run_busy_loop()：驱动 Engine 主循环

**入口函数**

`EngineCoreProc.run_busy_loop()`

**功能**

主循环持续驱动 Engine Core 工作。其职责不是直接执行 Transformer
的每一层计算，而是协调输入队列、请求处理和 Engine Step。

在基础路径中，主循环会处理输入队列中的客户端请求，并推进 Engine Step。

**源码位置**

-   [run_busy_loop()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708-L1718)

### 5.3 \_process_input_queue()：处理待处理输入

**入口函数**

`_process_input_queue()`

**功能**

从输入队列中取出待处理的客户端请求，并将请求交给相应的请求处理逻辑。它是客户端消息进入
Engine Core 内部处理流程的队列入口。

**源码位置**

-   [\_process_input_queue()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731-L1750)

### 5.4 \_handle_client_request()：分发客户端请求

**入口函数**

`_handle_client_request()`

**功能**

根据客户端请求类型执行对应处理。对于新增请求，分发到 Engine Core
的请求添加逻辑，使请求进入 Scheduler 管理范围。

**源码位置**

-   [\_handle_client_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1870-L1885)

------------------------------------------------------------------------

## 6. 第四阶段：Scheduler 调度与 KV Cache 管理

### 6.1 Scheduler.add_request()：把请求加入调度器

**文件**

`vllm/v1/core/sched/scheduler.py`

**入口函数**

`Scheduler.add_request()`

**功能**

Scheduler 维护待运行请求及其执行进度。新请求加入后，Scheduler
会在后续调度轮次中综合请求状态、Token
进度、缓存资源和调度策略，决定是否以及如何执行该请求。

**源码位置**

-   [Scheduler.add_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2971-L3005)

### 6.2 Scheduler.schedule()：决定本轮执行计划

**入口函数**

`Scheduler.schedule()`

**功能**

这是 V1 Scheduler
最核心的入口之一。它根据当前所有请求的状态和可用资源，决定本轮要执行哪些请求、每个请求要计算多少
Token，并准备相应的调度输出。

主要考虑因素包括：

1.  请求当前已计算的 Token 数量。
2.  请求当前总 Token 数量及剩余待计算 Token。
3.  本轮可用的 Token 预算。
4.  KV Cache 是否有足够空间。
5.  Chunked Prefill、Prefix Caching、Speculative Decoding
    等机制对本轮调度的影响。

**源码位置**

-   [Scheduler.schedule()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L693-L850)

**特别重要：Prefill / Decode 并不是两个完全独立的 Scheduler 主循环**

在此版本的 Scheduler 设计中，不应简单理解为"先进入一个独立 Prefill
Scheduler，完成后再进入一个独立 Decode Scheduler"。Scheduler
会根据请求的计算进度，为请求安排本轮需要计算的 Token。Prefill 与 Decode
是模型推理过程中不同的计算阶段，但调度器可以在同一轮调度中处理不同进度的请求，并支持
Chunked Prefill 等机制。

### 6.3 KVCacheManager.allocate_slots()：分配 KV Cache 空间

**文件**

`vllm/v1/core/kv_cache_manager.py`

**入口函数**

`KVCacheManager.allocate_slots()`

**功能**

模型在处理新 Token 时，需要为相应请求保存 Attention 所需的 Key / Value
状态。KVCacheManager 负责管理请求对应的 KV Cache
Block，并在调度需要时分配可用空间。

需要从职责上区分：

-   Scheduler 决定本轮请求如何调度，并在调度过程中请求缓存资源。
-   KVCacheManager 负责具体的 KV Cache Block 分配和管理。
-   Worker / Model Runner 在模型执行时使用调度结果及 KV Cache
    相关元数据。

**源码位置**

-   [KVCacheManager.allocate_slots()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L391-L460)

### 6.4 Scheduler.update_from_output()：根据执行结果更新请求状态

**入口函数**

`Scheduler.update_from_output()`

**功能**

GPU 执行和采样完成后，Engine Core 将模型执行结果交给
Scheduler。Scheduler 根据输出更新请求进度、已计算 Token
数量、完成状态及后续调度所需的信息。

如果请求尚未完成，它可能在下一轮继续执行；如果请求已满足停止条件，则进入完成处理路径。

**源码位置**

-   [Scheduler.update_from_output()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2226-L2310)

------------------------------------------------------------------------

## 7. 第五阶段：EngineCore.step() 驱动一次模型执行

### 7.1 EngineCore.step()：执行一个 Engine Step

**文件**

`vllm/v1/engine/core.py`

**入口函数**

`EngineCore.step()`

**功能**

`step()` 将 Scheduler 的调度结果与模型执行器连接起来，是 Engine Core
驱动一次模型计算的重要函数。

基础执行路径可概括为：

1.  调用 `scheduler.schedule()` 获取本轮调度输出。
2.  调用 Executor 的 `execute_model(..., non_block=True)` 发起模型执行。
3.  获取执行所需的 Grammar 等约束信息。
4.  等待模型执行结果就绪。
5.  在相应路径中调用 `model_executor.sample_tokens(...)` 完成采样。
6.  调用 `scheduler.update_from_output(...)`，用本轮输出更新请求状态。

**源码位置**

-   [EngineCore.step()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656-L700)

**关键理解：模型执行与采样不是同一个函数调用**

在此版本的基础执行路径中，`execute_model()` 负责模型执行阶段；Engine
Core 在执行结果就绪后，再通过 `sample_tokens()`
进入采样阶段。不要把两者简化成"execute_model
内部必然同步完成全部采样"的调用关系。

不同执行器、并行配置和异步执行路径可能存在差异，分析具体配置时应继续沿实际分支核验。

------------------------------------------------------------------------

## 8. 第六阶段：GPUModelRunner 执行模型前向计算

### 8.1 GPUModelRunner.execute_model()：组织一次 GPU 模型执行

**文件**

`vllm/v1/worker/gpu/model_runner.py`

**入口函数**

`GPUModelRunner.execute_model()`

**功能**

GPUModelRunner 是 GPU Worker 侧的核心模型执行组件。它根据 Scheduler
传来的调度结果，准备模型执行所需的输入、状态和元数据，并驱动模型完成前向计算。

典型工作包括：

1.  更新本轮请求和输入批次状态。
2.  准备输入 Token、位置等模型输入数据。
3.  准备 Attention Metadata 等执行元数据。
4.  根据执行配置选择相应的模型运行路径。
5.  执行 Transformer
    模型前向计算，得到后续采样所需的隐藏状态或相关结果。

**源码位置**

-   [GPUModelRunner.execute_model()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1734-L1770)
-   [输入准备与 Metadata
    相关代码段](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1800-L2025)

### 8.2 Input Preparation：准备模型输入

**主要代码区域**

`GPUModelRunner.execute_model()` 内部及其调用的输入准备逻辑。

**功能**

这一阶段把调度器生成的本轮执行计划转换为 GPU
模型可以使用的输入张量和元数据。它需要考虑当前批次中的请求、Token
位置、序列长度、KV Cache Block 映射以及 Attention 执行所需的信息。

可以从以下几个方面理解：

-   **Token 输入**：本轮模型需要处理哪些 Token。
-   **位置与序列信息**：Token 在各自请求序列中的位置。
-   **KV Cache 信息**：请求对应的缓存 Block / Slot 信息。
-   **Attention Metadata**：Attention Kernel 执行时需要的序列长度、Block
    表等元数据。
-   **执行模式**：根据配置选择 Eager、CUDA Graph 或其他运行路径。

**源码位置**

-   [GPUModelRunner
    输入准备区域](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1800-L2025)

### 8.3 Transformer Forward：执行模型前向计算

**主要代码区域**

`GPUModelRunner.execute_model()` 中的模型执行部分。

**功能**

完成输入准备后，GPUModelRunner 驱动模型进行 Transformer 前向计算。模型由
Embedding、Attention、MLP、Norm 等模块组成，最终得到用于后续 Token
选择的输出。

在当前源码区域中，可以看到根据执行模式选择不同运行路径，例如：

-   Full Graph 路径：`run_fullgraph`
-   Piecewise Graph 路径：`run_pw_graph`
-   Eager 路径：`self.model(**model_inputs)`

**源码位置**

-   [Transformer Forward
    与不同执行路径](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2027)

### 8.4 GPUModelRunner.sample_tokens()：进入 Token 采样

**入口函数**

`GPUModelRunner.sample_tokens()`

**功能**

模型前向计算产生后续采样所需的状态后，`sample_tokens()`
根据当前批次输入、模型输出和 Grammar
约束等信息，调用采样组件得到本轮生成的 Token。

**源码位置**

-   [GPUModelRunner.sample_tokens()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2127-L2195)

### 8.5 Sampler.\_\_call\_\_()：根据采样策略选择 Token

**文件**

`vllm/v1/worker/gpu/sample/sampler.py`

**入口函数**

`Sampler.__call__()`

**功能**

Sampler 根据模型输出的 logits 以及请求的采样参数，计算最终选择哪个
Token。

常见的采样控制包括：

-   Temperature
-   Top-k
-   Top-p
-   Logits Processor
-   Grammar / 结构化输出约束等相关处理

`GPUModelRunner.sample_tokens()` 会调用采样逻辑；在本版本中应核对
`Sampler.__call__()`，不要误写成 `Sampler.forward()`。

**源码位置**

-   [Sampler.\_\_call\_\_()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/sample/sampler.py#L120-L180)
-   [GPUModelRunner
    调用采样逻辑及组织输出](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2176-L2240)

### 8.6 ModelRunnerOutput：组织模型执行结果

**主要代码区域**

`GPUModelRunner.sample_tokens()` 后续结果组织逻辑。

**功能**

采样完成后，GPUModelRunner 将本轮执行结果整理为 ModelRunnerOutput
等结构，供 Engine Core 和 Scheduler 使用。输出中包含请求后续推进所需的
Token 及相关状态信息。

**源码位置**

-   [ModelRunnerOutput
    组织区域](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2176-L2240)

------------------------------------------------------------------------

## 9. 第七阶段：Engine Core 更新状态并产生输出

### 9.1 Scheduler.update_from_output()：更新请求执行进度

GPU 执行和采样结果返回 Engine Core 后，Scheduler
根据本轮结果更新请求状态。

**功能**

-   更新请求已经计算的 Token 数量。
-   记录新生成的 Token。
-   判断请求是否满足完成条件。
-   更新运行中请求与等待中请求的调度状态。
-   为下一轮调度准备状态。

**源码位置**

-   [Scheduler.update_from_output()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2226-L2310)

### 9.2 \_process_engine_step()：处理 Engine Step 的结果

**文件**

`vllm/v1/engine/core.py`

**入口函数**

`_process_engine_step()`

**功能**

Engine Core 主循环在推进 Engine Step
后，还需要处理执行结果及相关输出事件。`_process_engine_step()`
是基础主循环中处理 Engine Step 结果的一个重要环节。

**源码位置**

-   [\_process_engine_step()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769-L1779)

------------------------------------------------------------------------

## 10. 第八阶段：输出处理、Detokenization 与请求结果交付

模型采样得到的是 Token ID，而 HTTP API 需要返回文本或结构化输出。vLLM
通过 OutputProcessor、Detokenizer 和请求级输出收集器完成这一转换。

### 10.1 AsyncLLM.\_run_output_handler()：后台获取 Engine Core 输出

**文件**

`vllm/v1/engine/async_llm.py`

**入口函数**

`AsyncLLM._run_output_handler()`

**功能**

AsyncLLM
的输出处理并不是等到整个请求全部生成结束后才一次性执行。它会运行一个后台输出处理任务，持续从
Engine Core 获取输出，并把结果分发给对应请求的输出处理逻辑。

主要职责包括：

1.  异步获取 Engine Core 的输出。
2.  将 Engine Core 输出交给 OutputProcessor。
3.  处理请求停止条件及必要的 Abort。
4.  将处理后的结果放入对应请求的输出收集器。

**源码位置**

-   [AsyncLLM.\_run_output_handler()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820-L900)

**并发关系**

`_run_output_handler()` 是后台输出处理任务。它与 Engine Core
的模型执行循环相互配合，因此不能把"模型执行完成 → 所有输出处理完成 →
才能开始下一轮模型执行"理解为唯一的串行关系。

### 10.2 OutputProcessor.process_outputs()：处理 Engine Core 输出

**文件**

`vllm/v1/engine/output_processor.py`

**入口函数**

`OutputProcessor.process_outputs()`

**功能**

OutputProcessor 将 Engine Core
产生的执行结果转换为面向请求的输出状态。它需要识别输出属于哪个请求，并根据请求状态执行增量文本处理、输出对象构造和完成状态管理。

主要工作包括：

1.  查找对应的 RequestState。
2.  更新请求输出状态。
3.  调用 Detokenizer 对新 Token 进行增量解码。
4.  构造 RequestOutput。
5.  将结果放入对应请求的输出队列。
6.  在请求完成时执行完成清理逻辑。

**源码位置**

-   [OutputProcessor.add_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L648-L676)
-   [OutputProcessor.process_outputs()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L707-L835)

### 10.3 IncrementalDetokenizer.update()：Token ID 转换为文本

**文件**

`vllm/v1/engine/detokenizer.py`

**主要函数**

-   `IncrementalDetokenizer.from_new_request()`
-   `BaseIncrementalDetokenizer.update()`
-   `get_next_output_text()`

**功能**

模型每轮生成的是 Token ID。Detokenizer 根据 Tokenizer 的规则将 Token ID
解码为文本。由于生成过程是增量的，因此需要支持增量
Detokenization，而不是每轮都把全部 Token 从头解码一次。

增量解码需要处理 Token 边界、特殊 Token
和文本片段稳定性等问题，确保流式输出时不会错误地重复或遗漏文本。

**源码位置**

-   [IncrementalDetokenizer.from_new_request()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/detokenizer.py#L87-L103)
-   [BaseIncrementalDetokenizer.update()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/detokenizer.py#L129-L183)
-   [get_next_output_text()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/detokenizer.py#L188-L202)

### 10.4 RequestOutputCollector：请求级输出队列

**文件**

`vllm/v1/engine/output_processor.py`

**主要组件**

`RequestOutputCollector`

**功能**

每个请求需要独立接收自己的生成结果。RequestOutputCollector
提供请求级输出收集机制，OutputProcessor 将处理后的 RequestOutput
放入对应队列，AsyncLLM.generate() 再从该请求的收集器中读取结果。

**源码位置**

-   [RequestOutputCollector](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L51-L97)
-   [RequestState.make_request_output()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L355-L405)

### 10.5 AsyncLLM.generate()：向上层逐步交付结果

`AsyncLLM.generate()`
从请求级输出收集器消费结果，并通过异步生成器逐步向上层调用方 yield。

**功能**

-   将请求级输出交还给调用方。
-   支持流式消费每轮生成结果。
-   在请求完成后结束相应的生成迭代。

**源码位置**

-   [AsyncLLM.generate()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702-L772)

------------------------------------------------------------------------

## 11. 第九阶段：Chat Serving 组织 HTTP 响应

### 11.1 chat_completion_stream_generator()：流式响应

**文件**

`vllm/entrypoints/openai/chat_completion/serving.py`

**入口函数**

`chat_completion_stream_generator()`

**功能**

当请求参数 `stream=true` 时，Chat Serving 层消费 AsyncLLM
逐步产生的输出，并将其组织为符合 OpenAI Chat Completions
流式协议的数据块。

通常通过 SSE（Server-Sent
Events）形式逐步发送内容，使客户端不必等待整个请求完成即可接收生成文本。

**源码位置**

-   [chat_completion_stream_generator()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L449-L520)

### 11.2 chat_completion_full_generator()：非流式响应

**入口函数**

`chat_completion_full_generator()`

**功能**

当请求不是流式模式时，Serving 层收集生成结果，组织完整的 Chat Completion
响应对象，最终由 API Router 转换成 JSON HTTP 响应。

**源码位置**

-   [chat_completion_full_generator()](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L917-L1065)

### 11.3 StreamingResponse / JSONResponse：返回客户端

**文件**

`vllm/entrypoints/openai/chat_completion/api_router.py`

**功能**

API Router 根据 Serving 层返回的结果选择 HTTP 响应类型：

-   流式请求：`StreamingResponse`
-   非流式请求：`JSONResponse`

至此，一次用户 Prompt 从 HTTP 接入、模型推理到结果返回的主要链路完成。

**源码位置**

-   [API Router
    响应构造](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39-L79)

------------------------------------------------------------------------

## 12. Prefill 与 Decode：从请求计算过程理解调度循环

### 12.1 Prefill：处理 Prompt

Prefill 阶段主要处理用户输入的 Prompt
Token。模型需要对输入序列进行前向计算，并为后续生成建立 Attention 所需的
KV Cache。

在 Prefill 过程中：

1.  Scheduler 为请求安排尚未计算的 Prompt Token。
2.  KVCacheManager 为计算所需的 KV Cache 分配空间。
3.  GPUModelRunner 准备 Token 输入和 Attention Metadata。
4.  Transformer 执行前向计算。
5.  计算结果进入采样或相应的执行结果处理流程。

当 Prompt 较长时，Chunked Prefill 可以将 Prompt
计算拆分到多个调度轮次中。

### 12.2 Decode：逐步生成 Token

Decode
阶段主要处理模型已经开始生成的请求。典型情况下，每个请求每轮生成一个或有限数量的新
Token（具体取决于配置及推测解码等机制）。

在 Decode 过程中：

1.  Scheduler 根据请求进度决定本轮执行安排。
2.  Model Runner 使用已有 KV Cache，避免重复计算整个历史序列。
3.  Transformer 计算当前步所需输出。
4.  Sampler 选择新 Token。
5.  Scheduler 更新请求状态。
6.  输出处理链路将新 Token 转换成文本并交付上层。

### 12.3 为什么 Prefill 和 Decode 会交错执行

在线推理服务通常同时存在多个请求：

-   请求 A 可能正在进行 Prefill。
-   请求 B 可能已经进入 Decode。
-   请求 C 可能正在等待调度。
-   请求 D 可能因为 KV Cache 资源不足而暂时无法执行。

Scheduler 需要在 Token
预算、请求优先级、缓存资源和执行效率之间做权衡。因此，系统通常以连续调度的方式混合处理不同请求，而不是要求所有请求先完成
Prefill，再统一开始 Decode。

### 12.4 本版本源码阅读重点

-   [Scheduler.schedule()：调度决策](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L693-L850)
-   [KVCacheManager.allocate_slots()：缓存分配](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L391-L460)
-   [GPUModelRunner.execute_model()：模型执行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1734-L1770)
-   [GPUModelRunner.sample_tokens()：采样入口](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2127-L2195)

------------------------------------------------------------------------

## 13. 按源码阅读顺序整理的核心函数索引

下表按照一次请求的逻辑执行顺序组织。**行号本身也是代码跳转链接**，点击即可打开固定版本 `v0.35.0-study` 对应的 GitHub 源码位置。

| 顺序 | 模块 | 核心函数 / 组件 | 主要功能 | 源码行号（点击跳转） |
|---:|---|---|---|---|
| 1 | API Router | `create_chat_completion()` | 接收 HTTP Chat 请求并选择响应类型 | [L39–L79](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39) |
| 2 | Chat Serving | `render_chat_request()` | 将 Chat 请求交给 Renderer 渲染 | [L251–L270](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L251) |
| 3 | Renderer | `OnlineRenderer.render_chat()` | Chat Template、输入预处理和 Tokenization | [L237–L332](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py#L237) |
| 4 | AsyncLLM | `generate()` | 异步生成接口 | [L702–L772](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702) |
| 5 | AsyncLLM | `add_request()` | 输入处理并登记请求 | [L396–L552](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396) |
| 6 | InputProcessor | `process_inputs()` | 规范化 Engine 输入 | [L362–L430](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py#L362) |
| 7 | AsyncLLM | `_add_request()` | 向 Engine Core 提交请求 | [L553–L572](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553) |
| 8 | Engine Core | `add_request()` | 接收并登记请求 | [L520–L560](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520) |
| 9 | Engine Core | `run_busy_loop()` | 驱动 Engine 主循环 | [L1708–L1718](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708) |
| 10 | Engine Core | `_process_input_queue()` | 处理客户端输入队列 | [L1731–L1750](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731) |
| 11 | Engine Core | `_handle_client_request()` | 分发客户端请求 | [L1870–L1885](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1870) |
| 12 | Scheduler | `add_request()` | 将请求加入调度器 | [L2971–L3005](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2971) |
| 13 | Scheduler | `schedule()` | 生成本轮调度计划 | [L693–L850](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L693) |
| 14 | KV Cache | `allocate_slots()` | 分配 KV Cache Block / Slot | [L391–L460](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L391) |
| 15 | Engine Core | `step()` | 连接调度、执行、采样和状态更新 | [L656–L700](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656) |
| 16 | GPU Model Runner | `execute_model()` | 准备输入并执行模型前向 | [L1734–L1770](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1734) |
| 17 | GPU Model Runner | Input Preparation | 准备张量与 Attention Metadata | [L1800–L2025](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1800) |
| 18 | GPU Model Runner | Transformer Forward | 执行模型前向计算 | [L2027–L2075](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2027) |
| 19 | GPU Model Runner | `sample_tokens()` | 组织采样过程 | [L2127–L2195](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2127) |
| 20 | Sampler | `Sampler.__call__()` | 根据 logits 和采样参数选择 Token | [L120–L180](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/sample/sampler.py#L120) |
| 21 | Scheduler | `update_from_output()` | 更新请求进度和完成状态 | [L2226–L2310](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2226) |
| 22 | Engine Core | `_process_engine_step()` | 处理 Engine Step 结果 | [L1769–L1779](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769) |
| 23 | AsyncLLM | `_run_output_handler()` | 后台获取并处理 Engine 输出 | [L820–L900](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820) |
| 24 | OutputProcessor | `process_outputs()` | 更新请求状态并构造输出 | [L707–L835](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L707) |
| 25 | Detokenizer | `update()` | 将 Token ID 增量解码为文本 | [L129–L183](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/detokenizer.py#L129) |
| 26 | Output Collector | `RequestOutputCollector` | 暂存并交付请求级输出 | [L51–L97](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L51) |
| 27 | Chat Serving | `chat_completion_stream_generator()` | 组织 SSE 流式响应 | [L449–L520](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L449) |
| 28 | Chat Serving | `chat_completion_full_generator()` | 组织完整 JSON 响应 | [L917–L1065](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L917) |
| 29 | API Router | `StreamingResponse` / `JSONResponse` | 返回 HTTP 响应 | [L39–L79](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39) |

------------------------------------------------------------------------

## 14. vLLM V1 的八个核心模块及其职责

### 14.1 API / Serving 层

**核心职责**：处理 HTTP 协议、OpenAI 兼容请求格式、参数校验和响应组织。

重点文件：

-   `vllm/entrypoints/openai/chat_completion/api_router.py`
-   `vllm/entrypoints/openai/chat_completion/serving.py`

### 14.2 Renderer / Input Processor 层

**核心职责**：将上层结构化输入转换成 Engine 可处理的输入。

重点文件：

-   `vllm/renderers/online_renderer.py`
-   `vllm/v1/engine/input_processor.py`

### 14.3 AsyncLLM 层

**核心职责**：提供异步生成接口、管理请求提交，并将 Engine Core
输出分发到请求级输出通道。

重点文件：

-   `vllm/v1/engine/async_llm.py`

### 14.4 Engine Core 层

**核心职责**：驱动 Engine 主循环，协调请求接入、调度、执行和输出处理。

重点文件：

-   `vllm/v1/engine/core.py`

### 14.5 Scheduler 层

**核心职责**：决定哪些请求在本轮执行、每个请求计算多少
Token，并维护请求执行进度。

重点文件：

-   `vllm/v1/core/sched/scheduler.py`

### 14.6 KV Cache Manager 层

**核心职责**：管理 KV Cache Block 的分配、复用与释放等资源操作。

重点文件：

-   `vllm/v1/core/kv_cache_manager.py`

### 14.7 GPU Model Runner / Sampler 层

**核心职责**：准备模型输入和执行元数据，驱动 Transformer
前向计算，并根据采样策略生成 Token。

重点文件：

-   `vllm/v1/worker/gpu/model_runner.py`
-   `vllm/v1/worker/gpu/sample/sampler.py`

### 14.8 Output Processor / Detokenizer 层

**核心职责**：将 Engine 输出转换为请求级结果，将 Token ID
增量解码为文本，并交付上层。

重点文件：

-   `vllm/v1/engine/output_processor.py`
-   `vllm/v1/engine/detokenizer.py`

------------------------------------------------------------------------

## 15. 阅读源码时必须区分的三个循环 / 数据流

### 15.1 Engine Core 调度执行循环

![vLLM V1 三个相互协作的执行循环](./vllm-v1-three-cooperating-loops.svg)

#### 图 15-1 的可复制文本版：三个相互协作的执行循环

| 循环 | 主要执行顺序 | 关键函数 / 组件 | 所在源码文件 |
|---|---|---|---|
| ① Engine Core 执行循环 | 主循环 → 输入队列 → 请求分发 → Engine Step 结果处理 → 下一轮 | `EngineCoreProc.run_busy_loop()`、`_process_input_queue()`、`_handle_client_request()`、`_process_engine_step()`、`EngineCore.step()` | `vllm/v1/engine/core.py` |
| ① Engine Core 调度子流程 | 调度 → 模型执行 → 采样 → 状态更新 | `Scheduler.schedule()`、`GPUModelRunner.execute_model()`、`GPUModelRunner.sample_tokens()`、`Scheduler.update_from_output()` | `vllm/v1/core/sched/scheduler.py`；`vllm/v1/worker/gpu/model_runner.py` |
| ② 请求级生成循环 | 接收调用 → 登记请求 → 提交 Engine → 按请求 yield 结果 | `AsyncLLM.generate()`、`AsyncLLM.add_request()`、`AsyncLLM._add_request()`、`RequestOutputCollector` | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/output_processor.py` |
| ③ 后台输出处理循环 | 获取 Engine 输出 → 更新请求输出状态 → 增量解码 → 放入请求级 Collector | `AsyncLLM._run_output_handler()`、`OutputProcessor.process_outputs()`、`BaseIncrementalDetokenizer.update()`、`RequestOutputCollector` | `vllm/v1/engine/async_llm.py`；`vllm/v1/engine/output_processor.py`；`vllm/v1/engine/detokenizer.py` |

**循环之间如何协作**：Engine Core 产生带请求标识的输出；后台输出处理根据请求 ID 找到对应状态，完成增量解码并写入 `RequestOutputCollector`；请求级生成循环从对应 Collector 读取结果并向上层 yield。后台输出处理与 GPU 后续执行可以重叠，因此这不是单线程中的单向串行链。


> 图中区分 Engine Core 执行循环、模型推理循环和异步输出循环。它们相互协作，但不是一个严格串行的单线程调用链。


核心关注：

-   `run_busy_loop()`
-   `_process_input_queue()`
-   `_handle_client_request()`
-   `_process_engine_step()`
-   `EngineCore.step()`
-   `Scheduler.schedule()`
-   `Scheduler.update_from_output()`

它负责推动请求进入调度、模型执行和状态更新过程。

### 15.2 请求级生成循环

核心关注：

-   `AsyncLLM.generate()`
-   `AsyncLLM.add_request()`
-   `AsyncLLM._add_request()`
-   `RequestOutputCollector`

它负责把单个请求提交到 Engine，并让调用方能够持续消费该请求的输出。

### 15.3 后台输出处理循环

核心关注：

-   `AsyncLLM._run_output_handler()`
-   `OutputProcessor.process_outputs()`
-   `IncrementalDetokenizer.update()`
-   `RequestOutputCollector`

它负责持续获取 Engine Core
的输出，执行增量文本处理，并将结果交给对应请求。

**三个循环相互协作，但不是一个简单的单线程、单函数、严格串行调用链。**
阅读源码时应同时关注请求控制流、Engine 调度执行流和输出数据流。

------------------------------------------------------------------------

## 16. 源码阅读建议：从主流程到核心机制

建议按以下顺序阅读，先建立端到端认知，再深入内部实现：

1.  `api_router.py`：理解 HTTP 请求从哪里进入。
2.  `serving.py`：理解 OpenAI Chat 请求如何被处理。
3.  `online_renderer.py`：理解 Chat Template 和输入渲染。
4.  `async_llm.py`：理解请求提交、异步生成和输出处理任务。
5.  `input_processor.py`：理解 Engine 输入规范化。
6.  `core.py`：理解 Engine Core 的请求接入和主循环。
7.  `scheduler.py`：理解调度决策和请求状态更新。
8.  `kv_cache_manager.py`：理解 KV Cache Block 分配。
9.  `model_runner.py`：理解 GPU 输入准备、模型执行和采样衔接。
10. `sampler.py`：理解 Token 采样算法。
11. `output_processor.py`：理解 Engine 输出如何转换成请求级输出。
12. `detokenizer.py`：理解 Token ID 如何增量转换为文本。
13. 回到 `serving.py` 和 `api_router.py`：理解最终 HTTP 响应如何生成。

------------------------------------------------------------------------

## 17. 本章结论

从一次用户 Prompt 的完整执行过程来看，vLLM V1 可以抽象为以下几层：

![vLLM V1 核心系统分层架构图](./vllm-v1-core-architecture-overview.svg)

#### 图 17-1 的可复制文本版：核心系统分层架构

| 层次 | 图中模块 | 主要文件 | 关键函数 / 组件（对应文件） |
|---:|---|---|---|
| 1 | HTTP / OpenAI API | `vllm/entrypoints/openai/chat_completion/api_router.py` | `create_chat_completion()` — `vllm/entrypoints/openai/chat_completion/api_router.py`；`StreamingResponse` / `JSONResponse` 的响应构造也位于该文件 |
| 2 | Chat Serving | `vllm/entrypoints/openai/chat_completion/serving.py` | `render_chat_request()`、`create_chat_completion()`、`_create_chat_completion()`、`chat_completion_stream_generator()`、`chat_completion_full_generator()` — 均位于 `vllm/entrypoints/openai/chat_completion/serving.py` |
| 3 | Renderer & Input Processor | `vllm/renderers/online_renderer.py`；`vllm/v1/engine/input_processor.py` | `OnlineRenderer.render_chat()` — `vllm/renderers/online_renderer.py`；`process_inputs()` / `process_inputs_async()` — `vllm/v1/engine/input_processor.py` |
| 4 | AsyncLLM Frontend | `vllm/v1/engine/async_llm.py` | `AsyncLLM.generate()`、`AsyncLLM.add_request()`、`AsyncLLM._add_request()`、`AsyncLLM._run_output_handler()` — `vllm/v1/engine/async_llm.py` |
| 5 | Engine Core | `vllm/v1/engine/core.py` | `EngineCore.add_request()`、`EngineCore.step()`、`EngineCoreProc.run_busy_loop()`、`_process_input_queue()`、`_handle_client_request()`、`_process_engine_step()` — `vllm/v1/engine/core.py` |
| 6 | Scheduler & KV Cache | `vllm/v1/core/sched/scheduler.py`；`vllm/v1/core/kv_cache_manager.py` | `Scheduler.add_request()`、`Scheduler.schedule()`、`Scheduler.update_from_output()` — `vllm/v1/core/sched/scheduler.py`；`KVCacheManager.allocate_slots()` — `vllm/v1/core/kv_cache_manager.py` |
| 7 | Executor / GPU Model Runner | `vllm/v1/worker/gpu/model_runner.py` | `GPUModelRunner.execute_model()`、`GPUModelRunner.sample_tokens()` — `vllm/v1/worker/gpu/model_runner.py`；模型 forward 的具体实现随模型类和执行配置变化 |
| 8 | Sampler | `vllm/v1/worker/gpu/sample/sampler.py` | `Sampler.__call__()` — `vllm/v1/worker/gpu/sample/sampler.py` |
| 9 | Output Processing | `vllm/v1/engine/output_processor.py`；`vllm/v1/engine/detokenizer.py` | `OutputProcessor.process_outputs()`、`RequestOutputCollector` — `vllm/v1/engine/output_processor.py`；`BaseIncrementalDetokenizer.update()` — `vllm/v1/engine/detokenizer.py` |

**主数据流**：HTTP / OpenAI API → Chat Serving → Renderer / Input Processor → AsyncLLM → Engine Core → Scheduler / KV Cache → Executor / GPU Model Runner → Sampler → Scheduler 状态更新 → Output Processing → Chat Serving → HTTP Response。请求控制流、Engine 执行流和输出回传流之间存在异步 / 并发边界。


> 图中展示从 HTTP 接入、请求处理、Engine 调度、GPU 推理到输出交付的主要模块层次。

其中最重要的职责边界是：

-   **Serving /
    Renderer**：解决"用户请求如何变成模型输入，以及模型输出如何变成 API
    响应"。
-   **AsyncLLM**：解决"请求如何异步提交，以及结果如何返回给对应调用方"。
-   **Engine Core**：解决"如何驱动一次次调度和模型执行"。
-   **Scheduler**：解决"本轮运行哪些请求、计算多少 Token"。
-   **KVCacheManager**：解决"请求的 KV Cache 资源如何分配和管理"。
-   **GPUModelRunner**：解决"如何准备输入并真正执行模型"。
-   **Sampler**：解决"根据模型输出和采样参数选择下一个 Token"。
-   **OutputProcessor / Detokenizer**：解决"如何把生成的 Token
    变成请求可消费的文本结果"。

掌握这条主流程后，再深入 PagedAttention、KV Cache、Continuous
Batching、CUDA Graph、多 GPU 并行和 Speculative
Decoding，就能把具体机制放回完整的系统架构中理解。

------------------------------------------------------------------------

## 18. 源码版本与行号说明

本文所有代码链接固定使用：

`https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/`

建议遵循以下核验原则：

1.  **不要混用 main 分支和 v0.35.0-study 的行号。**
2.  打开 GitHub Blob 页面，核对函数定义和对应代码块。
3.  函数行号用于定位入口；如果某个功能由多个辅助函数完成，应继续沿实际调用关系阅读。
4.  本文的主流程是普通 V1 Engine 的概念主路径。启用 Data
    Parallel、Pipeline Parallel、异步执行、Speculative Decoding
    或其他特殊配置时，内部路径可能有所变化。
5.  若代码版本发生变化，应重新核对函数名、调用关系和行号，不应只替换链接中的分支名。

**学习基准仓库**：<https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study>

------------------------------------------------------------------------

# 附录 A：以同一个请求贯穿 21 步——数据如何从用户文本变成 GPU 计算，再回到文本

> **本附录与前文的关系**：本附录是对第 2.2 节 21 步流程的补充展开，不替换、不修订前文任何章节。前文的函数说明、源码链接、行号、表格和 SVG 引用均保持原样。本附录继续使用固定源码版本 `hanhui790127/vllm-v0.35.0-study` / `v0.35.0-study`。
>
> **贯穿示例**：用户发送的核心问题是“我从 Linux 内核开发转向 AI Infra 开发”。为便于展示，下面假设 Chat 请求中包含这句话。真实请求通常还包含 system message、历史对话、模型参数和 Chat Template 控制标记。
>
> **重要说明**：下文中的 Token ID、张量维度和 Embedding 数值均为解释数据流而构造的示意，不代表某个具体模型或 tokenizer 对这句话的真实编码结果。真实 Token 数量、Token ID、隐藏维度、层数、KV Head 数量和数据类型由模型、Tokenizer、配置及输入内容决定。

## A.1 先建立一条完整的数据转换链

在理解 21 个步骤之前，先把五种不同的数据形态分开。它们不是同一个东西，也不是由同一个组件完成转换。

| 数据阶段 | 数据形态 | 示例（示意） | 主要负责组件 / 阶段 | 关键区别 |
|---|---|---|---|---|
| ① HTTP 请求 | JSON / Python 请求对象 | `messages=[{role:"user", content:"我从 Linux 内核开发转向 AI Infra 开发"}]` | API Router、Chat Serving | 这是 API 协议层的数据，不是模型张量 |
| ② Chat Template 渲染 | 拼接后的模型上下文文本 / 多模态结构 | `...<user>我从 Linux 内核开发转向 AI Infra 开发...<assistant>` | Renderer / Chat Template | 负责角色、消息边界、控制标记和上下文组织 |
| ③ Tokenization | 整数序列 Token IDs | `[t0, t1, t2, ..., tn]` | Tokenizer（由 Renderer / 输入处理路径调用或协调） | 文本被切分并映射为词表中的整数 ID；不是向量 |
| ④ Embedding | 浮点向量 / 张量 | `X ∈ R^(S×H)` | 模型 Embedding 层，属于 Transformer 前向计算 | 把 Token ID 映射到模型隐藏空间；不是 Tokenizer 的工作 |
| ⑤ Transformer / KV | Hidden States、Q/K/V、KV Cache 张量 | `H_l`、`K_l`、`V_l` | 模型前向、Attention、KV Cache 机制 | GPU 上执行的数值计算与跨 Decode 轮次复用的状态 |
| ⑥ Sampling | 新生成的 Token ID | `t_(n+1)` | Sampler | 从模型输出的 logits 按采样策略选择 Token ID |
| ⑦ Detokenization | 文本片段 | `“建议先从……”` | Detokenizer | 将 Token ID 序列转换为可读文本；不是 Embedding 的逆运算 |
| ⑧ HTTP 输出 | JSON 或 SSE 事件 | `choices[].delta.content` | Chat Serving、Router | 将请求级生成结果组织成 OpenAI 兼容响应 |

**必须记住的三组边界：**

1. **Chat Template ≠ Tokenizer**：Template 负责组织对话结构；Tokenizer 负责把文本映射为 Token ID。
2. **Tokenizer ≠ Embedding**：Tokenizer 的输出是整数 ID；Embedding 层把整数 ID 查表 / 映射成浮点向量。
3. **Detokenizer ≠ Embedding 反向计算**：Detokenizer 根据 Tokenizer 的词表规则把 Token ID 解码为文本，不会把隐藏向量“反算”为原始文字。

## A.2 贯穿示例的抽象输入

为了追踪同一个请求，假设客户端发出如下逻辑请求（仅展示与本例相关的字段）：

```json
{
  "model": "<served-model>",
  "messages": [
    {
      "role": "user",
      "content": "我从 Linux 内核开发转向 AI Infra 开发"
    }
  ],
  "stream": true,
  "temperature": 0.7,
  "max_tokens": 256
}
```

服务端可能还会加入默认 system prompt、模型要求的消息结束标记、assistant generation prompt 等。因此，真正送入 Tokenizer 的字符串通常不是单独那句用户文本，而是经过 Chat Template 组织后的完整上下文。下面用符号表示，不假定所有模型使用同一种模板：

```text
<CHAT_TEMPLATE_PREFIX>
<USER_MESSAGE_START>
我从 Linux 内核开发转向 AI Infra 开发
<USER_MESSAGE_END>
<ASSISTANT_TURN_START>
```

其中尖括号内的占位符代表模型模板中的实际特殊 Token / 文本标记，具体形式取决于模型。不要把这里的占位符当成 vLLM 固定写死的字符串。

## A.3 21 步逐步追踪：每一步的输入、处理、输出和数据变化

下表严格沿用前文 21 步编号和主要函数链。为避免误解，“数据变化”描述的是该步骤对请求数据、状态或执行计划造成的变化；并非每一步都会改变 Prompt 的 Token 内容。

| 步骤 | 主要入口 / 节点 | 输入 | 内部处理 | 输出 / 数据变化 |
|---:|---|---|---|---|
| 01 | HTTP Router：`create_chat_completion()` | HTTP POST、JSON 请求体 | 路由匹配、请求体解析、依赖注入，将请求交给 Chat Serving | 形成服务端请求对象；原始用户文本仍是字符串，没有进入模型计算 |
| 02 | Chat Serving：`create_chat_completion()` / `render_chat_request()` | Chat 请求对象、messages、采样参数 | 校验请求、确定流式或非流式路径、准备渲染和生成上下文 | 得到可继续处理的消息结构及请求配置；尚未产生模型输出 Token |
| 03 | Renderer：`OnlineRenderer.render_chat()` | 带 role 的消息列表 | 应用模型对应 Chat Template，组织消息边界、角色、控制标记；协调文本与多模态输入的渲染 / Token 化路径 | 得到 Engine 可消费的渲染后输入；典型文本路径最终包含 Token IDs，而非仅有原始 JSON |
| 04 | Serving 调用 `engine_client.generate()` | 渲染后输入、SamplingParams、请求标识 | 将模型输入和生成参数交给 Engine Client，建立一次生成请求 | 请求进入引擎前端；生成结果以异步消费接口交还 Serving |
| 05 | `AsyncLLM.generate()` | EngineInput、采样参数、请求 ID | 建立异步生成协程 / 迭代器语义，协调请求登记和后续输出消费 | 调用方获得可逐步消费的生成结果；不会在此处同步完成整个推理 |
| 06 | `AsyncLLM.add_request()` / `InputProcessor.process_inputs()` | EngineInput、请求元数据 | 规范化输入表示，处理输入长度、LoRA / 多模态等相关元信息和请求配置（具体分支依配置） | 形成 Engine Core 侧可处理的内部请求输入；请求数据具备统一表示 |
| 07 | `AsyncLLM._add_request()` | 已处理的请求输入 | 将请求提交给 Engine Core 客户端 / 传输通道，并关联请求级状态 | 请求进入 Engine Core 接入路径；请求 ID 成为跨组件关联依据 |
| 08 | `EngineCore.add_request()` | 请求消息、Token IDs / 输入数据、请求参数 | 创建或登记 Engine Core 内部 Request 状态 | Engine Core 中出现一个待调度请求；记录 Prompt 长度、生成配置和请求状态 |
| 09 | `EngineCoreProc.run_busy_loop()` | Engine Core 的运行状态 | 驱动核心循环，协调输入处理、调度、执行和结果处理 | Engine Core 进入持续运行状态；不是每个 HTTP 请求独占一个 Engine Core 循环 |
| 10 | `_process_input_queue()` | 客户端输入队列中的消息 | 从队列取出已到达的请求 / 控制消息，交给分发逻辑 | 输入消息由待处理队列转移到对应处理路径；体现生产者—消费者模式 |
| 11 | `_handle_client_request()` | 一条客户端请求消息 | 根据消息类型分派请求添加、取消等操作 | 对本例而言，添加请求操作被交给 Scheduler；消息被转化为引擎内部状态变更 |
| 12 | `Scheduler.add_request()` | Engine Core 内部 Request | 把请求加入调度器管理的数据结构，维护 waiting / running 等状态 | 请求成为 Scheduler 可见的候选任务；此时“已登记”不等于“已经占用 GPU 执行” |
| 13 | `Scheduler.schedule()` → `KVCacheManager.allocate_slots()` | 等待 / 运行请求、Token 预算、KV 可用资源 | 选择本轮可运行请求，计算本轮每个请求需要处理的 Token 数；为需要的 KV Cache Block / Slot 申请空间 | 生成本轮 SchedulerOutput / 执行计划；请求的 KV 资源映射与调度元数据得到更新 |
| 14 | `EngineCore.step()` | Scheduler 产生的执行计划 | 驱动一次 Engine Step，调用执行器 / Worker 完成本轮计算，并收集执行结果 | 得到本轮模型执行相关输出；若请求未结束，后续还会有新的 Engine Step |
| 15 | `GPUModelRunner.execute_model()` | 调度计划、Token IDs、位置 / 序列元数据、KV Block 映射 | 整理本轮批次输入、构造张量和 Attention 元数据、准备模型执行所需状态 | GPU 可执行的 Batch 输入与元数据；Prefill / Decode 的本轮计算形态由调度结果决定 |
| 16 | Transformer Forward（包含 Embedding、Attention、MLP 等） | Token IDs、位置编码信息、历史 KV Cache（Decode 时） | Token ID 经 Embedding 变成向量；逐层执行模型计算；Attention 读写 KV Cache；产生最后位置或相关位置的 Hidden States / logits | 模型产生用于采样的 logits；Prefill 会为 Prompt 位置建立 KV 状态，Decode 会读取历史 KV 并写入当前新 Token 的 KV |
| 17 | `GPUModelRunner.sample_tokens()` → `Sampler.__call__()` | logits、采样参数、约束 / 停止条件等 | 应用温度、Top-k / Top-p、惩罚项、约束等策略（按配置），选择下一个 Token | 产生新 Token ID；例如示意 `t_(n+1)`。这仍是整数 ID，不是最终文本 |
| 18 | `Scheduler.update_from_output()` | 模型执行 / 采样结果、请求状态 | 更新已处理 Token 数、已生成 Token 数、完成状态等；决定请求是否继续参与后续调度 | 请求状态推进；未完成请求仍可进入下一轮 Decode，完成请求则走结束处理 |
| 19 | `_process_engine_step()` | Engine Step 结果、请求标识、完成状态 | 将本轮执行结果转换 / 分发为 Engine Core 对外输出，并协调请求状态与输出交付 | 产生可被 AsyncLLM 输出处理路径消费的请求级结果；Engine Core 可继续下一轮工作 |
| 20 | `AsyncLLM._run_output_handler()` → `OutputProcessor.process_outputs()` → `Detokenizer.update()` | Engine Core 输出中的 Token IDs、请求状态、增量解码上下文 | 按请求 ID 找到对应输出状态；更新生成 Token；执行增量 Detokenization；把文本和完成状态放入请求级 Collector | Token ID 序列被逐步转换为文本片段；请求级输出队列获得可消费的增量结果 |
| 21 | `AsyncLLM.generate()` → Chat Serving Generator → HTTP Response | Collector 中的请求输出、文本增量、完成状态 | AsyncLLM 向上层 yield；Serving 组织 OpenAI Chat Completion Chunk / 完整响应；Router 构造 HTTP 响应 | 客户端收到 SSE 文本增量或最终 JSON；同一请求的生成过程完成 |

### A.3.1 第 1—4 步：从 HTTP 文本到模型输入表示

**步骤 1：HTTP 层看到的是 JSON，不是 Tensor。**

客户端提交的 `messages` 是结构化数据。`content` 中的中文和英文文本仍是字符串。Router 不会把字符串直接放进 GPU，也不会在 HTTP 路由函数中执行 Transformer。

**步骤 2：Serving 负责请求语义和参数。**

Serving 需要理解这是 Chat Completion 请求，校验消息与参数，并选择流式或非流式响应组织方式。`temperature=0.7`、`max_tokens=256` 这类参数是生成配置，不是 Prompt 文本，也不是 Token ID。

**步骤 3：Chat Template 先组织对话。**

Renderer 把 role / content 等结构组织成模型约定的上下文。假设模板逻辑上形成：

```text
<模板前缀><用户消息开始>我从 Linux 内核开发转向 AI Infra 开发<用户消息结束><Assistant 开始生成>
```

模板标记可能本身对应特殊 Token，也可能由模板文本和 tokenizer 一起处理。关键是：模型必须知道哪些内容属于 user、哪些属于 assistant，以及当前是否应该开始生成。

**Tokenizer 再把渲染后的文本编码为 Token IDs。**

可以把它理解为词表编码过程。示意地表示：

```text
渲染后的文本：
  <模板标记> 我 从 Linux 内核 开发 转向 AI Infra 开发 <assistant 起始标记>

Tokenizer 输出：
  [t0, t1, t2, t3, t4, ..., tN]
```

这里的 `t0 ... tN` 是词表索引整数。Tokenizer 不保证按“一个汉字一个 Token”或“一个英文单词一个 Token”切分；可能出现子词、字节级片段、空格与标点等不同切分。中文、英文、数字和特殊标记的具体切分完全依赖 tokenizer。

**步骤 4：引擎接收的是已准备好的输入和生成配置。**

经过 Renderer / 输入处理路径后，Engine 侧处理的是规范化输入。对普通文本请求，核心内容通常是 Token ID 序列及其元信息。请求 ID 用于后续把调度结果、生成 Token 和文本输出关联回同一个请求。

### A.3.2 第 5—14 步：异步请求、队列、调度和 KV 资源准备

这部分可以用系统软件工程师熟悉的控制面结构理解：API 层提交任务，Engine Core 接收消息，Scheduler 管理任务集合，资源管理器为任务申请执行所需的缓存资源，Engine Step 驱动实际执行。

- `AsyncLLM` 更像面向上层的异步任务接口和请求生命周期协调器。它不等于一个 Linux 线程池，也不意味着一个请求固定绑定一个线程。
- Engine Core 输入队列体现生产者—消费者关系：前端提交请求是生产行为，Engine Core 循环消费消息并改变内部状态。
- Scheduler 维护的是“推理请求 / Token 计算工作”的调度状态，不是 Linux 内核中的线程调度器。它不负责把 CPU 线程分配到核心，而是决定哪些序列参与当前模型执行、各自处理多少 Token，以及本轮资源是否允许执行。
- `KVCacheManager` 负责 KV Cache Block / Slot 的资源分配与释放等管理。它更接近一个面向 GPU 推理状态的动态缓存池 / 显存资源管理器，而不是普通的 Python 字典。
- `EngineCore.step()` 是一次执行推进边界。它把 Scheduler 的计划交给执行路径，并把本轮结果带回 Engine Core。

**本例的状态变化可以抽象为：**

```text
HTTP 请求已解析
   ↓
AsyncLLM：请求已登记 / 提交
   ↓
Engine Core：请求已接收
   ↓
输入队列：消息待消费 → 已消费
   ↓
Scheduler：waiting → 本轮选中 / running
   ↓
KV Cache Manager：为本轮需要的序列位置分配 Block / Slot
   ↓
Engine Step：获得本轮执行计划
```

注意，等待队列中的请求可能暂时没有 KV Block，也可能因为资源、调度预算或其他限制而不能在当前轮执行。**请求被接收、进入 waiting、被调度、获得 KV 空间、真正执行，是不同的状态。**

### A.3.3 第 15—18 步：GPU 执行、Embedding、Prefill / Decode 和采样

这一段是从系统控制流进入模型数值计算的关键边界。

#### Token ID 如何变成 Embedding 向量

假设 Tokenizer 输出长度为 `S` 的 Token ID 序列：

```text
Token IDs: [t0, t1, t2, ..., t(S-1)]
```

模型有一个 Embedding 权重矩阵：

```text
E ∈ R^(V × H)
```

其中：

- `V` 是词表大小；
- `H` 是模型隐藏维度；
- `E[i]` 表示 Token ID 为 `i` 对应的 Embedding 向量。

Embedding 查表后得到：

```text
X = [E[t0], E[t1], ..., E[t(S-1)]]
X ∈ R^(S × H)
```

因此，数据形态变化是：

```text
整数 Token IDs  →  Embedding 查表 / 映射  →  浮点向量张量
```

Embedding 是模型前向计算的一部分。它不是 Tokenizer 的输出，也不是 Scheduler 把文本转成向量。对常见 Transformer 模型，Embedding 后还会结合位置编码 / RoPE 等位置信息，再进入各层 Transformer Block。

#### Prefill：首次处理 Prompt 的模型前向

对本例，假设完整 Prompt 经模板和 Tokenizer 后得到 `S` 个输入 Token。Prefill 的核心任务是让模型处理这段已有上下文。

```text
Prompt Token IDs（长度 S）
       ↓
Embedding（S 个向量）
       ↓
Transformer Layers
       ↓
每层 Attention 计算 Q / K / V
       ↓
将 Prompt 对应的 K / V 写入 KV Cache
       ↓
得到用于生成首个新 Token 的 logits
       ↓
Sampler 选择第一个生成 Token ID
```

Prefill 并不是“把 Prompt 复制到 KV Cache”。模型需要对 Prompt 执行真实的前向计算，在每一层 Attention 中产生对应的 Key / Value，并按请求的 KV Block 映射写入缓存。KV Cache 保存的是各层 Attention 所需的 K/V 状态，不是完整的 Prompt 文本，也不是所有 Transformer 中间激活的简单备份。

在普通完整 Prefill 的概念模型中，Prompt 的多个 Token 可以作为一个序列批量参与前向计算；在实际 vLLM 调度中，受 Chunked Prefill、Token budget、批处理和资源限制影响，Prompt 也可能分块处理。因此，不应把“Prefill 一定在单个 Engine Step 中完成”当作所有配置下的绝对规则。

#### Decode：后续逐步生成 Token 的模型前向

Prefill 产生第一个新 Token 后，若请求没有结束，后续进入 Decode。每轮 Decode 通常把上一步生成的 Token 作为当前输入，并利用历史 KV Cache，避免重新计算整个 Prompt 的 K/V。

```text
历史 Prompt + 已生成 Token 的 KV Cache
                 │
                 ├── 读取历史 K / V
                 │
新生成的 Token ID ─→ Embedding / 当前位置信息
                 │
                 ↓
        Transformer Decode Forward
                 ↓
     当前 Token 的 K / V 写入 KV Cache
                 ↓
              logits
                 ↓
              Sampler
                 ↓
        下一个 Token ID
```

例如：

- Prefill 处理原始 Prompt，得到 `KV(prompt)`，并采样出 `tS`；
- 第一次 Decode 以 `tS` 为当前输入，读取 `KV(prompt)`，计算当前 Token 的 K/V 并追加到缓存，采样出 `tS+1`；
- 第二次 Decode 以 `tS+1` 为当前输入，读取 `KV(prompt + tS)`，追加当前 K/V，采样出 `tS+2`；
- 如此循环，直到 EOS、停止词、长度限制或其他结束条件满足。

**KV Cache 的核心价值是复用历史上下文的 Attention Key / Value。** 没有 KV Cache 时，朴素生成路径可能在每一步重新计算此前上下文的 K/V；使用 KV Cache 后，Decode 主要计算新增 Token 的状态，并读取历史缓存。它降低重复计算，但需要持续占用 GPU 显存，并由 KV Cache Manager 管理 Block / Slot 的生命周期。

#### Sampling：logits 变成 Token ID

Transformer 前向得到的 logits 是词表各 Token 的未归一化分数，形状通常与词表维度相关。Sampler 根据采样参数和约束处理 logits，再选择下一个 Token ID。

```text
logits
  ↓ temperature / penalties / top-k / top-p / constraints（按配置）
处理后的分布或候选集合
  ↓ sampling / greedy selection
next_token_id
```

采样输出仍然是 Token ID。此时还没有生成最终的 UTF-8 文本片段，也还没有形成 OpenAI API 的 JSON / SSE 响应。

#### 第 18 步：为什么采样之后还要更新 Scheduler

采样只是产生了新 Token，并不自动意味着请求完成。Scheduler / Engine Core 还需要更新请求的 Token 进度、完成条件、下一轮是否继续执行等状态。未结束请求会再次参与调度；结束请求则进入释放资源和输出收尾等路径。具体资源释放时机和状态更新细节以本版本实现及执行配置为准。

### A.3.4 第 19—21 步：Token ID 如何重新变成文本并返回客户端

#### Detokenizer：Token ID → 文本

假设模型已经生成：

```text
Generated Token IDs: [g0, g1, g2, ..., gm]
```

Detokenizer 使用与模型匹配的 Tokenizer 解码规则，把这些整数 ID 转成文本：

```text
[g0, g1, g2, ..., gm]
          ↓
      Detokenizer
          ↓
“建议先从……”
```

实际流式输出中，vLLM 可以逐步处理新到达的 Token ID，并结合增量解码状态生成当前可安全输出的文本片段。某些 Token 可能暂时不能独立构成完整字符或文本片段，因此增量 Detokenizer 需要维护状态；不能简单假设“每产生一个 Token，就一定能立即得到一个完整可见字符”。

**Detokenizer 不是 Embedding 的数学逆运算。** Embedding 把 Token ID 映射到模型向量空间；Detokenizer 则用词表编码规则把 Token ID 还原为文本。模型内部的 Hidden State 并不会直接送入 Detokenizer 变成文字。

#### 请求级 Collector 和异步输出任务

`AsyncLLM._run_output_handler()` 是后台输出处理路径。它接收 Engine Core 的输出，`OutputProcessor` 根据 request ID 更新请求状态，`Detokenizer` 生成增量文本，再把请求级结果写入相应 Collector。

这可以类比为多个生产者 / 消费者阶段：

- Engine Core / GPU 执行路径产生 Token 输出；
- 后台 Output Handler 消费 Engine 输出并完成请求级转换；
- `RequestOutputCollector` 暂存对应请求的可读结果；
- `AsyncLLM.generate()` 作为请求级异步迭代接口，把结果 yield 给 Serving。

这些阶段可以并发重叠。不能把它们理解成 GPU 必须等待 HTTP 客户端读完一个 Token 后才继续计算，也不能认为所有请求共用一个单独的输出队列而不区分请求状态。

#### Serving 和 Router 组织最终响应

流式模式下，Serving Generator 将增量输出组织为符合 OpenAI Chat Completions 约定的 Chunk，再由 Router 通过 `StreamingResponse` 输出 SSE 数据。非流式模式下，Serving 等待完整结果并构造完整响应对象，Router 以 `JSONResponse` 返回。

最终客户端收到的是文本内容和协议字段，而不是 Token ID、Embedding 向量、KV Cache 张量或 GPU logits。

## A.4 把 21 步放进 Prefill / Decode 两个计算阶段

前文的 21 步描述的是完整服务请求生命周期；Prefill / Decode 则是模型计算层面的两个阶段。两者不是互斥的两条 HTTP 链路，而是嵌在同一条 21 步流程的 GPU 执行部分，并可能在不同 Engine Step 中反复出现。

| 21 步范围 | 所属层次 | 与 Prefill / Decode 的关系 |
|---|---|---|
| 01—04 | HTTP / Serving / Renderer | 接收请求、渲染上下文、准备 Token 输入；通常在模型 Prefill 前完成 |
| 05—12 | AsyncLLM / Engine Core / Scheduler 接入 | 请求登记、队列消费和调度状态建立；尚不等于模型已经完成 Prefill |
| 13 | Scheduler + KV Cache Manager | 决定本轮执行工作量并准备 KV 资源；可能为 Prefill Token 或 Decode Token 分配空间 |
| 14—16 | Engine Step + GPU Model Runner + Transformer | **Prefill 或 Decode 的实际模型计算发生在这里**；具体类型由本轮调度计划和请求进度决定 |
| 17 | Sampler | 根据本轮 logits 选择新 Token；Prefill 结束时可产生首个输出 Token，Decode 轮次产生后续 Token |
| 18—19 | Scheduler / Engine Core 状态更新 | 记录本轮进度，判断继续 Decode 还是结束请求 |
| 20—21 | Output Processor / Detokenizer / Serving | 将生成 Token ID 转为文本并返回；可能与下一轮 Decode 并发重叠 |

### A.4.1 Prefill 和 Decode 的对照

| 比较维度 | Prefill | Decode |
|---|---|---|
| 输入 | 初始 Prompt 的 Token 序列（可能分块） | 通常是上一轮新生成的 Token，以及历史上下文 KV Cache |
| 主要目的 | 建立 Prompt 上下文的模型状态，并为首个生成 Token 提供 logits | 每轮增量生成下一个 Token |
| Token 计算量 | 通常一次涉及多个 Prompt Token；也可能被 Chunked Prefill 切分 | 通常每个序列每轮处理一个或少量新 Token，具体受执行模式影响 |
| KV Cache | 为 Prompt 对应位置计算并写入各层 K/V | 读取历史 K/V，并写入当前新 Token 的 K/V |
| 输出 | logits，随后采样得到首个生成 Token | logits，随后采样得到下一个 Token |
| 性能特征 | 通常更偏计算密集，受 Prompt 长度和算力影响 | 通常更容易受显存带宽、KV 读取和逐 Token 延迟影响 |
| 调度关系 | 可与其他请求的 Decode 工作共同组成批次（取决于调度策略） | 可与其他请求的 Prefill / Decode 工作共同组成批次 |

### A.4.2 为什么 Prefill 和 Decode 可以混合调度

在线服务同时面对不同请求：有些请求刚进入系统，需要 Prefill；有些请求已经完成 Prefill，正在逐 Token Decode；还有些请求即将结束。Continuous Batching 的目标之一，就是让调度器在每轮重新考虑可运行请求，而不是让一个固定 Batch 必须整体开始、整体结束。

因此同一个 Engine Step 的工作集合可能包含不同请求的不同阶段（实际组合受调度策略、模型执行路径、Chunked Prefill 和配置限制）。Scheduler 需要综合考虑：

- 本轮 Token budget；
- 每个请求还需要处理多少 Prompt Token 或 Decode Token；
- KV Cache 是否有足够 Block / Slot；
- 请求是否已经结束或被取消；
- 当前执行配置允许的批处理形态。

这也是为什么不能把 vLLM Scheduler 简化成“FIFO 队列取一个请求执行到底”。它持续对请求集合进行批处理决策，并与 KV Cache Manager 协作管理显存资源。

## A.5 面向 Linux 内核 / 系统软件工程师的概念映射

下面的对照用于建立直觉，不表示两套系统在实现上完全相同。

| vLLM 组件 / 机制 | 可类比的系统软件概念 | 相似点 | 不能混淆的地方 |
|---|---|---|---|
| HTTP Router / Serving | 网络服务入口、协议栈上层服务 | 接收外部请求、校验协议、组织响应 | 不负责底层 GPU 推理 |
| `AsyncLLM.generate()` | 异步 API / Future / 协程任务 | 调用方可以异步等待或逐步消费结果 | Python async 不是创建一个 Linux 内核线程；协程调度与线程调度不同 |
| Engine Core 输入队列 | 消息队列、工作队列 | 生产者提交消息，消费者循环处理 | 队列消息不等于已经开始模型计算 |
| `run_busy_loop()` | 事件循环 / Worker 主循环 | 持续推进系统状态、消费输入、触发工作 | 不是每个请求独占的线程主函数 |
| Scheduler | 面向推理请求的工作调度器 | 选择本轮工作集合、控制预算、维护状态 | 不是 Linux CFS，也不是 CPU 线程到 CPU 核的调度 |
| Token budget | 批处理配额 / 工作量预算 | 限制单轮处理量，平衡吞吐与延迟 | 不是简单的 CPU 时间片 |
| KV Cache Manager | 内存池 / 页块分配器 / 缓存资源管理 | 管理块、映射、分配与释放 | 管理的是模型 Attention 的 K/V 缓存，不是普通进程虚拟内存页表 |
| KV Cache Block | 固定粒度资源块 | 便于按块分配、复用和管理碎片 | Block 的逻辑映射与 GPU 物理存储布局由 vLLM 实现和模型配置决定 |
| `GPUModelRunner` | 设备执行后端 / 驱动执行封装 | 将上层工作转换为设备可执行输入并发起执行 | 它不是 GPU 驱动本身，也不是模型算法本身 |
| Transformer Forward | 数值计算内核流水 | 由一系列算子组成，执行矩阵乘、Attention 等 | 与操作系统调度循环是不同层次的问题 |
| CUDA / GPU Kernel | 设备侧并行计算任务 | 在 GPU 上执行具体并行算子 | Python 函数调用不等于 GPU Kernel 已同步执行完成；存在异步提交和同步边界 |
| `Sampler` | 决策 / 选择阶段 | 根据计算结果和策略选择下一项 | 不是模型前向本身；logits 先产生，Token 再被选择 |
| Output Handler | 后台消费者 / 完成回调处理 | 消费执行结果、更新请求状态、通知等待方 | 与 Engine Core 执行路径可并发，不应假定严格串行 |
| `RequestOutputCollector` | 请求级消息缓冲 / Future 结果通道 | 把结果关联到对应请求并供调用方消费 | 它不是整个系统唯一的全局执行队列 |
| Detokenizer | 协议 / 数据格式解码器 | 将内部编码表示转成外部可读表示 | 不是 Embedding 的逆矩阵运算 |

### A.5.1 三种“异步”不要混为一谈

1. **Python 协程异步**：例如 `async def`、`await`、异步生成器，描述协程如何挂起和恢复。它不必然意味着创建新线程。
2. **后台任务 / 并发消费者**：例如 AsyncLLM 的输出处理任务，负责在后台持续处理 Engine Core 输出。它与请求级协程之间通过队列 / Collector 等机制协作。
3. **GPU 异步执行**：CPU 侧可能把工作提交到 GPU Stream，GPU 之后执行 Kernel；CPU 与 GPU 的同步点由具体执行路径决定。Python 代码从某个调用返回，不应被直接等同为 GPU 所有计算都已经完成。

同样，Future 表示一个尚未完成或已完成的异步结果句柄 / 状态抽象；它不等同于 Linux 线程本身。线程是执行资源，协程是可挂起的执行单元，Future 是异步结果的表示与协调机制。

### A.5.2 三条并行观察线

阅读代码时，建议始终把同一请求拆成三条相互关联的线：

```text
控制流（谁推进状态）
HTTP → Serving → AsyncLLM → Engine Core → Scheduler → Engine Step

数据流（数据变成什么）
JSON → Messages → Template Text → Token IDs → Embedding / Hidden States
     → logits → Token IDs → Text → SSE / JSON

资源流（资源如何申请和释放）
请求进入 → Scheduler 选择 → KV Block 分配 / 映射 → GPU 读写 KV
         → 请求完成 / 取消 → KV 资源回收（具体时机依实现路径）
```

只跟控制流容易忽略 Token 和 Tensor 的形态变化；只看模型计算容易忽略请求队列、调度与资源生命周期；只看 KV Cache 则容易忽略它必须与请求进度、Token 位置和模型执行计划保持一致。

## A.6 本附录的关键结论

1. 一个 Chat 请求不是“字符串直接送进 GPU”。它先经过 HTTP 解析、消息渲染和 Tokenization，形成 Token ID 及相关元数据。
2. Tokenizer 输出的是整数 Token ID；Embedding 层在模型前向中把 Token ID 映射为向量。两者分属不同阶段。
3. Prefill 是对初始 Prompt（可能分块）执行模型前向，并建立 Prompt 对应的 KV Cache；Decode 是后续逐步处理新 Token、读取历史 KV 并追加当前 K/V 的过程。
4. Sampler 根据 logits 选择新 Token ID；Detokenizer 再把 Token ID 转成文本。文本不是从 Embedding 向量直接逆变换出来的。
5. Scheduler 管理请求和 Token 工作量；KV Cache Manager 管理 Attention K/V 的缓存资源；GPU Model Runner 组织设备执行；Output Handler 异步消费结果。这些模块的职责不能混为一谈。
6. 前文 21 步是端到端逻辑主链，不意味着单线程严格串行执行。请求级异步生成、Engine Core 调度执行和后台输出处理之间存在并发与流水化关系。

**最终记忆图：**

```text
用户文本
  ↓ HTTP JSON
Chat messages
  ↓ Chat Template / Renderer
模板化上下文
  ↓ Tokenizer
Token IDs（整数序列）
  ↓ Embedding（模型前向的一部分）
Embedding Vectors（浮点张量）
  ↓ Prefill：Transformer 处理 Prompt，写入 KV Cache
logits
  ↓ Sampler
第一个生成 Token ID
  ↓ Decode 循环：读取历史 KV、计算新 Token、追加 KV、采样下一个 Token
更多 Token IDs
  ↓ Detokenizer
增量文本
  ↓ AsyncLLM / Serving / Router
SSE 流式响应或 JSON 完整响应
  ↓
客户端
```

> 说明：本附录为概念与数据流解释，具体函数内部调用、张量布局、并行执行方式和资源释放时机仍应以固定版本源码为准。不要把示意 Token ID、张量形状或简化流程图当成代码中的字面变量或所有配置下都成立的唯一执行路径。
