# vLLM V1：从接收到一个用户 Prompt 到最终输出的完整执行流程

> **源码版本**：`hanhui790127/vllm-v0.35.0-study`\
> **固定 Ref / Tag**：`v0.35.0-study`\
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

``` mermaid
flowchart TD
    A["① 用户发送 Prompt<br/>HTTP POST /v1/chat/completions"]
    B["② API Router<br/>create_chat_completion()"]
    C["③ Chat Serving<br/>OpenAIServingChat.create_chat_completion()"]
    D["④ 请求渲染<br/>render_chat_request()"]
    E["⑤ OnlineRenderer<br/>render_chat()"]
    F["⑥ 生成 EngineInput<br/>Chat Template / Tokenization / 多模态预处理"]
    G["⑦ AsyncLLM.generate()"]
    H["⑧ AsyncLLM.add_request()"]
    I["⑨ InputProcessor<br/>process_inputs()"]
    J["⑩ AsyncLLM._add_request()"]
    K["⑪ EngineCore 请求入口<br/>EngineCore.add_request()"]
    L["⑫ EngineCore 主循环<br/>run_busy_loop()"]
    M["⑬ 输入队列处理<br/>_process_input_queue()"]
    N["⑭ 客户端请求分发<br/>_handle_client_request()"]
    O["⑮ Scheduler.add_request()"]
    P["⑯ Scheduler.schedule()"]
    Q["⑰ KV Cache 管理<br/>KVCacheManager.allocate_slots()"]
    R["⑱ EngineCore.step()"]
    S["⑲ GPUModelRunner.execute_model()"]
    T["⑳ Input Preparation<br/>输入张量与 Attention Metadata"]
    U["㉑ Transformer Forward<br/>模型前向计算 / logits"]
    V["㉒ GPUModelRunner.sample_tokens()"]
    W["㉓ Sampler.__call__()<br/>采样得到 Token ID"]
    X["㉔ ModelRunnerOutput"]
    Y["㉕ Scheduler.update_from_output()"]
    Z{"㉖ 请求是否完成？"}
    AA["㉗ 继续下一轮调度<br/>Scheduler.schedule()"]
    AB["㉘ EngineCore 输出处理<br/>_process_engine_step()"]
    AC["㉙ AsyncLLM 输出后台任务<br/>_run_output_handler()"]
    AD["㉚ OutputProcessor.process_outputs()"]
    AE["㉛ IncrementalDetokenizer.update()"]
    AF["㉜ RequestOutputCollector<br/>将结果放入请求输出队列"]
    AG["㉝ AsyncLLM.generate() yield"]
    AH["㉞ Chat Stream / Full Generator"]
    AI["㉟ HTTP 响应<br/>StreamingResponse / JSONResponse"]
    AJ["用户收到生成文本"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
    J --> K
    K --> L --> M --> N --> O --> P
    P --> Q --> R --> S --> T --> U --> V --> W --> X --> Y --> Z
    Z -- "未完成" --> AA --> P
    Z -- "已完成 / 产生可交付输出" --> AB
    AB --> AC --> AD --> AE --> AF --> AG --> AH --> AI --> AJ
```

### 2.1 如何正确理解这张图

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
    与不同执行路径](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2027-L2075)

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

下表按照一次请求的逻辑执行顺序组织，适合配合 OpenGrok 或 GitHub Blob
页面逐个阅读。

  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
               顺序 模块              核心函数 / 组件                        主要功能                         源码
  ----------------- ----------------- -------------------------------------- -------------------------------- ------------------------------------------------------------------------------------------------------------------------------------------------------
                  1 API Router        `create_chat_completion()`             接收 HTTP Chat                   [api_router.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39-L79)
                                                                             请求并选择响应类型               

                  2 Chat Serving      `render_chat_request()`                将 Chat 请求交给 Renderer 渲染   [serving.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L251-L270)

                  3 Renderer          `OnlineRenderer.render_chat()`         Chat Template、输入预处理和      [online_renderer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py#L237-L332)
                                                                             Tokenization                     

                  4 AsyncLLM          `generate()`                           异步生成接口                     [async_llm.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702-L772)

                  5 AsyncLLM          `add_request()`                        输入处理并登记请求               [async_llm.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396-L552)

                  6 InputProcessor    `process_inputs()`                     规范化 Engine 输入               [input_processor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py#L362-L430)

                  7 AsyncLLM          `_add_request()`                       向 Engine Core 提交请求          [async_llm.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553-L572)

                  8 Engine Core       `add_request()`                        接收并登记请求                   [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520-L560)

                  9 Engine Core       `run_busy_loop()`                      驱动 Engine 主循环               [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1708-L1718)

                 10 Engine Core       `_process_input_queue()`               处理客户端输入队列               [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1731-L1750)

                 11 Engine Core       `_handle_client_request()`             分发客户端请求                   [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1870-L1885)

                 12 Scheduler         `add_request()`                        将请求加入调度器                 [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2971-L3005)

                 13 Scheduler         `schedule()`                           生成本轮调度计划                 [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L693-L850)

                 14 KV Cache          `allocate_slots()`                     分配 KV Cache Block / Slot       [kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L391-L460)

                 15 Engine Core       `step()`                               连接调度、执行、采样和状态更新   [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656-L700)

                 16 GPU Model Runner  `execute_model()`                      准备输入并执行模型前向           [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1734-L1770)

                 17 GPU Model Runner  Input Preparation                      准备张量与 Attention Metadata    [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1800-L2025)

                 18 GPU Model Runner  Transformer Forward                    执行模型前向计算                 [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2027-L2075)

                 19 GPU Model Runner  `sample_tokens()`                      组织采样过程                     [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2127-L2195)

                 20 Sampler           `Sampler.__call__()`                   根据 logits 和采样参数选择 Token [sampler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/sample/sampler.py#L120-L180)

                 21 Scheduler         `update_from_output()`                 更新请求进度和完成状态           [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L2226-L2310)

                 22 Engine Core       `_process_engine_step()`               处理 Engine Step 结果            [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L1769-L1779)

                 23 AsyncLLM          `_run_output_handler()`                后台获取并处理 Engine 输出       [async_llm.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L820-L900)

                 24 OutputProcessor   `process_outputs()`                    更新请求状态并构造输出           [output_processor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L707-L835)

                 25 Detokenizer       `update()`                             将 Token ID 增量解码为文本       [detokenizer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/detokenizer.py#L129-L183)

                 26 Output Collector  `RequestOutputCollector`               暂存并交付请求级输出             [output_processor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/output_processor.py#L51-L97)

                 27 Chat Serving      `chat_completion_stream_generator()`   组织 SSE 流式响应                [serving.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L449-L520)

                 28 Chat Serving      `chat_completion_full_generator()`     组织完整 JSON 响应               [serving.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py#L917-L1065)

                 29 API Router        `StreamingResponse` / `JSONResponse`   返回 HTTP 响应                   [api_router.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py#L39-L79)
  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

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

``` text
HTTP API
  ↓
OpenAI Serving / Renderer
  ↓
AsyncLLM / InputProcessor
  ↓
Engine Core
  ↓
Scheduler  ↔  KVCacheManager
  ↓
GPU Model Runner
  ↓
Transformer Forward
  ↓
Sampler
  ↓
Scheduler 状态更新
  ↓
OutputProcessor / Detokenizer
  ↓
RequestOutputCollector
  ↓
Chat Serving
  ↓
HTTP Response
```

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
