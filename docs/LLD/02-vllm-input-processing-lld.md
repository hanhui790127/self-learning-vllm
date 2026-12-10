# vLLM V1：Input Processing 输入处理系统详细设计（LLD）

> 对应 HLD：[`02. input-processing`](https://hanhui790127.github.io/self-learning-vllm/HLD/02-input-processing/)  
> 前序 LLD：[`00 整体系统架构`](00-vllm-overall-system-architecture-lld.md) · [`01 Entrypoints`](01-vllm-entrypoints-lld.md)  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 本文范围：Serving → OnlineRenderer / Renderer → Tokenizer / 多模态 Processor → EngineInput → InputProcessor → EngineCoreRequest → AsyncLLM 提交边界。

## 0. 本篇目标与源码核验边界

本篇承接 01 Entrypoints。上一篇的终点是 Serving Handler 将请求交给 `engine_client.generate()`；本篇继续回答：**传入 generate 的到底是什么输入？原始 Chat Messages 如何变成模型输入？输入如何规范化为 EngineCoreRequest？异步输入处理究竟在哪个线程/执行器中运行？**

需要先明确本篇不是模型执行章节。本文不深入 Scheduler、KV Cache Block 分配、GPU Worker 或 Model Runner；这些组件消费的是已经进入 Engine Core 的请求。本篇重点在输入表示转换和请求契约建立。

### 0.1 源码定位原则

- 所有源码链接固定到 `v0.35.0-study` 分支，不混用上游 `main`、其他 tag 或其他 fork 的行号。
- 本次环境无法直接 clone 目标仓库，也无法逐行读取该分支所有 Blob 文件，因此**不虚构行号和未确认的内部 helper 名称**。关键符号给出目标分支文件级链接；读者可在本地 checkout 后用 `rg -n` 复核。
- 文中把 HLD 明确列出的函数作为入口线索；对实现细节若尚未逐行确认，会明确标注为“阅读时核验”，不把架构推断伪装成源码事实。
- 箭头需要区分：函数调用、对象/数据传递、异步任务或执行器提交。跨阶段箭头不自动表示同一线程中的同步调用。

### 0.2 本篇核心结论先行

输入处理不是 `tokenizer.encode(text)` 这么简单，而是两层转换：

1. **Renderer 层**：把 API 语义输入（messages / prompt / media parts）渲染为 `EngineInput`。这里涉及 Chat Template、Tokenizer、Parser 和多模态处理。
2. **InputProcessor 层**：把 `EngineInput` 与 Sampling/Pooling 参数、请求 ID、LoRA、优先级、DP/trace 等上下文规范化为 `EngineCoreRequest`。

`EngineInput` 与 `EngineCoreRequest` 是两个不同抽象层的对象。前者描述“模型输入是什么”，后者描述“Engine 要接收并管理的请求是什么”。

![Input Processing 系统边界](assets/11-input-processing-boundary.svg)

## 1. 子系统边界：输入处理在请求链路中的位置

```text
Client / SDK
  → HTTP Router / Protocol Request
  → OpenAIServingChat
  → render_chat_request()
  → OnlineRenderer / Renderer
  → EngineInput
  → AsyncLLM.add_request()
  → InputProcessor.process_inputs(_async)
  → EngineCoreRequest
  → OutputProcessor 登记请求
  → EngineCoreClient.add_request_async()
  → Engine Core（下一篇）
```

这里有一个容易混淆的边界：Chat Serving 可能调用 `render_chat_request()` 取得渲染结果，再调用 Engine Client；而 AsyncLLM 对不同输入形态仍可能执行不同的输入处理分支。已经渲染的 `EngineInput` 与原始 Prompt 不应被当成同一种输入。

| 层次 | 核心对象 | 输入 | 输出 | 本层不负责什么 |
|---|---|---|---|---|
| Serving | `OpenAIServingChat` | OpenAI Chat 请求 | 渲染调用及请求上下文 | 不负责 GPU 执行 |
| Online Renderer | `OnlineRenderer` | messages、template/tool 参数 | Conversation / EngineInput | 不负责 Engine 调度 |
| Renderer | Renderer 实例 | 文本、token、媒体输入 | EngineInput 变体 | 不负责请求生命周期管理 |
| InputProcessor | `InputProcessor` | EngineInput/Prompt + params | `EngineCoreRequest` | 不负责决定本轮 batch |
| AsyncLLM | `AsyncLLM` | EngineCoreRequest 或可处理输入 | 请求提交与输出流关联 | 不负责具体 KV Block 分配 |

## 2. 关键对象与数据契约

### 2.1 从外部输入到内部请求的对象演进

| 对象/概念 | 所属层 | 主要含义 | 阅读时要确认 |
|---|---|---|---|
| Chat Messages | API / Serving | 角色消息、文本或结构化 content parts | role、content、tools、template kwargs 如何传递 |
| Prompt | 输入 API | 原始字符串、Token IDs 或更复杂的 prompt 表示 | 是否已经 tokenize，是否包含多模态载荷 |
| Conversation | Renderer 侧 | 渲染前后对话上下文的结构化表示 | 是否保留角色、工具与历史信息 |
| `EngineInput` | Renderer 输出 | 模型输入表示；可以是 token、embedding 或 multimodal 形式 | `type` 分支与字段约束 |
| Sampling/Pooling Params | 请求控制参数 | 生成或 pooling 行为参数 | 是否 clone、默认值和验证时机 |
| `EngineCoreRequest` | Engine 接口 | Engine Core 接收的规范化请求 | prompt、params、request_id 和上下文元数据 |

### 2.2 EngineInput 不是 `list[int]`

文本输入的常见形式可以包含 `prompt_token_ids`，但不能因此把整个输入契约缩减成整数数组。Renderer 可能输出 token 输入，也可能承载 embedding 或多模态 payload。不同模型能力和输入任务决定了有效字段集合。

![EngineInput 输入契约](assets/14-engineinput-contract.svg)

**关键判断：** `EngineInput` 描述输入内容和模型输入表示；请求 ID、到达时间、优先级、LoRA、trace headers 等请求级控制信息是在规范化/请求构造阶段与输入关联的，不应全部塞进“Token IDs”概念中。

## 3. Serving 层入口：`render_chat_request()`

源码：[`vllm/entrypoints/openai/chat_completion/serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)

上一篇已分析 `OpenAIServingChat` 的 API 职责。本篇只沿着它进入输入处理的那条边界继续。

### 3.1 入口职责

`render_chat_request()` 是 Chat Serving 进入渲染路径的关键入口。按 HLD 的职责边界，它负责把请求中的消息、模板相关参数和工具信息交给 OnlineRenderer / Renderer，并接收渲染结果。

它不等同于 tokenizer 调用，原因是 Chat 渲染还可能涉及：

- Chat Template 的选择和模板参数整理；
- tools / tool_choice 等工具相关信息；
- 多模态 content parts 的解析与传递；
- 模型特定的消息格式、Parser 或 Harmony 路径；
- 渲染结果与后续请求参数之间的关联。

### 3.2 需要沿源码确认的调用契约

| 核验点 | 要回答的问题 | 推荐观察方式 |
|---|---|---|
| 入参 | `render_chat_request()` 收到哪些 request/config 参数？ | 查看签名和调用点 |
| Renderer 选择 | Serving 持有的是哪个 OnlineRenderer 实例？ | 搜索 renderer 属性初始化和引用 |
| 模板参数 | request kwargs 与模型默认 kwargs 如何合并？ | 追踪传入 `render_chat()` 的 kwargs |
| 错误 | 渲染失败如何转换成 API 错误响应？ | 查看异常捕获与 ErrorResponse 分支 |
| 返回 | 返回的是 Conversation、EngineInput 还是带错误的结果？ | 查看返回类型与调用方解包 |

不要仅根据方法名推断它只返回一个 token list。请以目标分支签名为准。

## 4. OnlineRenderer：在线 Chat 输入的协调层

源码：[`vllm/renderers/online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py)

`OnlineRenderer` 的定位是在线服务场景下的渲染协调器。它把 OpenAI 风格的消息输入转交给 Renderer 处理，并协调模型模板、工具、Parser、多模态输入及最终 EngineInput 的构造。

### 4.1 `OnlineRenderer.render_chat()` 主流程

建议按以下顺序读：

1. **请求输入检查**：确认消息结构、模型支持的对话格式和请求级渲染参数。
2. **模板上下文准备**：选择默认/请求级 Chat Template，整理模板 kwargs 和工具定义。
3. **模型格式分支**：检查是否进入 Harmony 或非 Harmony 的模型路径；不能假设所有模型走同一套模板逻辑。
4. **Renderer 预处理**：调用 Renderer 的 Chat 预处理/渲染能力，形成消息序列和输入表示。
5. **Token / Media 转换**：文本分支产生 Token IDs；多模态分支准备媒体数据和关联元信息。
6. **Parser 协作**：在适用模型路径中处理工具/结构化输出相关配置；Parser 与 Template 的职责不同。
7. **返回结果**：将渲染后的 Conversation 与 EngineInput 等结果交给 Serving/后续请求路径。

![Chat Template 与 Tokenizer 流程](assets/12-chat-template-tokenizer-pipeline.svg)

### 4.2 Template 与 Parser 不应混为一谈

| 组件 | 主要职责 | 不等价于 |
|---|---|---|
| Chat Template | 将角色消息组织成模型约定的序列化上下文 | Tokenizer |
| Tokenizer | 将文本映射成 Token IDs | Chat Template |
| Tool Definitions | 描述可用工具及其参数 schema | 模型已经执行工具 |
| Parser | 识别/解释模型协议或结构化输出 | Template 的简单字符串替换 |
| Renderer | 协调输入预处理并形成 EngineInput | Engine Scheduler |

Tool Calling 的输入构造与输出解析是相互关联但不同的阶段。本篇只讨论输入侧工具定义如何进入模板/Parser 上下文；模型输出如何被解析属于输出/Serving 专题。

### 4.3 `render_chat_async()` 与同步渲染路径

HLD 指出 Renderer 侧存在 `render_chat_async()` 一类异步渲染入口。阅读时应确认：

- 该 async 方法是否只是包装同步逻辑，还是自身包含异步 I/O；
- 内部是否通过 Renderer executor 处理 CPU 密集/阻塞预处理；
- 异常是否原样传播，还是转换成渲染错误对象；
- 调用方是否必须等待渲染完成才能构造 EngineInput。

**不要把 `async def` 直接解释成“自动开线程”。** 具体线程/Executor 语义要继续追踪 `make_async()` 和 `run_in_executor` 等实际实现。

## 5. Chat Template：消息结构如何线性化

Chat Template 的目标是把结构化消息转换成模型训练/推理时约定的序列。不同模型的消息边界、角色标记、结束标记、工具调用格式和 assistant generation prefix 可能完全不同。

示意输入：

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain Linux scheduling."},
]
```

概念性输出（非某个模型的真实 token）：

```text
<system marker>You are a helpful assistant.<message end>
<user marker>Explain Linux scheduling.<message end>
<assistant generation prefix>
```

### 5.1 模板配置的来源层次

实际阅读时至少区分：

- 模型加载/服务启动阶段得到的默认模板；
- API 请求中允许覆盖或补充的模板参数；
- 是否允许请求携带自定义模板的安全/信任策略；
- 工具定义、tool choice 等参数；
- Template Engine 真正消费的最终 kwargs。

不要在文档中把“请求传入的模板参数”写成“请求一定能覆盖模板本身”。是否允许覆盖、何时拒绝不可信模板，需要检查目标分支的配置与验证逻辑。

### 5.2 Template 的输出不等于 Token IDs

Template 阶段通常先形成文本或模型协议表示，之后才进入 tokenizer；Harmony 类路径也可能直接按特定协议构造 Token 序列。因此应把“模板渲染结果”和“Tokenizer 输出”作为不同阶段记录。

## 6. Tokenizer：从文本到 Token IDs

Tokenizer 的核心职责是把渲染文本映射到模型词表对应的 Token ID 序列。它不负责决定请求排队顺序，也不管理 KV Cache。

```text
Rendered Text
   → tokenizer encode
   → prompt_token_ids = [t0, t1, ...]
   → EngineInput(token form)
```

### 6.1 Tokenizer 输入/输出边界

- 输入通常是渲染后的文本片段，而不是原始 JSON 请求对象。
- 输出是整数 Token ID 序列；Token 与字符/词语不存在一一对应关系。
- 特殊 Token、BOS/EOS、generation prefix 与模板控制符会影响最终序列。
- 某些路径可直接提供已有 Token IDs，避免重复文本 Tokenization。
- Token ID 复用不代表跳过全部校验，也不代表跳过多模态预处理。

### 6.2 `_reused_prompt_token_ids()` 的阅读价值

HLD 将 `_reused_prompt_token_ids()` 列为值得关注的复用逻辑。它代表一种输入路径：调用方已经持有 Token IDs，系统需要判断这些 IDs 是否可复用以及是否仍需执行其他输入处理。

源码阅读时要确认：

1. 复用数据从哪个参数/上下文进入；
2. 复用是否受纯文本输入条件约束；
3. 是否会因多模态 content、历史消息或模板处理而禁用；
4. 是否仍执行长度、模型输入和请求参数校验；
5. 复用后的 EngineInput 采用什么 `type` 和字段。

不要把 Token ID 复用与 Prefix Cache 混为一谈：前者是输入侧避免重复 tokenize；后者是 Engine/KV Cache 路径复用已计算的模型状态。

## 7. 多模态输入：文本分支与媒体分支

多模态输入让输入处理从“字符串到 Token IDs”扩展为“文本 token + 媒体 payload + 对齐元数据”的组合。

![多模态输入路径](assets/13-multimodal-input-path.svg)

### 7.1 图片路径

图片通常需要从 URL、编码载荷或已解码对象进入媒体处理路径，再由模型对应的视觉 Processor 处理尺寸、裁剪/patch 或其他模型特定表示。最终模型可能接收媒体特征、占位 token 与辅助元数据的组合。

本文不把所有模型统一描述成“图片变成一个 embedding”：不同视觉模型的图像切块、分辨率策略、patch 数量和特征组织方式不同。要以模型 Processor 和模型实现为准。

### 7.2 音频路径

音频输入可能对应转写、感知、语音理解或多模态对话等任务。输入侧必须保留任务标识、音频载荷及文本提示之间的关系。音频不是一个可以不经处理直接放进普通文本 prompt 的字段。

### 7.3 视频路径

视频输入可能需要抽取帧、处理时间戳、维护帧序列顺序，并把帧内容与文本指令组合。其输入契约不仅包含图像数据，还可能包含时间维度信息。

### 7.4 多模态 Processor Cache 与 KV Cache

| 维度 | 多模态 Processor / Feature Cache | KV Cache |
|---|---|---|
| 缓存内容 | 媒体预处理结果、特征或中间表示 | Attention Key / Value 状态 |
| 主要阶段 | 输入预处理/模型输入准备 | Prefill / Decode 执行 |
| 目的 | 减少重复媒体解码或预处理 | 避免重复计算历史 token 的 K/V |
| 主要管理边界 | Renderer / 多模态 Processor 相关组件 | KVCacheManager 与执行侧存储 |

两者生命周期和访问模式不同。后续 Engine Core / KV Cache 章节讨论的是后者。

## 8. EngineInput：Renderer 的输出契约

EngineInput 是 Renderer 和 Engine 请求规范化阶段之间的关键边界。它承载模型输入，而不是完整的请求生命周期状态。

![EngineInput 结构变体](assets/14-engineinput-contract.svg)

建议从三个方向理解它：

1. **输入类型**：token、embedding 或 multimodal 等不同输入形态。
2. **模型输入内容**：Token IDs、Embedding、媒体载荷或模型需要的其他结构。
3. **关联元数据**：输入类型/媒体位置/对齐信息等辅助字段。

### 8.1 已渲染输入与原始 Prompt 的分流

`AsyncLLM.add_request()` 的输入处理路径需要区分已渲染输入和原始 Prompt。当前 HLD/源码线索显示：

- 若输入是已经渲染的 EngineInput（例如 dict 且含 `type`），可以直接进入 `InputProcessor.process_inputs()` 的同步规范化路径；
- 若输入仍是原始 Prompt，则需要 Tokenization 和可能的多模态处理，在线路径通过 `process_inputs_async()` 避免阻塞事件循环；
- 若调用方直接传入 `EngineCoreRequest`，属于兼容/特殊路径，代码中有 deprecated warning，不能把它当作推荐的新输入方式。

这三个分支非常重要：**不是每个请求都会重新走 Chat Template，也不是每个请求都会重新 Tokenize。**

## 9. InputProcessor：构造 EngineCoreRequest

源码：[`vllm/v1/engine/input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)

`InputProcessor` 的职责是把输入内容和请求级参数整合成 Engine Core 可接收的请求对象。它位于 Renderer 输出与 Engine Core 请求入口之间。

### 9.1 初始化：`InputProcessor.__init__()`

HLD 的重点线索是 InputProcessor 初始化时接收 VllmConfig 和 Renderer。源码阅读要重点看：

- 模型配置与最大上下文长度如何取得；
- Renderer/tokenizer 如何被持有；
- Sampling/Pooling 参数 validator 如何构造；
- 输入预处理的同步函数如何包装为 async 入口；
- 异步处理使用哪个 Executor。

特别值得关注的一项实现线索是：`process_inputs_async` 通过 `make_async(self.process_inputs, executor=self.renderer._executor)` 形成可 await 的处理入口。这里 async wrapper 指向同一个同步处理函数，并显式指定 Renderer executor；它不是 Python 自动创建一个新线程。

### 9.2 `process_inputs()`：规范化主入口

`process_inputs()` 是同步输入规范化路径。它接收 request id、prompt/EngineInput、采样或 pooling 参数，以及请求级上下文，最终构造 EngineCoreRequest。

把它拆成四类工作理解更清晰：

| 工作类别 | 具体问题 | 结果 |
|---|---|---|
| 输入解析 | 当前输入是 token、embedding、multimodal 还是其他 prompt 形式？ | 得到统一输入字段 |
| 模型约束校验 | 输入是否符合模型能力、长度和任务约束？ | 非法输入在进入 Engine 前被拒绝 |
| 参数验证/规范化 | Sampling/Pooling 参数是否有效，是否需要补默认值/克隆？ | 可由 Engine 消费的 params |
| 请求元数据关联 | request id、arrival time、LoRA、priority、trace、DP rank、session/KV hints 等 | 形成完整请求上下文 |

> 具体校验项、调用顺序和字段名应以目标分支 `input_processor.py` 为准；本表是阅读分解，不把未核实的 helper 名称写成真实调用。

### 9.3 `EngineCoreRequest` 的意义

EngineCoreRequest 把“模型输入”和“请求控制上下文”合并成 Engine Core 的请求契约。它让 Engine Core 不必理解 HTTP Chat Messages、OpenAI protocol 字段或模板 kwargs。

这体现了一个重要的分层原则：**协议层负责 API 语义，Renderer 负责输入语义，InputProcessor 负责 Engine 请求契约。**

### 9.4 Request ID 的分配

HLD 将 `assign_request_id()` 列为关键输入处理入口。阅读时确认：

- 外部 request id 是否允许直接沿用；
- 何时生成内部 request id；
- streaming input 的外部 ID 与内部请求 ID 是否存在关联；
- OutputProcessor 如何使用同一 ID 关联输出队列。

请求 ID 不只是日志字段，它是 Engine 输出与前端请求 collector 关联的关键键。

![InputProcessor 规范化流程](assets/15-inputprocessor-normalization.svg)

## 10. 同步/异步路径与 Executor 边界

输入处理性能不仅取决于 tokenizer/processor 本身，也取决于这些操作运行在哪个执行上下文。

![同步与异步输入处理分支](assets/16-sync-async-input-processing.svg)

### 10.1 `make_async()` 的语义

不要把下面三个概念混为一谈：

- `async def`：定义协程函数；
- `await`：挂起当前协程，等待 awaitable 完成；
- Executor/thread pool：把同步函数实际提交到另一个执行上下文。

若异步包装内部只是直接调用同步函数，事件循环仍会被同步计算占用。只有当包装器显式通过 Executor 执行同步函数时，才有线程池任务调度。本分支的 InputProcessor 线索是使用 Renderer 的 executor。

### 10.2 为什么输入处理要避免阻塞事件循环

在线 API Server 同时服务多个请求。如果一个请求在事件循环线程内执行较重的 tokenization 或媒体预处理，其他请求的 coroutine 就可能无法及时推进，表现为排队延迟和 TTFT 增大。

将同步预处理提交到指定 Executor，可以让事件循环继续处理其他 I/O 和协程调度。但这不代表处理成本消失：

- Executor 有容量上限，可能发生排队；
- CPU 核数不足时线程仍会竞争；
- GIL 对纯 Python 代码的并行性仍有影响；
- native tokenizer / 图像解码库是否释放 GIL，取决于具体实现；
- 多模态数据可能有显著内存带宽和拷贝成本。

### 10.3 需要在目标分支核验的关键点

1. Renderer `_executor` 的创建位置、类型和生命周期；
2. `make_async` 实现是否使用 `loop.run_in_executor` 或等价机制；
3. 线程池最大 worker 数与任务队列策略；
4. 同步 `process_inputs()` 中哪些操作会实际触发 tokenizer / multimodal processor；
5. 取消 await task 时，已在线程池运行的函数是否能被中断（通常不能简单假设线程任务立即停止）。

## 11. AsyncLLM：输入处理与请求提交的协作

源码：[`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)

AsyncLLM 是在线请求生命周期的协调者。本篇只追踪输入处理相关部分，不展开完整 Engine Core 输出循环。

### 11.1 `generate()`：请求协程入口

`AsyncLLM.generate()` 是 API Server 启动在线生成请求的异步生成器入口。它的总体职责包括：

1. 调用 `add_request()` 建立请求；
2. 等待该请求对应的 RequestOutputCollector；
3. 逐项 yield RequestOutput；
4. 根据 `finished` 标记结束；
5. 若调用方取消或生成器关闭，触发请求 abort。

注意：`generate()` 返回的是 async generator，而不是已经生成完成的 list。Serving Handler 通过 `async for` 消费它。

### 11.2 `add_request()`：输入分支与请求登记

从现有源码线索可以把输入路径拆为以下分支：

**分支 A：传入 EngineCoreRequest**  
兼容路径。实现会发出 deprecated warning，并沿用该请求对象及其参数；不应把它作为推荐的 Renderer 使用方式。

**分支 B：传入已渲染 EngineInput**  
若输入是带 `type` 的已渲染输入结构，直接调用 `InputProcessor.process_inputs()` 做同步规范化，不必重新执行原始 Prompt 的阻塞预处理。

**分支 C：传入原始 Prompt**  
需要 Tokenization 和可能的多模态处理，调用 `await InputProcessor.process_inputs_async(...)`。这一分支是在线服务避免在事件循环内同步执行预处理的重要路径。

规范化完成后，AsyncLLM 会：

- 确保请求 ID 已分配；
- 启动/确保后台 output handler 已运行；
- 创建请求级 `RequestOutputCollector`；
- 把请求登记到 OutputProcessor；
- 调用 `engine_core.add_request_async(request)` 提交到 Engine Core。

![输入处理到 Engine 提交协作时序](assets/17-input-to-engine-sequence.svg)

### 11.3 为什么先登记 OutputProcessor，再提交 EngineCore

从协作语义看，前端需要在 Engine 可能产生输出之前，建立 request id 到输出 collector 的关联。这样 Engine 输出返回时，OutputProcessor 才能将输出路由到正确的请求队列。

这属于请求关联与竞态规避的关键点：若先让 Engine 开始产出，再建立前端请求映射，就会引入早到输出无法关联的风险。请在目标分支 `async_llm.py` 中核对登记与 `add_request_async()` 的实际顺序。

### 11.4 输出不是本篇的主线，但必须知道闭环

输入处理只负责请求进入 Engine。请求提交后，独立的 output handler 会从 EngineCore 读取输出，再交给 OutputProcessor，最终推入请求 collector；`generate()` 从 collector 读取并 yield 给 Serving Handler。

完整输出处理属于 Engine Core / Serving 后续专题，本篇只保留这条闭环用于解释请求 ID 和 collector 的用途。

## 12. 流式输入：与普通一次性 Prompt 的区别

当前 `AsyncLLM` 源码线索还包含 streaming input 分支：输入本身是一个 AsyncGenerator 时，会进入专门的 streaming input request 处理，而不是把整个输入当成一个普通 Prompt 一次性处理。

这类路径的设计关注点包括：

- 输入流可以逐块到达；
- 每个 chunk 可能带自己的 prompt 和可选 sampling params；
- 需要为整个 session 建立内部 request id 和输出 collector；
- 输入流结束时需要向 Engine 侧表达输入完成；
- 取消/异常时不能继续无限提交后续 chunk。

这不是普通 Chat Completion 默认路径。阅读时应把它视为 AsyncLLM 的扩展输入协议，不要混入常规 `render_chat_request → EngineInput` 主链路。

## 13. 错误、取消与资源生命周期

输入处理错误可以发生在多个位置：

| 阶段 | 典型问题 | 应观察的处理边界 |
|---|---|---|
| Serving / Protocol | 请求字段非法、协议结构不正确 | API validation / error response |
| Template | 模板缺失、模板参数不合法、模板不可信 | Renderer 返回错误或抛出异常 |
| Tokenizer | 输入无法编码、特殊 token 配置问题 | 输入处理异常传播 |
| Multimodal | 媒体解码失败、格式不支持、载荷异常 | Processor 异常与请求错误映射 |
| InputProcessor | 输入长度/类型/任务/参数不符合模型约束 | validation error，阻止请求提交 |
| Engine submit | Engine 已退出或提交失败 | Engine client 异常；清理已登记状态 |
| Request consumption | 客户端断开或 async generator 被取消 | `AsyncLLM.generate()` abort 路径 |

![输入错误与请求生命周期](assets/18-input-error-lifecycle.svg)

### 13.1 输入校验失败为什么不能进入 Engine

输入规范化阶段是 EngineCore 的边界保护层。若模型输入类型、参数或上下文不合法，应该在进入调度器前拒绝。否则错误会延迟到 Scheduler、Worker 或 Model Runner，增加定位难度，并可能导致无效资源占用。

### 13.2 取消不一定能中断正在运行的线程函数

如果 `process_inputs_async()` 将同步函数提交到线程池，取消等待该 awaitable 不应被误解为底层线程执行一定立即终止。线程任务能否取消取决于 Executor 和任务执行状态。阅读取消逻辑时，要区分：

- 取消调用方协程；
- 取消尚未开始的 Executor Future；
- 中断已经运行的同步函数；
- 阻止后续 Engine 请求提交。

这四件事不是同一个动作。

## 14. 主要协作流程总结

### 14.1 Chat 请求输入转换

```text
HTTP Chat Request
  → OpenAIServingChat.render_chat_request()
  → OnlineRenderer.render_chat()
  → Template / Tools / Parser
  → Renderer / Tokenizer / Multimodal Processor
  → Conversation + EngineInput
```

### 14.2 Engine 请求规范化

```text
EngineInput or Raw Prompt
  → AsyncLLM.add_request()
  → InputProcessor.process_inputs() / process_inputs_async()
  → model/input/params validation
  → request id + request metadata
  → EngineCoreRequest
```

### 14.3 请求提交与输出关联

```text
EngineCoreRequest
  → assign / confirm request id
  → start output handler
  → create RequestOutputCollector
  → OutputProcessor.add_request(...)
  → EngineCoreClient.add_request_async(...)
  → EngineCore output loop (next chapter)
  → OutputProcessor → collector → AsyncLLM.generate() yield
```

## 15. 核心函数与功能入口索引

| 顺序 | 函数/类 | 文件 | 本篇职责 | 核验状态 |
|---:|---|---|---|---|
| 1 | `OpenAIServingChat.render_chat_request()` | [`serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py) | Chat Serving 到 Renderer 的入口 | 文件级定位；行号待本地复核 |
| 2 | `OnlineRenderer.render_chat()` | [`online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py) | 在线 Chat 渲染协调 | 文件级定位；行号待本地复核 |
| 3 | `preprocess_chat()` | [`renderers/` 目录](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers) | Template/消息预处理相关路径 | 具体定义文件需按模型/版本定位 |
| 4 | `Renderer.render_chat_async()` | [`renderers/` 目录](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers) | 异步 Chat 渲染接口线索 | 具体实现需按当前 Renderer 确认 |
| 5 | Tokenizer encode / token ID reuse | [`renderers/` 目录](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers) | 文本到 Token IDs、已有 IDs 复用 | 不把不同 tokenizer 实现混为一谈 |
| 6 | `_reused_prompt_token_ids()` | [`online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py) | 已有 Token IDs 复用相关分支 | HLD 提供符号线索；行号待复核 |
| 7 | `InputProcessor.__init__()` | [`input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) | 初始化 Renderer、validator 和 async wrapper | 文件级定位；行号待本地复核 |
| 8 | `InputProcessor.process_inputs()` | [`input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) | 同步规范化并构造请求 | 文件级定位；行号待本地复核 |
| 9 | `InputProcessor.process_inputs_async()` | [`input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) | 通过 Renderer executor 异步执行输入处理 | 已有代码检索线索；行号待目标分支复核 |
| 10 | `InputProcessor.assign_request_id()` | [`input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) | 请求 ID 分配/关联 | 文件级定位；行号待本地复核 |
| 11 | `AsyncLLM.generate()` | [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 异步生成器与请求输出消费 | 文件级定位；行号待本地复核 |
| 12 | `AsyncLLM.add_request()` | [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 输入分支、规范化、请求登记与提交 | 文件级定位；行号待本地复核 |
| 13 | `AsyncLLM._add_request()` | [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 请求登记/Engine 提交的内部协作 | 文件级定位；行号待本地复核 |
| 14 | `AsyncLLM._add_streaming_input_request()` | [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 流式输入专用路径 | 文件级定位；行号待本地复核 |
| 15 | `EngineCoreClient.add_request_async()` | [`core_client.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py) | 规范化请求跨越 Engine 边界 | 后续 03 Engine Core 深入 |

> 本篇不提供猜测的行号。请在本地目标分支运行 `rg -n "def render_chat_request|def render_chat|def process_inputs|process_inputs_async|def add_request|def generate|assign_request_id|_add_streaming_input_request" vllm` 核验。

## 16. 性能分析：输入处理阶段的潜在瓶颈

| 瓶颈 | 可能表现 | 建议观测点 |
|---|---|---|
| Template 渲染 | 首 Token 延迟增加 | 模板执行耗时、模板复杂度 |
| Tokenizer | CPU 使用率高、请求排队 | tokenize 耗时、输入 token 数 |
| 多模态解码 | CPU/GPU 前处理耗时高、内存峰值上升 | 媒体解码时间、图片分辨率/帧数 |
| Executor 饱和 | async 请求仍出现输入排队 | 活跃 worker、任务等待时间 |
| 大型 payload 拷贝 | 内存带宽/延迟开销 | 对象大小、复制次数、生命周期 |
| 重复预处理 | 相同媒体反复解码 | Processor cache 命中情况 |
| 校验/规范化 | 大量短请求下固定开销显著 | 单请求 CPU 时间、参数构造成本 |

对 TTFT 的分析不能只看模型 Prefill。请求进入模型之前的 HTTP、Template、Tokenizer 和媒体预处理都属于 TTFT 前置成本。

## 17. 从 Linux 内核与网络开发视角理解

| Linux / 系统软件经验 | Input Processing 对应问题 | 类比边界 |
|---|---|---|
| 协议解析 | OpenAI Messages / 参数变成内部输入对象 | 用户态协议处理，不是内核协议栈 |
| skb / 分段数据组织（思想类比） | 多模态 content parts 与文本序列组合 | 数据结构不同，不是实际 skb |
| 用户态缓冲区 | Prompt、Token IDs、Embedding、媒体 payload | 生命周期与所有权要按 Python 对象/张量确认 |
| workqueue / thread pool | Renderer executor 运行同步输入处理 | 语义相似，不代表相同调度模型 |
| async I/O | 协程让出执行权、等待输入处理完成 | async 不天然等于并行 |
| DMA / 零拷贝分析 | 大媒体载荷的复制、解码和传递 | 不能仅凭引用传递就称为零拷贝 |
| 内存回收 | 请求结束后释放媒体与输入引用 | 不等于 KV Block 回收 |

对 Linux Kernel / RDMA 背景最值得追踪的是：输入 payload 在各阶段的所有权、是否发生复制、线程池背压，以及媒体数据如何从 API 层进入模型执行侧。后续可把这条链路与 KV Transfer / Prefill-Decode 分离的跨节点数据路径对比。

## 18. 本地源码验证与调试步骤

在 `vllm-v0.35.0-study` checkout 根目录执行：

```bash
# 确认分支与提交
git branch --show-current
git rev-parse HEAD

# 入口符号定义与调用点
rg -n "render_chat_request|render_chat\(" vllm/entrypoints vllm/renderers
rg -n "process_inputs|process_inputs_async|assign_request_id" vllm/v1/engine
rg -n "_reused_prompt_token_ids|render_chat_async|preprocess_chat" vllm/renderers
rg -n "process_inputs_async|engine_core.add_request_async|output_processor.add_request" vllm/v1/engine/async_llm.py

# 输入对象定义和引用
rg -n "EngineInput|EngineCoreRequest|prompt_token_ids|prompt_embeds" vllm
```

建议按以下断点顺序调试：

1. `OpenAIServingChat.render_chat_request()`：观察原始 messages 与模板 kwargs；
2. `OnlineRenderer.render_chat()`：观察模板/模型格式分支；
3. Renderer 的 `render_chat_async()` / 预处理函数：观察文本与媒体分支；
4. `InputProcessor.process_inputs()`：观察 EngineInput 到 EngineCoreRequest 的字段映射；
5. `InputProcessor.process_inputs_async()`：确认 executor/thread 上下文；
6. `AsyncLLM.add_request()`：观察 raw prompt / rendered input / EngineCoreRequest 三种分支；
7. `_add_request()`：观察 OutputProcessor 登记与 EngineCore 提交顺序。

## 19. 本篇结论与下一篇衔接

Input Processing 的主链路可以总结为：

- Serving 负责把 Chat 请求交给在线渲染入口；
- OnlineRenderer 协调模板、工具、Parser 和 Renderer；
- Renderer / Tokenizer / 多模态 Processor 形成模型输入表示；
- `EngineInput` 是渲染阶段的输入契约；
- `InputProcessor` 进行请求规范化与参数校验，形成 `EngineCoreRequest`；
- AsyncLLM 区分已渲染输入、原始 Prompt 和兼容请求对象，完成请求 ID 关联、OutputProcessor 登记和 EngineCore 提交；
- 异步输入处理是否进入线程池，取决于显式 Executor 包装，而不是 `async` 关键字本身。

下一篇对应 HLD 的 **03 Engine Core**：从 `EngineCoreRequest` 已经形成并提交开始，深入请求接收、请求状态管理、Engine Step、Scheduler/Executor 协作和输出反馈闭环。

## 参考源码

- [Chat Completion Serving](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)
- [Online Renderer](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py)
- [Renderers package](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers)
- [Input Processor](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)
- [AsyncLLM](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- [Engine Core Client](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py)
- [Engine Core](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
