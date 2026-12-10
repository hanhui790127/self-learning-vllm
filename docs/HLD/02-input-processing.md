# 02｜Input Processing：输入处理系统

> **文档定位：子系统 HLD + LLD**  
> 本篇研究用户输入如何变成 Engine Core 可处理的请求：Chat Template、Renderer、Tokenizer、多模态预处理、EngineInput、InputProcessor，以及同步/异步输入处理边界。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study) · `v0.35.0-study`

---

## 0. 本篇要解决的问题

用户提交给 vLLM 的通常不是模型可以直接执行的 Tensor，而是具有 API 语义的消息或 Prompt。例如 Chat 请求可能包含：

- `messages`：system/user/assistant/tool 等角色消息；
- 文本内容、工具调用和工具返回；
- 图片、音频、视频等多模态内容；
- Sampling Parameters、LoRA、请求 ID、优先级等请求元数据。

模型执行侧需要的是经过模板渲染、Tokenization、参数校验和结构规范化后的输入。因此 Input Processing 的核心任务是：

> 将上层 API / 用户语义输入转换为符合 Engine Core 请求契约的数据结构，并确保文本、多模态数据和请求参数之间保持正确关联。

![Input Processing 总体数据路径](assets/vllm-v1-input-processing-architecture.svg)

## 1. Input Processing 在端到端链路中的位置

```text
HTTP Chat Request
   |
   v
OpenAIServingChat
   |
   v
OnlineRenderer / Renderer
   |  Chat Template / Tokenizer / Parser / Multimodal Processor
   v
EngineInput
   |
   v
InputProcessor
   |  参数规范化 / 校验 / 请求对象构造
   v
EngineCoreRequest
   |
   v
AsyncLLM / Engine Core 请求提交
```

需要把两个阶段区分开：

| 阶段 | 主要职责 | 典型输入 | 典型输出 |
|---|---|---|---|
| 前端渲染阶段 | 将 Chat Messages / Prompt 转换为模型输入表示 | Chat Messages、模板参数、多模态内容 | Conversation、EngineInput |
| Engine 请求规范化阶段 | 校验并规范化 Engine 请求 | EngineInput / Prompt 表示、采样与请求参数 | EngineCoreRequest |

`EngineInput` 是前端渲染与 Engine 请求处理之间的重要边界对象；`EngineCoreRequest` 则是 Engine Core 侧使用的请求表示。不要把两者视为同一个数据结构。

## 2. Serving 层入口：render_chat_request()

**源码文件**：[`vllm/entrypoints/openai/chat_completion/serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)

在上一篇中，`OpenAIServingChat` 是 Chat Completion 的协议处理对象。其 `render_chat_request()` 将 Chat 请求交给 OnlineRenderer / Renderer 路径处理。

从职责上看，这一步会涉及：

- 确认请求对应的模型和渲染配置；
- 对请求字段和模板参数进行前置处理；
- 将 Chat Messages 及相关参数传给 Renderer；
- 接收渲染结果，并为后续 Engine 请求准备输入。

不要把 `render_chat_request()` 等同于 Tokenizer 的单一调用。Chat 渲染可能包含模板执行、工具定义处理、多模态内容解析和额外元数据构造。

## 3. OnlineRenderer 与 Renderer

**核心源码文件**：

- [`vllm/renderers/online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py)
- [`vllm/renderers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers)

`OnlineRenderer` 面向在线服务场景，负责协调 Chat 输入的渲染过程。Renderer 相关组件则承载更具体的模板、Tokenizer、Parser 和多模态处理逻辑。

阅读时建议围绕这些问题展开：

1. Chat Messages 如何转换成模板输入？
2. Chat Template 从哪里取得，模板参数如何合并？
3. Tool Definitions 如何传给模板或 Parser？
4. 模板执行后得到的文本如何 Tokenize？
5. 图片/音频/视频等多模态内容如何转换为模型输入特征？
6. 渲染结果如何封装为 `EngineInput`？

## 4. Chat Template：消息如何变成模型序列

Chat Template 解决的是“对话消息如何线性化为模型训练/推理时约定的输入格式”。不同模型的模板可能不同，不能假定所有模型都使用相同的角色标记或消息结束标记。

示意输入：

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain Linux scheduling."},
]
```

模板渲染后的文本仅作概念示意：

```text
<system marker>You are a helpful assistant.<message end>
<user marker>Explain Linux scheduling.<message end>
<assistant marker>
```

随后 Tokenizer 将模板文本映射为 Token IDs。实际特殊 Token、消息分隔符和 assistant generation prefix 由模型模板决定。

### 4.1 模板参数与工具定义

Chat 请求可能包含工具定义、工具选择策略、模板参数和信任模板相关配置。阅读源码时要区分：

- API 层接收到的原始参数；
- Serving 层整理后的模板参数；
- Renderer / Template Engine 实际消费的参数；
- Parser 解析出来的工具调用或结构化内容。

Tool Calling 不只是把一段工具 JSON 拼到 Prompt 末尾。模板格式、Parser 行为和模型输出约定共同决定工具调用的输入输出协议。

## 5. Tokenizer 与文本输入

Tokenizer 将渲染后的文本转换成 Token ID 序列。模型实际消费的是 Token ID（或模型支持的其他输入表示），而不是 Python 字符串。

概念示意：

```text
Chat Messages
   |
   v
Chat Template
   |
   v
Rendered Text
   |
   v
Tokenizer
   |
   v
Token IDs: [t0, t1, t2, ...]
```

要留意以下边界：

- Token ID 与文本字符不是一一对应关系；
- 一个词可能拆成多个 Token，一个 Token 也不一定对应一个完整词；
- BOS/EOS、特殊 Token 和模板控制标记会影响序列；
- Tokenizer 输出可能还伴随 offset、特殊 Token mask 或其他辅助信息；
- Prefix Cache / 已计算 Token 复用属于后续 Engine / KV Cache 路径，不要与 Tokenizer 缓存混淆。

## 6. 多模态输入处理

多模态输入使 Input Processing 不再是简单的“文本 → Token IDs”。

### 6.1 图片

图片内容通常需要经过解码、尺寸/分辨率处理、视觉 Processor 等步骤，最终形成模型视觉分支能够消费的输入特征或相关元数据。具体行为取决于模型架构和多模态 Processor。

### 6.2 音频

音频请求可能包含转写、感知、语音生成或混合任务。输入处理需要识别任务类型、音频载荷与文本提示之间的关系，并生成模型所需的输入表示。

### 6.3 视频

视频通常需要按时间维度抽取帧或构造多帧输入，并处理时间戳、帧顺序等信息。不要把视频简单理解成一个普通图片字段。

### 6.4 多模态数据与 KV Cache 的区别

| 项目 | 多模态 Processor / Feature Cache | KV Cache |
|---|---|---|
| 缓存对象 | 输入预处理结果、特征或中间数据 | Transformer Attention 的 Key / Value 状态 |
| 所在阶段 | 输入预处理/模型输入准备相关路径 | 模型 Prefill/Decode 执行路径 |
| 主要目的 | 避免重复解码或重复预处理 | 避免重复计算历史 Token 的 K/V |
| 管理边界 | 多模态输入处理组件 | KVCacheManager 与执行侧 KV 存储 |

两者都可能被称为 Cache，但缓存对象、生命周期和访问方式完全不同。

## 7. EngineInput：渲染阶段的输入契约

Renderer 输出的 `EngineInput` 是输入处理链路中的关键中间表示。它可能包含：

- Token IDs；
- Embedding 或其他模型输入形式；
- 多模态数据与相关元数据；
- 与输入对齐的辅助字段。

不要将 `EngineInput` 简化成 `list[int]`。文本模型的常见路径可能以 Token IDs 为主，但多模态模型和 Embedding 输入会扩展输入契约。

### 7.1 已有 Token IDs 的复用路径

某些输入路径可以直接提供 Token IDs，避免重复执行文本 Tokenization。阅读源码时可关注 `_reused_prompt_token_ids()` 一类逻辑，确认：

- 复用的 Token IDs 从哪里来；
- 它们是否已经包含模板控制 Token；
- 是否仍需执行长度、特殊 Token 或模型输入校验；
- 多模态内容是否仍需要独立处理。

复用 Token IDs 不意味着绕过整个 Input Processing。

## 8. InputProcessor：Engine 请求规范化

**源码文件**：[`vllm/v1/engine/input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)

`InputProcessor` 负责把上游输入进一步规范化为 Engine Core 使用的请求对象。阅读时重点关注以下职责：

| 关注点 | 说明 |
|---|---|
| 初始化 | 接收模型配置、Tokenizer/Renderer 相关依赖和请求处理配置 |
| `process_inputs()` | 同步处理输入并构造 Engine 请求表示 |
| 参数规范化 | 将不同输入形式整理成统一请求契约 |
| Sampling 参数校验 | 检查生成参数是否合法、是否与模型能力兼容 |
| LoRA 校验 | 校验请求引用的 LoRA 配置/标识 |
| Data Parallel 相关校验 | 处理请求路由或 DP Rank 约束（具体按版本实现） |
| 模型输入校验 | 检查 Token、Embedding、多模态输入等约束 |
| 请求对象构造 | 形成 `EngineCoreRequest` 或对应请求结构 |

`EngineCoreRequest` 是 Engine Core 接收请求时使用的规范化对象。它把输入内容与请求级控制信息放到 Engine 能够处理的结构中。

## 9. 同步与异步输入处理

输入处理可能有同步和异步两种调用形式。异步路径的价值在于让 CPU 侧输入处理与 Engine 的其他工作更好地重叠，而不是“async 关键字自动让 CPU 计算并行”。

### 9.1 `make_async()` 与 Executor

需要重点理解 `make_async()` 一类封装如何把同步函数包装成可 await 的接口，以及是否显式指定了 `executor`：

- 如果函数只是在当前事件循环中执行，`async` 本身不会自动创建线程；
- 如果通过 `run_in_executor` 或类似机制提交到线程池，才会发生线程池任务调度；
- 不同输入类型可能使用不同 Executor，例如普通输入处理与多模态处理可能分开配置；
- 线程池容量、任务排队和异常传播都会影响请求延迟。

### 9.2 `process_inputs_async()`

异步入口通常在同步输入处理逻辑之上提供 awaitable 包装或线程池执行能力。阅读时要确认真正执行函数体的线程/协程上下文，而不要只根据函数名中有 `async` 就认定它在后台线程执行。

### 9.3 AsyncLLM 中的请求提交

在 AsyncLLM 路径中，输入处理完成后，后续逻辑会创建/关联请求级输出收集机制，再将规范化请求提交给 Engine Core。阅读重点包括：

- 输入处理是在调用方协程、专门线程池还是其他任务上下文中执行；
- 请求 ID 如何关联输出 Collector；
- 请求提交与输出处理任务之间如何关联；
- 取消、异常和请求完成时 Collector 如何结束。

概念路径：

```text
AsyncLLM.generate(...)
   |
   v
InputProcessor.process_inputs_async(...)
   |
   v
EngineCoreRequest
   |
   v
RequestOutputCollector / request tracking
   |
   v
engine_core.add_request_async(...)
   |
   v
Engine Core
```

具体方法名和分支以当前 `async_llm.py`、`input_processor.py` 中的实现为准。

## 10. 输入处理完整流程图

![Input Processing 端到端流程](assets/vllm-v1-input-processing-flow.svg)

```text
Chat Messages / Prompt
        |
        v
OpenAIServingChat.render_chat_request()
        |
        v
OnlineRenderer.render_chat()
        |
        +--> Chat Template / Tool Parameters
        +--> Renderer / Tokenizer
        +--> Multimodal Processor
        |
        v
Conversation + EngineInput
        |
        v
InputProcessor.process_inputs()
        |
        +--> 参数校验
        +--> LoRA / DP / Model Input 校验
        +--> 请求元数据规范化
        |
        v
EngineCoreRequest
        |
        v
AsyncLLM / Engine Core 请求提交
```

## 11. 核心函数与源码索引

| 层次 | 函数/对象 | 主要职责 | 源码文件 |
|---|---|---|---|
| Serving | `OpenAIServingChat.render_chat_request()` | 将 Chat 请求交给渲染路径 | [`serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py) |
| Online Renderer | `OnlineRenderer.render_chat()` | 在线 Chat 渲染主入口 | [`online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py) |
| Renderer | `preprocess_chat()` | 处理消息、模板和输入预处理 | [`renderers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers) |
| Renderer | `renderer.render_chat_async()` | 异步渲染路径 | [`renderers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers) |
| Tokenizer | Tokenize / Token ID 复用逻辑 | 将文本变成 Token IDs 或复用已有 IDs | [`renderers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers) |
| Input Processor | `InputProcessor.__init__()` | 初始化输入规范化组件 | [`input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) |
| Input Processor | `process_inputs()` | 同步处理输入并构造请求 | 同上 |
| Input Processor | `process_inputs_async()` | 异步输入处理入口 | 同上 |
| AsyncLLM | `generate()` | 协调输入处理、请求提交和输出交付 | [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) |
| Engine Core | `add_request_async()` | 接收规范化请求 | [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |

> 重要：上表用于定位函数和文件。这里不提供未经当前 Blob 页面逐项复核的行号。若要添加行号，应在 `v0.35.0-study` 的 GitHub Blob 页面核对函数定义和直接调用点。

## 12. 常见概念误区

### 12.1 EngineInput 与 EngineCoreRequest

前者是 Renderer / 前端输入处理阶段形成的输入表示；后者是 Engine Core 侧接收的请求对象。二者处于不同抽象层。

### 12.2 async 不等于线程

`async def` 定义协程函数；`await` 让出控制权；它们本身不创建线程。只有显式提交到线程池/Executor 或创建独立任务，才会出现相应并发行为。

### 12.3 多模态 Processor Cache 不等于 KV Cache

一个缓存输入预处理结果或特征，另一个缓存模型 Attention 的 K/V 状态。二者用途和生命周期不同。

### 12.4 Chat Template 不等于 Tokenizer

Template 负责组织对话结构和特殊标记；Tokenizer 负责把文本映射到 Token IDs。两者可能在同一个 Renderer 流程中协作，但职责不同。

### 12.5 输入处理完成不等于模型已经开始计算

`EngineCoreRequest` 形成后，还需要请求提交、Engine Core 接收、Scheduler 调度、Executor 派发和 Worker 执行，才会进入模型计算。

## 13. 从 Linux 内核开发视角理解 Input Processing

| 系统软件概念 | Input Processing 中的对应问题 |
|---|---|
| 协议解析 | Chat Messages / API 参数转换为内部输入对象 |
| 数据包分段与重组（思想类比） | 多模态内容与文本消息的结构化组合 |
| 用户态缓冲区 | Prompt、Token IDs、Embedding 和多模态载荷 |
| 工作队列 | 输入预处理线程池 / Executor |
| 异步 I/O | 协程调度与请求处理重叠（语义并不等同） |
| 数据校验 | Token 数量、模型输入约束、Sampling 参数与 LoRA 校验 |
| 对象生命周期 | EngineInput、EngineCoreRequest 与输出 Collector 的创建/结束 |

最值得关注的不是“Python 代码如何调用 Tokenizer”，而是**输入对象如何跨越 API、Renderer、InputProcessor 和 Engine Core 边界**，以及每个阶段对数据所有权、校验和生命周期承担什么责任。

## 14. 建议源码阅读顺序

1. `vllm/entrypoints/openai/chat_completion/serving.py`：从 `render_chat_request()` 开始。
2. `vllm/renderers/online_renderer.py`：追踪 `OnlineRenderer.render_chat()`。
3. `vllm/renderers/`：查看 Renderer、Template、Tokenizer 和 Parser 的具体实现。
4. 多模态相关 Processor：跟踪图片/音频/视频载荷如何转换。
5. `vllm/v1/engine/input_processor.py`：理解 `process_inputs()` 与请求构造。
6. `vllm/v1/engine/async_llm.py`：看异步输入处理、请求提交和输出关联。
7. `vllm/v1/engine/core.py`：确认 `EngineCoreRequest` 如何进入 Engine Core。

## 15. 本篇总结

Input Processing 的核心不是单一 Tokenizer 调用，而是一条多阶段转换链：

- Serving 把 Chat 请求交给在线渲染路径；
- OnlineRenderer / Renderer 处理模板、Tokenizer、Parser 和多模态输入；
- 渲染阶段形成 `EngineInput`；
- InputProcessor 对输入与请求参数进行规范化和校验；
- 最终形成 `EngineCoreRequest`，交给 AsyncLLM / Engine Core 后续处理。

掌握这条边界后，下一步进入 **03｜Engine Core**：研究请求如何被接收、进入生命周期管理，并驱动一次次 Scheduler / Executor 执行循环。
