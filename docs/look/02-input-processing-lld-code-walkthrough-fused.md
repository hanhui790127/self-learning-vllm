# 02｜Input Processing：输入处理系统：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 02  
> **源码基准：** [hanhui790127/vllm-v0.35.0-study](https://github.com/hanhui790127/vllm-v0.35.0-study)，固定分支 `v0.35.0-study`  
> **融合原则：** 保留原始设计文档与源码走读文档的全部正文；在前部增加本章专属的设计—实现映射、执行链、状态 owner 与异步边界说明。  
> **阅读边界：** 本篇新增融合层不代表所有历史行号均已重新进行源码认证；本轮新增源码证据审计章节；未能从固定分支直接确认的行号继续降级为文件级链接。

## 0. 如何阅读本篇

本篇不是把 LLD 与代码走读简单并排。阅读顺序采用：**设计问题 → 子系统边界 → 运行时执行链 → 对象/状态变化 → 源码落点 → 原文证据**。

- **LLD 视角：** 回答为什么需要该子系统、职责边界在哪里、输入输出合同是什么、状态由谁拥有、有哪些资源与并发约束。
- **源码走读视角：** 回答固定版本中由哪些类/函数承载这些责任、执行顺序是什么、数据如何转换、返回值由谁消费。
- **融合视角：** 将设计责任映射到真实执行路径，并区分直接函数调用、队列/IPC 交接、Future 等待和设备异步执行。

原始 LLD 与源码走读正文均在文末附录完整保留。融合正文负责建立两份材料之间的映射，不以摘要替代原文。

## 1. 本章设计问题与系统定位

**本章核心问题：** API 收到的 messages / prompt / multimodal payload，经过哪些规范化步骤才能成为 EngineCore 能处理的输入对象？

**设计关注点：** 解释外部文本、Chat Template、Tokenizer、Parser 与多模态数据如何逐层变换为 EngineInput，并说明在线 renderer 与引擎输入处理之间的职责边界。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **协议输入** | Serving request model | messages、prompt、sampling 与 multimodal 参数 |
| **模板渲染** | OnlineRenderer / Renderer | 角色、模板变量、工具调用结构 |
| **文本编码** | Tokenizer | 文本到 token IDs、特殊 token 语义 |
| **多模态处理** | Processor / modality parser | 图片、音频、视频等 payload 的处理与占位关系 |
| **输入规范化** | InputProcessor | 长度、字段、类型和内部数据契约 |
| **引擎交接** | EngineInput / EngineCoreRequest | 将外部输入转成运行时可消费的请求对象 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. Serving handler 接收外部 Chat / Completion 请求
2. render_chat_request 等入口完成协议层输入整理
3. OnlineRenderer 协调 template、parser、tokenizer / processor
4. Chat Template 将消息角色、内容和工具定义组织成模型输入文本结构
5. Tokenizer / multimodal processor 生成 token IDs 与多模态数据
6. InputProcessor 统一校验、规范化并构造 EngineInput / EngineCoreRequest 所需字段
7. AsyncLLM 将规范化输入交给 Engine Client
8. EngineCore 接收内部请求并创建调度侧 Request

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** 本章关注的是输入对象的构造与所有权转移，不是 Scheduler 的运行状态。应逐项区分原始 messages、rendered prompt、token IDs、多模态 payload、EngineInput 和 EngineCoreRequest；这些对象并非简单的同一对象改名。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

Renderer/Tokenizer 可能涉及 CPU 计算与多模态 processor；异步 API 路径可能将输入规范化和 Engine 请求提交拆成不同阶段。需要按真实调用路径确认哪些步骤在 API handler 协程内完成，哪些由后台组件执行。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 Chat Template 与 Tokenizer 混为一个步骤
- 把 token IDs 当作全部多模态输入
- 把 EngineInput 简化成 list[int]
- 把输入规范化与 Scheduler.add_request 混为一层

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/entrypoints/openai/chat_completion/serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)
- [`vllm/renderers/online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py)
- [`vllm/v1/engine/input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)
- [`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- [`vllm/renderers`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers)
- [`vllm/v1/engine/core_client.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core_client.py)
- [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 源码证据审计：输入转换与请求规范化主链路（固定分支核验）

> 本节以固定分支实际文件为证据。Renderer、InputProcessor、AsyncLLM 是不同职责层；不能把“输入预处理”“请求登记”“EngineCore 调度”合并成一个 `tokenizer` 步骤。

### 9.1 先明确两个不同的内部合同

| 抽象 | 语义 | 主要生产者 | 主要消费者 |
|---|---|---|---|
| `EngineInput` | 描述模型真正要接收的输入内容；可包含 token IDs、prompt embeddings 或多模态结构 | Renderer / OnlineRenderer，或上游已渲染客户端 | InputProcessor / AsyncLLM |
| `EngineCoreRequest` | 描述一次运行时请求，除模型输入外还携带 request ID、采样/Pooling 参数、到达时间、LoRA、优先级、DP/trace/session 等上下文 | `InputProcessor.process_inputs()`，或兼容的预构造路径 | EngineCoreClient / EngineCore |

所以 `EngineInput` 不是简单的 `list[int]`，`EngineCoreRequest` 也不是 `EngineInput` 的别名。它们处于不同层级：前者回答“输入是什么”，后者回答“引擎要如何管理这次请求”。

### 9.2 InputProcessor 初始化：Renderer 和多模态执行资源在这里关联

目标分支 `vllm/v1/engine/input_processor.py` 中 `InputProcessor.__init__()` 保存 `VllmConfig` 中与模型、缓存、LoRA、Scheduler、Speculative、Structured Outputs、Observability 等相关的配置；随后取得或创建 Renderer。

当模型支持多模态输入时，初始化路径还会通过 `MultiModalBudget` 获取多模态 encoder cache 相关限制，并记录是否跳过常规 prompt length check。这里的 encoder cache 是多模态编码资源管理概念，不是 Scheduler 的 KV Cache block pool。

初始化还建立两个异步执行入口：文本输入处理使用 `renderer._executor`，多模态输入处理使用 `renderer._mm_executor`。因此本实现不仅是“把 process_inputs 包一层 async”，还按输入类型区分执行资源。

源码：[`InputProcessor`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)。

### 9.3 `process_inputs_async()` 的真实分流依据是输入是否携带多模态数据

目标分支定义 `_has_multimodal_data(prompt)`：检查当前 prompt 是否包含 `multi_modal_data`，并递归检查 encoder / decoder prompt。`process_inputs_async(...)` 据此选择：

- 含多模态数据 → `_process_mm_inputs_async`；
- 否则 → `_process_text_inputs_async`。

随后等待选定的异步执行器函数完成，并返回 `EngineCoreRequest`。

这意味着 `async` 是接口协作形式，真正的 CPU 预处理工作由 `make_async` 包装的同步函数在指定 executor 中执行。它不是“每个 async 函数自动创建一个线程”，也不代表 tokenizer/processor 在 GPU 上执行。

源码：[`InputProcessor`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)。

### 9.4 `process_inputs()`：先校验，再区分已渲染输入与原始 Prompt

固定分支的规范化主入口 `InputProcessor.process_inputs(...)` 包含以下职责：

1. 校验 Sampling / Pooling 参数，并验证 LoRA 请求；
2. 检查 `data_parallel_rank` 是否落在当前有效 DP rank 范围；
3. 判断输入是否已经是带 `type` 字段的 `EngineInput`；
4. 如果是 EngineInput，沿已渲染输入路径继续处理；
5. 如果仍是原始 Prompt，则解析模型 prompt，构造 tokenizer 参数并调用 Renderer 的 completion rendering 路径；
6. 调用平台输入校验，拆分 encoder / decoder 输入；
7. 对 token IDs、prompt embeddings、多模态 placeholders / hashes 等内容执行模型输入校验；
8. 组合并规范化多模态特征信息；
9. 构造供 EngineCore 消费的 `EngineCoreRequest`。

注意：raw prompt fallback 在源码中有弃用提示，建议上游显式使用 Renderer 的输出。不要把“兼容原始 Prompt 的路径”误认为所有调用方的首选数据合同。

源码：[`InputProcessor.process_inputs`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)。

### 9.5 Request ID 不是简单沿用客户端 ID

`InputProcessor.assign_request_id(...)` 会保留外部 request ID 到 `external_req_id`，并按配置决定是否随机化内部 `request_id`。默认路径会追加随机后缀以降低重复 ID 风险；环境变量关闭随机化时会发出兼容性警告。

因此在追踪日志、请求关联和跨层对象时，需要区分：

- 外部可见/调用方提供的 ID；
- Engine 内部用于唯一标识的 request ID；
- 对于某些并行采样请求，由 parent/child request 机制派生的子请求 ID。

不要假设 API 的 request ID 在所有内部对象中都保持原样。

源码：[`InputProcessor`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)；并行采样和输出关联见 [`AsyncLLM`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 9.6 AsyncLLM.add_request：当前输入形态决定走同步还是异步预处理

目标分支 `AsyncLLM.add_request(...)` 对输入类型进行分支处理：

| 输入形态 | 处理方式 | 关键含义 |
|---|---|---|
| `AsyncGenerator[StreamingInput, None]` | 进入 `_add_streaming_input_request(...)` | 流式输入不是普通一次性 prompt |
| `EngineCoreRequest` | 兼容地直接接收，并对 request ID 不匹配发出提示 | 该输入路径已有完整内部请求对象，源码提示这种方式正在弃用 |
| 已渲染 `EngineInput`（dict 且含 `type`） | 同步调用 `input_processor.process_inputs(...)` | 不需要再次执行 raw prompt 的阻塞预处理 |
| 原始 `PromptType` | `await input_processor.process_inputs_async(...)` | tokenizer / 多模态预处理不应阻塞 API event loop |

处理完成后，AsyncLLM 提取必要的 prompt text / reasoning 信息，调用 `assign_request_id()`，启动后台 output handler，并建立 `RequestOutputCollector`。

源码：[`AsyncLLM.add_request`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 9.7 请求登记与 EngineCore 提交之间存在一个重要顺序

对普通单请求路径，`AsyncLLM._add_request(...)` 先在本地 `OutputProcessor` 中登记请求，再 `await self.engine_core.add_request_async(request)` 将请求提交给 EngineCore。

这一步的设计意义是：在第一次 await 让出协程控制权之前，本地输出关联已经建立，避免并发任务在请求登记尚未完成时观察到不一致状态。若 EngineCore 提交失败，外围异常路径会负责 abort / 清理。

对于 `n > 1` 的采样请求，AsyncLLM 会建立 parent request 和 child requests，并按 child 粒度登记与提交；不能将其简化成只存在一个 EngineCoreRequest。

源码：[`AsyncLLM`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 9.8 流式输入是另一条输入生命周期

`_add_streaming_input_request(...)` 会先校验 resumable / sampling 参数约束，创建用于校验和结束信号的内部请求；然后在异步 task 中消费输入 generator。每个 chunk 会独立经过 `InputProcessor.process_inputs(...)`，再通过 `_add_request(...)` 提交。

当输入流结束时，若此前已提交 chunk，会发送 final request 表示输入结束；若没有 chunk，则通过 stream finished 信号结束 collector。客户端取消、请求 abort、输入流异常等情况会影响该任务的退出路径。

因此流式输入不应被画成“等完整 prompt 收齐后再走普通一次性路径”。它有自己的 chunk 级输入、结束信号和取消语义。

源码：[`AsyncLLM`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 9.9 多模态输入不是把图片/音频原始字节直接塞进 token IDs

InputProcessor 对多模态输入会处理 `mm_kwargs`、`mm_placeholders`、`mm_hashes` 等结构，并按位置整理特征描述；还会检查 hash 数据类型、模型支持情况和 encoder cache 容量约束。

阅读时应分清：

- **媒体原始数据/引用：** 图像、音频、视频等输入负载；
- **Processor 结果：** 模态专用 tensor / 特征数据及其元信息；
- **占位符与序列位置：** 多模态特征应插入模型输入序列的逻辑位置；
- **文本 token IDs：** 文本 tokenizer 产生的离散 token 序列；
- **KV Cache：** 模型执行阶段保存的 attention key/value 状态。

多模态 Processor cache、encoder cache 和 KV Cache 不是同一资源池。具体媒体解码、视觉/音频特征提取与缓存策略需要按对应 modality processor 继续追踪，本节不把所有 modality 实现都宣称为已逐函数审计。

源码：[`InputProcessor`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)；Renderer 主体见 [`online_renderer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/renderers/online_renderer.py)。

### 9.10 输入处理阶段的错误边界

| 错误类别 | 发生层 | 预期结果 |
|---|---|---|
| Sampling / Pooling 参数非法 | InputProcessor 参数校验 | 抛出验证异常，不应进入 EngineCore |
| LoRA 不兼容 | InputProcessor / LoRA 校验 | 请求拒绝，不应进入 Scheduler |
| DP rank 越界 | InputProcessor | 请求验证失败 |
| prompt 长度 / token IDs / embeddings 不合法 | InputProcessor 模型输入校验 | 请求验证失败 |
| 多模态 hash / placeholder / encoder cache 约束不满足 | InputProcessor / modality processor | 请求验证失败或上游预处理错误 |
| executor 中预处理失败 | process_inputs_async await 路径 | 异常传播回 AsyncLLM 调用方 |
| EngineCore 提交失败 | AsyncLLM / EngineClient | 进入请求 abort / 错误传播路径 |

输入校验失败与 Scheduler 的 KV 资源不足是两个完全不同的失败阶段。前者发生在请求规范化/提交之前，后者发生在请求进入 Engine Core 后的调度阶段。

### 9.11 从 Linux 内核网络开发视角理解输入处理

可以把输入链路映射为一条用户态协议栈：

- HTTP JSON / messages 类似外部协议报文；
- Chat Template / Renderer 类似协议解码与语义转换；
- Tokenizer / modality processor 类似 payload 解析和分段；
- `EngineInput` 类似已经解码但仍保留上层语义的中间表示；
- `EngineCoreRequest` 类似携带控制元数据的内部请求描述符；
- `EngineCoreClient.add_request_async()` 类似跨模块/进程提交接口。

这个类比帮助理解职责分层，但不表示 vLLM 真的采用 Linux 网络栈的 skb、socket buffer 或 NAPI 实现。

### 9.12 设计—实现一致性审计

| 设计描述 | 审计结论 | 证据/边界 |
|---|---|---|
| InputProcessor 持有 Renderer 并统一构造 EngineCoreRequest | 已核验 | 固定分支 `InputProcessor.__init__` / `process_inputs` |
| 文本与多模态输入可使用不同 executor | 已核验 | 初始化时创建 text / mm 两个异步处理入口，按 `_has_multimodal_data` 分流 |
| EngineInput 与 EngineCoreRequest 是不同层级 | 已核验 | `process_inputs` 接受二者语义边界并构造内部请求 |
| AsyncLLM 对原始 Prompt 使用异步输入处理 | 已核验 | `add_request` 对 raw prompt await `process_inputs_async` |
| 已渲染 EngineInput 仍需进入请求规范化 | 已核验 | `add_request` 对 rendered input 同步调用 `process_inputs` |
| 请求先登记 OutputProcessor 再提交 EngineCore | 已核验 | `_add_request` 的本地登记与 await 提交顺序 |
| 流式输入等价于普通 prompt 一次性处理 | 不成立 | 独立 streaming task、chunk 处理和 final signal |
| 本章已覆盖所有视觉/音频/视频 processor 内部算法 | 未宣称 | modality processor 的深层实现属于进一步专题审计 |

### 9.13 证据边界与后续交叉审计

本轮核验覆盖 InputProcessor 初始化、输入类型分流、参数/模型输入校验、请求 ID 规范化、AsyncLLM 请求登记与 EngineCore 提交，以及流式输入的独立路径。以下仍需在对应章节或后续专题中逐项追踪：

- `OnlineRenderer.render_chat()` 与各类 Chat Template / Parser / tokenizer 的完整内部调用链；
- 图片、音频、视频各 modality processor 的数据结构、缓存命中和 CPU/GPU 工作边界；
- EngineInput / EngineCoreRequest 每个字段在 EngineCore / Scheduler / Worker 侧的逐字段消费关系；
- cancellation 与 executor 线程函数之间的完整竞态和测试覆盖。

因此本章的“已核验”范围是输入规范化主链路，不等于所有模态处理实现细节已穷尽。

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：Input Processing 输入处理系统详细设计（LLD）

> 对应 HLD：[`02. input-processing`](https://hanhui790127.github.io/self-learning-vllm/HLD/02-input-processing/)  
> 前序 LLD：[`00 整体系统架构`](00-overall-system-architecture-lld-code-walkthrough-fused.md) · [`01 Entrypoints`](01-entrypoints-api-lld-code-walkthrough-fused.md)  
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


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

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
