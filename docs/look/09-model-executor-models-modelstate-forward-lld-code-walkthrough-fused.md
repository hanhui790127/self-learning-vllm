# 09｜Model Executor / Models：ModelState、模型接口与 Forward 协作：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 09  
> **源码基准：** [hanhui790127/vllm-v0.35.0-study](https://github.com/hanhui790127/vllm-v0.35.0-study)，固定分支 `v0.35.0-study`  
> **融合原则：** 保留原始设计文档与源码走读文档的全部正文；在前部增加本章专属的设计—实现映射、执行链、状态 owner 与异步边界说明。  
> **阅读边界：** 本篇新增融合层不代表所有历史行号均已重新进行源码认证；未经当前分支实际核验的行号不标记为“已验证”。

## 0. 如何阅读本篇

本篇不是把 LLD 与代码走读简单并排。阅读顺序采用：**设计问题 → 子系统边界 → 运行时执行链 → 对象/状态变化 → 源码落点 → 原文证据**。

- **LLD 视角：** 回答为什么需要该子系统、职责边界在哪里、输入输出合同是什么、状态由谁拥有、有哪些资源与并发约束。
- **源码走读视角：** 回答固定版本中由哪些类/函数承载这些责任、执行顺序是什么、数据如何转换、返回值由谁消费。
- **融合视角：** 将设计责任映射到真实执行路径，并区分直接函数调用、队列/IPC 交接、Future 等待和设备异步执行。

原始 LLD 与源码走读正文均在文末附录完整保留。融合正文负责建立两份材料之间的映射，不以摘要替代原文。

## 1. 本章设计问题与系统定位

**本章核心问题：** Model Runner 如何调用不同模型实现，同时让模型特定的状态更新、输入准备和 logits 处理不污染通用调度与执行框架？

**设计关注点：** 厘清模型加载、模型类、ModelState、Model Runner 与 forward 的分层，解释模型特定逻辑如何通过状态接口接入统一执行路径。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **模型实例** | Model Loader / model class | 把配置与权重转为可执行模型 |
| **通用执行** | Model Runner | 组织输入、调用 forward、管理执行状态 |
| **模型特定扩展** | ModelState | 隔离模型特定辅助状态与生命周期 hook |
| **网络计算** | Model forward | 实现 Transformer 层与模型语义 |
| **输出处理** | logits / sampling interface | 把模型计算结果交给采样与输出路径 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. Worker / Model Runner 初始化模型配置与模型加载器
2. Model Loader 根据架构、权重和配置构造模型实例
3. Model Runner 初始化或选择 ModelState
4. ModelState 承载模型特定的辅助状态与 hook
5. Model Runner 构造统一 forward 输入并调用模型 forward
6. 模型层按模块结构执行 attention / MLP 等子层
7. 模型输出 logits / hidden states 等结果
8. ModelState 与 Model Runner 执行模型相关后处理并回传输出

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** Model Runner 负责通用执行状态；ModelState 负责模型特定状态；模型模块自身负责网络参数与 forward 语义。不要把 ModelState 理解为 Scheduler Request，也不要把 Model 类等同于整个运行时。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

模型加载通常发生在 Worker 初始化阶段，forward 发生在每轮执行阶段。ModelState hook 的调用时机应按真实代码确认，不能因为名称相似就推断它位于每个 token 的 forward 热路径。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 ModelState 与模型权重/模型实例混为一谈
- 把 Model Runner 的 batch 逻辑放进模型类职责
- 忽略模型特定 hook 的触发条件和生命周期
- 把 logits 生成、采样与输出回传视为同一阶段

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [`vllm/model_executor/models/interfaces.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/models/interfaces.py)
- [`vllm/model_executor/model_loader/loader.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/model_loader/loader.py)
- [`vllm/model_executor/layers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/layers/)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 固定分支源码审计补充：ModelState 的选择、职责合同与模型特化

> 本节以固定分支 `v0.35.0-study` 的 `model_states/` 包为依据。这里的 `ModelState` 不是模型权重对象，也不是 `GPUModelRunner`；它是 Runner 持有的模型特化策略对象，负责请求状态 hook、输入/位置准备、Attention metadata 和 logits 投影等模型相关行为。

### 9.1 ModelState 的构造时机与类型选择顺序

`GPUModelRunner.load_model()` 先通过 model loader 得到实际 `nn.Module`，再调用 `init_model_state(vllm_config, model, encoder_cache, device)`。因此 ModelState 类型选择依赖已经加载完成的模型结构，而不只是模型名称或 config 字符串。

`resolve_model_state_cls()` 的分派顺序是：

1. 模型若实现 `get_model_state_cls()`，优先使用模型自定义 State。
2. 模型模块树中包含 `CrossAttention`，选择 `EncoderDecoderModelState`。
3. 从配置层解析到 `ENCODER_ONLY` attention，选择 `EncoderOnlyModelState`。
4. `model_config.is_hybrid` 或 `is_attention_free`，选择 `MambaHybridModelState`。
5. 其他情况选择 `DefaultModelState`。

`init_model_state()` 在实例化前检查 `enable_prompt_embeds`：若选出的 State 不声明 `supports_prompt_embeds`，立即抛出 ValueError，避免参数被静默忽略。

- [`GPUModelRunner.load_model()` 创建 ModelState，model_runner.py L436-L438](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L436-L438)
- [`init_model_state()` / `resolve_model_state_cls()`，model_states/__init__.py L11-L53](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/__init__.py#L11-L53)

### 9.2 ModelState 抽象合同：Runner 控制时序，State 提供模型特化实现

`ModelState` 基类持有 `VllmConfig`、model、device、最大 request/token 数和 multimodal encoder runner。它暴露的 hook 可按职责分成四组：

| 合同组 | 关键方法 | 由谁触发 | 作用 |
|---|---|---|---|
| 请求生命周期 | `add_request()` / `remove_request()` / `apply_staged_writes()` | ModelRunner 的 `add_requests()` / `finish_requests()` | 为每个 RequestState slot 建立或释放模型特有状态 |
| KV / Forward 状态 | `initialize_kv_cache()` / `preprocess_state()` / `postprocess_state()` | KV 初始化阶段、forward 前后 | 初始化模型特有 KV/SSM 状态，并处理 block 边界状态迁移 |
| 输入准备 | `prepare_inputs_embeds()` / `prepare_inputs()` / `prepare_dummy_inputs()` | ModelRunner 构造 model_inputs | 多模态 embeddings、prompt embeddings、位置编码等 |
| Attention / Sampling | `prepare_attn()` / `custom_sampler()` / `compute_sample_logits()` | ModelRunner 准备 Attention metadata 与采样 | 模型特有 metadata、logits 投影和 sampler 覆盖 |

基类的 `add_request()`、`remove_request()`、`apply_staged_writes()`、`initialize_kv_cache()`、`preprocess_state()` 等默认是 no-op；`prepare_inputs_embeds()`、`prepare_inputs()`、`prepare_dummy_inputs()`、`prepare_attn()` 是抽象方法。这个设计允许通用 Runner 固定执行顺序，同时让具体 State 实现差异化语义。

- [`ModelState` 初始化与 multimodal encoder runner，interface.py L39-L93](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/interface.py#L39-L93)
- [`ModelState` 请求与 KV hooks，interface.py L115-L169](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/interface.py#L115-L169)
- [`ModelState` 输入、Attention 和 sampler contracts，interface.py L170-L260](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/interface.py#L170-L260)

### 9.3 DefaultModelState：普通文本模型与多模态输入的默认策略

`DefaultModelState` 是默认分支，也为 MambaHybridModelState 提供基础能力。构造时它可创建 PromptEmbedsState、RoPE state 和 multimodal pruner，并根据模型是否支持 multimodal inputs 决定 encoder cache / encoder runner 的参与方式。

- `add_request()` 可记录 multimodal prefix ranges，初始化 M-RoPE prefill positions，并把 prompt embeddings 请求状态登记到 PromptEmbedsState。
- `prepare_inputs_embeds()` 在有多模态输入时先运行 encoder，再从 encoder cache gather embeddings；如果启用 multimodal pruning，会重新计算剪枝后的 M-RoPE positions，并 flush staged writes；如果没有 multimodal inputs，则直接调用 `model.embed_input_ids()`。PromptEmbedsState 最后可覆盖对应输入 embedding 行。
- `prepare_inputs()` 在模型需要 RoPE state 时，按 `idx_mapping`、`query_start_loc` 和 prefill lengths 生成 positions；普通一维位置模型返回空 dict。
- `prepare_attn()` 按 CUDA Graph mode 选择 padded 或 unpadded request/token 数，再调用 `build_attn_metadata()`，将 query starts、sequence lengths、block tables、slot mappings、KVCacheConfig、DCP local sequence lengths、multimodal ranges、fast-prefill 和 model-specific metadata 汇入统一 metadata builder。

- [`DefaultModelState.__init__()` / `add_request()`，default.py L30-L123](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/default.py#L30-L123)
- [`prepare_inputs_embeds()`，default.py L139-L175](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/default.py#L139-L175)
- [`prepare_inputs()` / `prepare_attn()`，default.py L186-L272](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/default.py#L186-L272)

### 9.4 MambaHybridModelState：在默认策略上叠加 SSM / Prefix Cache 状态管理

`MambaHybridModelState` 继承 `DefaultModelState`，并没有重写掉所有普通输入路径。它新增的重点是 recurrent state / SSM block 的状态迁移：维护 accepted-token 数、Mamba block state index、prefix-cache source column/offset，以及 ReplaySSM trackers。

在 KV cache 初始化阶段，`initialize_kv_cache()` 可初始化 ReplaySSM ring trackers；当 prefix caching 或 ReplaySSM tracking 开启时，收集 Mamba groups、取得模型提供的 state-copy functions、校验 copy function 与 Mamba groups 的匹配关系，并创建 `MambaSpecDecodeGPUContext`。

每轮真实 batch forward 前，`preprocess_state()` 通过 fused Triton kernel 计算请求是否跨越 Mamba block 边界、源列和偏移，再调用 ReplaySSM slot reset 和 `run_fused_precopy()` 迁移 recurrent state。该步骤在 ModelRunner 的 `model_state.prepare_attn()` 之前执行，使状态边界更新能够被本轮 Attention metadata 观察到。它不是普通 KV block copy 的别名，而是 hybrid 模型 recurrent state 的独立一致性维护。

`MambaHybridModelState.prepare_attn()` 还会把 prefill 标志、accepted token 数和 decode draft token 数编码进 `MambaHybridAttnMetadata`，供 Mamba2 / GDN / ShortConv 等 builder 读取。

- [`MambaHybridModelState` 状态字段与构造，mamba_hybrid.py L40-L117](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L40-L117)
- [`initialize_kv_cache()`，mamba_hybrid.py L132-L170](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L132-L170)
- [`preprocess_state()`，mamba_hybrid.py L171-L220](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L171-L220)
- [`MambaHybridAttnMetadata` 与 `prepare_attn()`，mamba_hybrid.py L40-L70、L221-L308](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L221-L308)

### 9.5 ModelState 与 Model / ModelRunner 的责任分界

| 责任 | 主要 owner | 不应误认为 |
|---|---|---|
| 权重装载与模型实例 | Model Loader + `GPUModelRunner.model` | ModelState 不负责加载 checkpoint |
| 通用 batch/dispatch/forward 时序 | GPUModelRunner | ModelState 不拥有 Engine 的调度队列 |
| 模型相关请求状态和位置 | ModelState 具体子类 | RequestState 不包含所有模型特有状态 |
| Attention metadata 内容 | ModelState / Attention backend builder 协作 | ModelRunner 不直接硬编码每一种模型的 metadata |
| Transformer block / logits 实现 | 具体模型类 | ModelState 不是模型的 forward 网络 |
| Sampling 机制 | Runner 的 Sampler + State 可选 `custom_sampler()` | ModelState 不一定直接采样 |

这也是 HLD/LLD 中需要保留 ModelState 这一层的原因：如果把 M-RoPE、multimodal embedding、Mamba state copy、encoder-decoder attention 等特化逻辑直接塞进通用 ModelRunner，通用执行主路径会随着模型种类增长而不断分叉。

![ModelState 类型选择与通用接口分层](assets/09-model-state-dispatch-audited.svg)

![DefaultModelState 与 MambaHybridModelState 的职责对比](assets/09-model-state-specialization-audited.svg)

### 9.6 本轮审计边界

本轮已核验 ModelState 解析顺序、抽象合同、DefaultModelState 的 multimodal / RoPE / prompt-embeds / attention metadata 路径，以及 MambaHybridModelState 的 recurrent-state prefix-copy hook。未在本节穷举 EncoderDecoderModelState、EncoderOnlyModelState 及每一种模型自定义 `get_model_state_cls()`；也未逐个拆解具体模型类的 forward block。对应扩展需结合实际模型类型选择，不能把 DefaultModelState 的实现推断为所有模型都走同一分支。

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：Model Executor / Models：ModelState、模型接口与 Forward 协作（详细设计 LLD · 深化修订版）

> 对应 HLD：`09-model-state-models.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 将通用 GPUModelRunner 与模型家族特有的状态准备、输入变换、forward 和输出语义解耦。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Model Executor / Models：ModelState、模型接口与 Forward 协作架构图](assets/09-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/worker/gpu/model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [vllm/v1/worker/gpu/model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [vllm/model_executor/models/interfaces.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/models/interfaces.py)
- [vllm/model_executor/model_loader/loader.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/model_loader/loader.py)
- [vllm/model_executor/layers/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/layers/)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['Model', 'ModelState', 'ModelConfig'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | Model；ModelState；ModelConfig；ModelLoader；IntermediateTensors；inputs_embeds；ForwardContext；Attention layer；Model interface capability | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `Model` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ModelState` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ModelConfig` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ModelLoader` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `IntermediateTensors` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `inputs_embeds` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ForwardContext` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Attention layer` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Model interface capability` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | `GPUModelRunner.load_model()` | 调用模型 loader 创建模型实例并建立 runner 侧状态。 | 见 §1.1 源码入口地图 |
| 2 | `init_model_state()` | 根据模型声明/能力选择对应 ModelState 实现。 | 见 §1.1 源码入口地图 |
| 3 | `ModelState.preprocess_state()` | 在 forward 前推进模型特定状态或缓存。 | 见 §1.1 源码入口地图 |
| 4 | `ModelState.prepare_inputs()` | 构造模型特有输入字段，与通用 input_ids/positions 合并。 | 见 §1.1 源码入口地图 |
| 5 | `ModelState.prepare_inputs_embeds()` | 在多模态/embedding 路径下准备 embedding 输入。 | 见 §1.1 源码入口地图 |
| 6 | `model.forward()` | 执行具体 Transformer/模型架构的层级计算。 | 见 §1.1 源码入口地图 |
| 7 | `model.compute_logits()` | 把 hidden states 映射到 logits；可受模型接口/采样实现影响。 | 见 §1.1 源码入口地图 |
| 8 | `ModelState.postprocess_state()` | 在采样/执行后更新模型特定状态。 | 见 §1.1 源码入口地图 |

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
ModelLoader 创建模型 -> 识别模型能力 -> init_model_state -> preprocess_state -> prepare model inputs -> model.forward -> compute_logits -> postprocess_state
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Model Executor / Models：ModelState、模型接口与 Forward 协作主流程图](assets/09-02-main-flow.svg)

### 4.1 三层责任分离
Model Loader 负责从配置/权重来源创建模型实例；Model Architecture 实现网络层与 forward 数学；ModelState 为 GPUModelRunner 提供模型家族特有的运行时状态 hook。Executor 是进程/worker 调度层，与 ModelState 不在同一抽象层。

### 4.2 ModelState hook 的执行时机
初始化时由 `init_model_state()` 选择 state；每轮 forward 前可能执行 `preprocess_state()`、`prepare_inputs()`、`prepare_inputs_embeds()`、`prepare_attn()`；采样或执行完成后执行 `postprocess_state()`。不是每种模型都会实现所有 hook，必须以具体 ModelState 子类为准。

### 4.3 Model forward 与 logits
GPUModelRunner 将通用输入与 ModelState 额外输入组合后调用 `model(**model_inputs)`。模型 forward 输出可能是 hidden states 或 PP 中间张量；最后阶段再通过 `compute_logits()` 形成采样所需 logits。不要将模型 forward 的返回值一律称为 token IDs。

### 4.4 多模态与 Hybrid 模型
多模态模型可能先通过 encoder/processor 产生 embeddings，再由 decoder 处理文本 token；encoder cache 与 decoder KV cache 的生命周期和 key 不同。Mamba/SSM 等模型还可能有非传统 KV state/checkpoint，ModelState 用于承载这类状态推进逻辑。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | ModelLoader 创建模型 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | 识别模型能力 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | init_model_state | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | preprocess_state | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | prepare model inputs | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | model.forward | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | compute_logits | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 8 | postprocess_state | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Model Executor / Models：ModelState、模型接口与 Forward 协作协作闭环](assets/09-03-collaboration.svg)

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

本篇重点对象：`Model；ModelState；ModelConfig；ModelLoader；IntermediateTensors；inputs_embeds；ForwardContext；Attention layer；Model interface capability`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/v1/worker/gpu/model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
2. [vllm/v1/worker/gpu/model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
3. [vllm/model_executor/models/interfaces.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/models/interfaces.py)
4. [vllm/model_executor/model_loader/loader.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/model_loader/loader.py)
5. [vllm/model_executor/layers/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/layers/)

### 10.2 本地检索命令

```bash
rg -n "load_model|init_model_state|preprocess_state|prepare_inputs|prepare_inputs_embeds" vllm/
rg -n "class .*|def .*" vllm/v1/worker/gpu/model_runner.py vllm/v1/worker/gpu/model_runner.py vllm/model_executor/models/interfaces.py vllm/model_executor/model_loader/loader.py vllm/model_executor/layers/
```

### 10.3 建议验证场景

用普通 decoder、PP 模型、多模态模型和 hybrid/Mamba 模型对比 ModelState 分派；记录每个 hook 的输入输出和状态变更。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

将通用 GPUModelRunner 与模型家族特有的状态准备、输入变换、forward 和输出语义解耦。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `GPUModelRunner.load_model()` | 调用模型 loader 创建模型实例并建立 runner 侧状态。 | 见 §1.1 源码入口地图 |
| `init_model_state()` | 根据模型声明/能力选择对应 ModelState 实现。 | 见 §1.1 源码入口地图 |
| `ModelState.preprocess_state()` | 在 forward 前推进模型特定状态或缓存。 | 见 §1.1 源码入口地图 |
| `ModelState.prepare_inputs()` | 构造模型特有输入字段，与通用 input_ids/positions 合并。 | 见 §1.1 源码入口地图 |
| `ModelState.prepare_inputs_embeds()` | 在多模态/embedding 路径下准备 embedding 输入。 | 见 §1.1 源码入口地图 |
| `model.forward()` | 执行具体 Transformer/模型架构的层级计算。 | 见 §1.1 源码入口地图 |
| `model.compute_logits()` | 把 hidden states 映射到 logits；可受模型接口/采样实现影响。 | 见 §1.1 源码入口地图 |
| `ModelState.postprocess_state()` | 在采样/执行后更新模型特定状态。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/09-01-architecture.svg`：架构边界与状态归属。
- `assets/09-02-main-flow.svg`：主流程阶段图。
- `assets/09-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 09｜Model Executor / Models：ModelState、模型接口与 Forward 协作

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Model Runner：** [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)  
> **Model State 目录：** [`vllm/v1/worker/gpu/model_states/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states)  
> **模型实现目录：** [`vllm/model_executor/models/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models)  
> **模型加载目录：** [`vllm/model_executor/model_loader/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/model_loader)

本篇承接第 08 篇 Model Runner，重点解释 vLLM V1 如何把通用执行框架与模型特有行为分离：

- Model Runner 负责共享的 batch / buffer / forward 调度；
- ModelState 负责模型特有的输入、attention metadata、embedding 与状态处理；
- Model Architecture 负责具体网络结构和 forward；
- Model Loader 负责根据配置加载模型权重与构造模型实例。

**注意：** 本篇标题中的 Model Executor 指模型执行层的广义协作，不是第 06 篇的 Executor 进程 / RPC 抽象。第 06 篇的 Executor 负责 Worker 编排；本篇关注 Worker 内部模型对象、ModelState 与 forward 的接口关系。

---

## 1. 为什么 Model Runner 需要 ModelState

vLLM 支持大量不同模型架构：

- 普通 decoder-only causal LM；
- encoder-decoder；
- encoder-only；
- 多模态语言模型；
- Mamba / hybrid state-space 模型；
- pooling / embedding / classification 模型；
- speculative decoding 相关 target / draft 模型；
- 某些带有模型特定状态或特殊 attention 语义的架构。

如果所有模型特有逻辑都写在一个通用 Model Runner 中，Runner 会不断积累模型分支，最终难以维护。

ModelState 的设计目标是：让 GPUModelRunner 保持通用执行流程，而把模型特有的输入准备、attention metadata、状态更新等行为放在具体 State 实现中。


### 1.1 三个核心角色

| 角色 | 主要职责 | 关键问题 |
|---|---|---|
| GPUModelRunner | 通用 batch 管理、输入 buffer、graph dispatch、forward 调度 | 本轮如何执行 |
| ModelState | 模型相关的输入、embedding、attention metadata 与状态 hook | 当前模型需要什么额外信息 |
| Model Architecture | 具体网络结构、层、forward、logits | 如何计算模型输出 |

### 1.2 与 Executor 的区别

不要把 `ModelState`、`Model Runner` 和第 06 篇中的 `Executor` 混为一谈：

- Executor：Worker 进程 / rank 的执行编排；
- GPU Worker：设备侧执行实体；
- GPUModelRunner：本 rank 的通用模型执行器；
- ModelState：模型特定执行状态适配；
- Model：具体神经网络。

---

## 2. Model Loader：从配置到模型实例

GPUModelRunner 的 `load_model()` 路径中，会根据 `load_config` 创建 model loader，再通过 loader 构造模型对象。

主线可概括为：

```text
VllmConfig
   │
   ▼
get_model_loader(load_config)
   │
   ▼
model_loader.load_model(...)
   │
   ▼
nn.Module model
   │
   ├─ 可选 LoRA model wrapping
   ├─ speculative draft model setup
   ├─ model backend / layer backend logging
   └─ ModelState initialization
```

### 2.1 为什么模型加载不直接写在 GPU Worker 里？

不同模型权重格式、量化方式、权重映射、模型结构和加载方式差异很大。Model Loader 把“如何从 checkpoint 得到可执行模型”独立出来。

GPU Worker / Model Runner 只需要调用统一的 loader 接口，不需要把每一种模型格式都写进设备初始化逻辑。

### 2.2 模型加载后的工作

模型加载完成后，Model Runner 还会建立与模型结构相关的运行状态：

- `model_state = init_model_state(...)`；
- 解析模型每步新增 sampled tokens 数；
- 初始化 sampler；
- 初始化 prompt logprobs worker；
- 初始化 structured outputs worker；
- 必要时初始化 pooling runner；
- 配置 pipeline parallel intermediate tensors；
- 注册 MoE / EPLB 等运行时能力。

因此 `load_model()` 不只是读权重，还负责把模型变成一个可由 V1 执行框架驱动的运行实例。

---

## 3. ModelState：模型特定逻辑的接口层

ModelState 的设计思想是：Model Runner 只关心执行流程的通用骨架，具体模型所需的额外输入和 attention 逻辑通过 State hook 注入。

在当前 V1 GPU Model Runner 架构中，ModelState 接口关注的能力包括：

| Hook / 方法 | 作用 |
|---|---|
| `add_request()` | 初始化某个请求的模型特定状态 |
| `remove_request()` | 清理请求模型状态 |
| `prepare_inputs_embeds()` | 准备多模态或 prompt embedding |
| `prepare_inputs()` | 返回模型 forward 所需的额外 kwargs |
| `prepare_dummy_inputs()` | 为 dummy / graph capture 准备模型输入 |
| `prepare_attn()` | 根据当前 batch / block table 构造模型相关 attention metadata |
| `preprocess_state()` | 在 forward 前处理模型状态，例如某些 Mamba prefix cache 对齐 |
| `postprocess_state()` | forward / sampling 后更新模型特定状态 |
| `custom_sampler()` | 模型可选择自定义 sampler / rejection sampler |
| `dummy_inputs_embeds()` | 提供 dummy run 所需的 embedding buffer |

具体 State 并不一定重写所有 hook。默认实现通常提供 no-op 或通用路径，模型特有实现只覆盖真正需要改变的行为。

### 3.1 `init_model_state()`：选择具体 State

Model Runner 在模型加载后调用 `init_model_state(vllm_config, model, encoder_cache, device)`。

State 选择可以遵循以下优先级思想：

1. 模型若提供自己的 `get_model_state_cls()`，优先使用模型自定义 State；
2. 否则根据模型中是否存在 Cross Attention 选择 encoder-decoder State；
3. 若模型包含 encoder-only attention，则选择 encoder-only State；
4. 若模型是 hybrid / attention-free 架构，则选择 Mamba hybrid State；
5. 其他常见 causal LM 使用 Default ModelState。

具体分支条件以固定版本 `model_states` 实现为准。这个选择机制的意义是让模型架构能够声明自己需要的执行状态，而不必把所有逻辑写进 GPUModelRunner。

### 3.2 为什么 model 可以声明自己的 State？

模型本身最清楚它需要哪些额外信息。例如：

- 某个模型需要特殊 RoPE position；
- 某个多模态模型需要从 encoder cache 获取 embeddings；
- 某个 hybrid 模型需要特殊状态迁移；
- 某个 diffusion / 非自回归模型需要非标准 attention mask 或自定义采样。

通过模型类提供 `get_model_state_cls()`，模型可以把这些行为与自己的网络结构放在一起维护。

---

## 4. ModelState 的生命周期


### 4.1 初始化阶段

`GPUModelRunner.load_model()` 创建模型后，调用 `init_model_state()` 选择具体 State，并将：

- VllmConfig；
- model；
- encoder cache；
- device；

传给 State 构造函数。

State 可以建立自己的持久 Tensor、模型相关 buffer 或 per-request 状态容器。

### 4.2 每轮执行阶段

Model Runner 在 `execute_model()` 中调用 State 的方法：

- `preprocess_state()`：在真实 batch forward 前处理必要状态；
- `prepare_inputs()`：构造模型特定的额外输入；
- `prepare_inputs_embeds()`：需要时准备多模态 / prompt embeddings；
- `prepare_attn()`：构造 attention metadata；
- `postprocess_state()`：采样后推进状态。

这意味着 State 与 Model Runner 不是简单的父子对象关系，而是通过多个阶段化 hook 协作。

### 4.3 请求结束阶段

当请求结束或被清理，Model Runner 会通过对应请求生命周期逻辑通知模型状态清理。对有 per-request state 的模型而言，及时清理很重要，否则可能造成状态泄漏或请求 ID / index 重用时的数据污染。

---

## 5. Model Architecture：真正的神经网络在哪里

具体模型类位于 `vllm/model_executor/models/`。

Model Architecture 通常负责：

- 定义模型层级与子模块；
- 加载后的权重如何映射到模块参数；
- token embedding；
- Transformer / Mamba / MoE 等网络结构；
- `forward()`；
- `compute_logits()`；
- pipeline parallel 的 intermediate tensor 输入输出；
- 多模态组件与模型内部融合；
- 模型能力接口声明。

Model Runner 不应该重复实现模型层内部的 QKV projection、MLP、RMSNorm 或 MoE routing；它只负责准备模型调用所需的公共输入和执行上下文。

### 5.1 `model(**model_inputs)`

在 Model Runner 的 eager 路径中，核心调用是：

```python
model_output = self.model(**model_inputs)
```

其中 `model_inputs` 由通用输入与 ModelState 提供的额外参数合并得到。

这是一条非常重要的扩展边界：ModelState 可以为不同模型返回额外 kwargs，而模型 forward 接收这些 kwargs 并执行自己的计算。

### 5.2 Model Forward 的输出

根据并行拓扑和模型类型，forward 输出可能是：

- hidden states Tensor；
- auxiliary hidden states；
- `IntermediateTensors`；
- 其他模型特定中间结构。

Model Runner 根据是否处于 last PP rank，决定是把中间 Tensor 发送给下一个 stage，还是进入 logits / sampling 路径。

---

## 6. ModelState 与 Attention Backend 的边界

ModelState 负责准备当前模型所需的 attention metadata，但并不实现所有 Attention kernel。

要区分：

- **ModelState.prepare_attn()**：从 InputBatch、block tables、slot mappings、KV cache groups 等信息构造 metadata；
- **Attention Backend**：根据 metadata 选择和执行具体 Attention 实现；
- **Kernel**：执行底层 GPU 算子。

例如 DefaultModelState 可以为常见 causal attention 构造 metadata；EncoderDecoder State 需要考虑 cross attention；Mamba Hybrid State 还可能需要额外状态边界和缓存处理。

Attention backend 如何消费 metadata，留给第 10 篇详细展开。

---

## 7. ModelState 与多模态输入

多模态模型除了 token IDs，还可能需要：

- 图像 / 视频 / 音频 encoder 输出；
- multimodal embeddings；
- M-RoPE / position delta；
- modality-specific metadata；
- encoder cache 中已有的特征；
- LoRA 与多模态 adapter 状态。

Model Runner 的公共执行路径不应该把每一种 modality 的逻辑都写死在一起。

### 7.1 Encoder Cache

对支持 multimodal inputs 的模型，Model Runner 可以创建 EncoderCache。ModelState / 模型特定路径从缓存中取得本轮 scheduled encoder inputs 对应的 embeddings，再组合成 `inputs_embeds`。

### 7.2 `prepare_inputs_embeds()`

当模型需要 embedding 输入时，ModelState 可以返回本轮所需的 embeddings。Model Runner 再根据模型是否要求 raw input tokens 决定 `input_ids` 是否保留。

### 7.3 为什么多模态需要独立 State？

因为多模态模型可能在相同的 GPUModelRunner 公共流程下，拥有不同的输入结构、position 语义和 attention mask。State 让这些差异在模型边界内实现。

---

## 8. ModelState 与 Hybrid / Mamba

Hybrid 模型可能同时包含 Full Attention、Sliding Window、Mamba 等不同状态机制。

它们不一定只需要普通的 token position 和 KV block table，还可能需要：

- recurrent state 的缓存与迁移；
- prefix cache hit 的边界对齐；
- block boundary checkpoint；
- forward 前的 state pre-copy；
- forward 后的 state update。

ModelState 的 `preprocess_state()` / `postprocess_state()` 等 hook 可以把这些模型特有状态操作放在共享 Runner 之外。

例如 Model Runner 在构造 attention metadata 前调用 `preprocess_state()`，以确保某些 block boundary state 已经按当前请求状态准备好。

---

## 9. 自定义 Sampler 与模型输出语义

ModelState 还可能提供 `custom_sampler()`，让模型覆盖默认 sampler 或 rejection sampler。

这很重要，因为并不是所有模型的输出都严格等价于标准 causal LM 的“从 logits 中采样一个 token”。

例如：

- pooling / embedding 模型不走常规生成采样；
- diffusion / 非自回归模型可能需要自定义迭代或输出逻辑；
- speculative decoding 需要 target / draft logits 与 rejection sampling；
- structured output 需要 grammar mask 与 sampler 配合。

GPUModelRunner 保持公共采样框架，但可以通过 ModelState / model hooks 为特殊模型提供扩展点。

---

## 10. Model Interfaces：模型能力声明

vLLM 模型实现通常通过 interfaces / mixins 声明模型能力，例如：

- 是否支持 multimodal inputs；
- 是否支持 quantization；
- 是否支持 pipeline parallel；
- 是否支持 LoRA；
- 是否支持 speculative decoding 所需的 hidden states；
- 是否能提供自定义 ModelState；
- 是否有特定 pooling / logits 行为。

这些接口让模型 loader、GPU Worker、Model Runner 和其他组件能够通过能力检查选择适合的执行路径，而不是只依赖模型类名进行大量硬编码分支。

### 10.1 能力声明与实际实现

需要区分：

- 声明支持某项能力；
- 实际实现该能力的 forward / loader / State hook；
- 当前配置是否启用了该能力；
- 当前设备 / backend 是否支持该能力。

例如模型可能声明支持某种量化格式，但当前设备不一定有对应 kernel；也可能模型支持 multimodal inputs，但当前请求是纯文本。

---

## 11. 从 Linux 内核 / 系统软件角度理解 ModelState

| vLLM 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| ModelState | 设备 / 模型专属状态适配层 | 不等于通用驱动 ops table |
| Model Architecture | 具体执行算法实现 | 不等于设备驱动 |
| `prepare_inputs()` | 构造设备命令输入 | 实际是模型 Tensor kwargs |
| `prepare_attn()` | 构造执行 metadata | 不执行 Attention kernel |
| `preprocess_state()` | 提交设备工作前的状态准备 | 不是 DMA mapping API |
| `postprocess_state()` | 完成后状态推进 | 不等于 IRQ completion |
| `custom_sampler()` | 算法可插拔回调 | 不是 kernel callback |

最值得关注的是职责解耦：

- 公共框架掌握生命周期与资源；
- 模型特定 State 提供差异化行为；
- 模型类实现具体 forward；
- Attention backend / kernel 实现底层算子。

这是一种典型的“稳定公共执行路径 + 可扩展模型策略”的架构设计。

---

## 12. 性能与正确性观察点

| 现象 | 可能原因 | 进一步检查 |
|---|---|---|
| 某模型无法进入 graph 路径 | State / 输入 shape 不满足 capture 条件 | prepare_inputs / prepare_attn |
| 模型 forward 缺少参数 | ModelState 返回 kwargs 与 forward 签名不匹配 | State + model.forward |
| 多模态输入异常 | encoder cache、embedding 或 position metadata 不一致 | prepare_inputs_embeds |
| Hybrid 模型 prefix hit 后结果异常 | state checkpoint / boundary 对齐问题 | preprocess_state / Mamba State |
| 请求结束后状态污染 | per-request State 未正确清理 | add_request / remove_request |
| Pooling 模型进入错误采样路径 | runner type / custom output handling 不匹配 | ModelState / PoolingRunner |
| Spec decode 结果异常 | draft / target logits、aux hidden states、sampler contract 不匹配 | custom_sampler / speculator |

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：先看 `load_model()` 如何加载模型并初始化 ModelState。
2. [`gpu/model_states/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states)：阅读 ModelState 接口与具体 State。
3. [`model_executor/models/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models)：选择一个具体模型阅读 forward。
4. [`model_executor/model_loader/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/model_loader)：追踪权重加载与模型实例构造。
5. 回到 [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) 的 `execute_model()`：观察 State hooks 如何被调用，以及 kwargs 如何传入模型 forward。

### 13.1 关键函数入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `GPUModelRunner.load_model` | 模型加载与 ModelState 初始化 | 见 §1.1 源码入口地图 |
| `init_model_state` | 选择具体 ModelState | 见 §1.1 源码入口地图 |
| `resolve_model_state_cls` | 根据模型 / attention 类型选择 State | 见 §1.1 源码入口地图 |
| `ModelState.prepare_inputs` | 生成模型特定 forward kwargs | 见 §1.1 源码入口地图 |
| `ModelState.prepare_attn` | 生成模型相关 attention metadata | 见 §1.1 源码入口地图 |
| `ModelState.preprocess_state` | forward 前状态准备 | 见 §1.1 源码入口地图 |
| `ModelState.postprocess_state` | sampling 后状态推进 | 见 §1.1 源码入口地图 |
| `model.forward` | 具体模型网络计算 | 见 §1.1 源码入口地图 |
| `model.compute_logits` | hidden states 到 logits | 见 §1.1 源码入口地图 |

> 行号策略：本篇只标注固定分支 `gpu/model_runner.py` 中已核对的 `load_model()` 入口。ModelState 子文件和模型实现的具体函数行号没有在本轮 Blob 页面中逐个核实，因此使用固定分支目录链接，不猜测行号。

---

## 14. 本篇总结

Model Runner、ModelState 和 Model Architecture 的协作关系可以记成：

```text
Model Loader
     │
     ▼
Model Architecture (nn.Module)
     │
     ▼
init_model_state()
     │
     ▼
ModelState
     │
     ├─ prepare_inputs_embeds()
     ├─ prepare_inputs()
     ├─ prepare_attn()
     ├─ preprocess_state()
     └─ postprocess_state()
     │
     ▼
GPUModelRunner.execute_model()
     │
     ▼
model(**model_inputs)
     │
     ▼
hidden states / intermediate tensors
     │
     ▼
sampling / custom sampler / logits
```

请记住：

1. Model Runner 维护通用执行框架；ModelState 维护模型特有状态和输入逻辑。
2. Model Architecture 才是具体网络结构与 forward 的实现者。
3. Model Loader 负责从配置和 checkpoint 构造模型实例。
4. ModelState 的 hook 是扩展模型特有输入、attention 和状态逻辑的关键边界。
5. 研究一个新模型时，应同时阅读它的 model class、ModelState、Model Loader 路径和 GPUModelRunner 调用点。

**下一篇：10｜Attention Backend：Attention Metadata、Backend 选择与 KV 访问。**


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

# 09｜Model Executor / Models：ModelState、模型接口与 Forward 协作

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Model Runner：** [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)  
> **Model State 目录：** [`vllm/v1/worker/gpu/model_states/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states)  
> **模型实现目录：** [`vllm/model_executor/models/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models)  
> **模型加载目录：** [`vllm/model_executor/model_loader/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/model_loader)

本篇承接第 08 篇 Model Runner，重点解释 vLLM V1 如何把通用执行框架与模型特有行为分离：

- Model Runner 负责共享的 batch / buffer / forward 调度；
- ModelState 负责模型特有的输入、attention metadata、embedding 与状态处理；
- Model Architecture 负责具体网络结构和 forward；
- Model Loader 负责根据配置加载模型权重与构造模型实例。

**注意：** 本篇标题中的 Model Executor 指模型执行层的广义协作，不是第 06 篇的 Executor 进程 / RPC 抽象。第 06 篇的 Executor 负责 Worker 编排；本篇关注 Worker 内部模型对象、ModelState 与 forward 的接口关系。

---

## 1. 为什么 Model Runner 需要 ModelState

vLLM 支持大量不同模型架构：

- 普通 decoder-only causal LM；
- encoder-decoder；
- encoder-only；
- 多模态语言模型；
- Mamba / hybrid state-space 模型；
- pooling / embedding / classification 模型；
- speculative decoding 相关 target / draft 模型；
- 某些带有模型特定状态或特殊 attention 语义的架构。

如果所有模型特有逻辑都写在一个通用 Model Runner 中，Runner 会不断积累模型分支，最终难以维护。

ModelState 的设计目标是：让 GPUModelRunner 保持通用执行流程，而把模型特有的输入准备、attention metadata、状态更新等行为放在具体 State 实现中。

![Model Runner / ModelState / Model Architecture 分层](assets/model-state-architecture.svg)

### 1.1 三个核心角色

| 角色 | 主要职责 | 关键问题 |
|---|---|---|
| GPUModelRunner | 通用 batch 管理、输入 buffer、graph dispatch、forward 调度 | 本轮如何执行 |
| ModelState | 模型相关的输入、embedding、attention metadata 与状态 hook | 当前模型需要什么额外信息 |
| Model Architecture | 具体网络结构、层、forward、logits | 如何计算模型输出 |

### 1.2 与 Executor 的区别

不要把 `ModelState`、`Model Runner` 和第 06 篇中的 `Executor` 混为一谈：

- Executor：Worker 进程 / rank 的执行编排；
- GPU Worker：设备侧执行实体；
- GPUModelRunner：本 rank 的通用模型执行器；
- ModelState：模型特定执行状态适配；
- Model：具体神经网络。

---

## 2. Model Loader：从配置到模型实例

GPUModelRunner 的 `load_model()` 路径中，会根据 `load_config` 创建 model loader，再通过 loader 构造模型对象。

主线可概括为：

```text
VllmConfig
   │
   ▼
get_model_loader(load_config)
   │
   ▼
model_loader.load_model(...)
   │
   ▼
nn.Module model
   │
   ├─ 可选 LoRA model wrapping
   ├─ speculative draft model setup
   ├─ model backend / layer backend logging
   └─ ModelState initialization
```

### 2.1 为什么模型加载不直接写在 GPU Worker 里？

不同模型权重格式、量化方式、权重映射、模型结构和加载方式差异很大。Model Loader 把“如何从 checkpoint 得到可执行模型”独立出来。

GPU Worker / Model Runner 只需要调用统一的 loader 接口，不需要把每一种模型格式都写进设备初始化逻辑。

### 2.2 模型加载后的工作

模型加载完成后，Model Runner 还会建立与模型结构相关的运行状态：

- `model_state = init_model_state(...)`；
- 解析模型每步新增 sampled tokens 数；
- 初始化 sampler；
- 初始化 prompt logprobs worker；
- 初始化 structured outputs worker；
- 必要时初始化 pooling runner；
- 配置 pipeline parallel intermediate tensors；
- 注册 MoE / EPLB 等运行时能力。

因此 `load_model()` 不只是读权重，还负责把模型变成一个可由 V1 执行框架驱动的运行实例。

---

## 3. ModelState：模型特定逻辑的接口层

ModelState 的设计思想是：Model Runner 只关心执行流程的通用骨架，具体模型所需的额外输入和 attention 逻辑通过 State hook 注入。

在当前 V1 GPU Model Runner 架构中，ModelState 接口关注的能力包括：

| Hook / 方法 | 作用 |
|---|---|
| `add_request()` | 初始化某个请求的模型特定状态 |
| `remove_request()` | 清理请求模型状态 |
| `prepare_inputs_embeds()` | 准备多模态或 prompt embedding |
| `prepare_inputs()` | 返回模型 forward 所需的额外 kwargs |
| `prepare_dummy_inputs()` | 为 dummy / graph capture 准备模型输入 |
| `prepare_attn()` | 根据当前 batch / block table 构造模型相关 attention metadata |
| `preprocess_state()` | 在 forward 前处理模型状态，例如某些 Mamba prefix cache 对齐 |
| `postprocess_state()` | forward / sampling 后更新模型特定状态 |
| `custom_sampler()` | 模型可选择自定义 sampler / rejection sampler |
| `dummy_inputs_embeds()` | 提供 dummy run 所需的 embedding buffer |

具体 State 并不一定重写所有 hook。默认实现通常提供 no-op 或通用路径，模型特有实现只覆盖真正需要改变的行为。

### 3.1 `init_model_state()`：选择具体 State

Model Runner 在模型加载后调用 `init_model_state(vllm_config, model, encoder_cache, device)`。

State 选择可以遵循以下优先级思想：

1. 模型若提供自己的 `get_model_state_cls()`，优先使用模型自定义 State；
2. 否则根据模型中是否存在 Cross Attention 选择 encoder-decoder State；
3. 若模型包含 encoder-only attention，则选择 encoder-only State；
4. 若模型是 hybrid / attention-free 架构，则选择 Mamba hybrid State；
5. 其他常见 causal LM 使用 Default ModelState。

具体分支条件以固定版本 `model_states` 实现为准。这个选择机制的意义是让模型架构能够声明自己需要的执行状态，而不必把所有逻辑写进 GPUModelRunner。

### 3.2 为什么 model 可以声明自己的 State？

模型本身最清楚它需要哪些额外信息。例如：

- 某个模型需要特殊 RoPE position；
- 某个多模态模型需要从 encoder cache 获取 embeddings；
- 某个 hybrid 模型需要特殊状态迁移；
- 某个 diffusion / 非自回归模型需要非标准 attention mask 或自定义采样。

通过模型类提供 `get_model_state_cls()`，模型可以把这些行为与自己的网络结构放在一起维护。

---

## 4. ModelState 的生命周期

![ModelState 选择与调用生命周期](assets/model-state-lifecycle.svg)

### 4.1 初始化阶段

`GPUModelRunner.load_model()` 创建模型后，调用 `init_model_state()` 选择具体 State，并将：

- VllmConfig；
- model；
- encoder cache；
- device；

传给 State 构造函数。

State 可以建立自己的持久 Tensor、模型相关 buffer 或 per-request 状态容器。

### 4.2 每轮执行阶段

Model Runner 在 `execute_model()` 中调用 State 的方法：

- `preprocess_state()`：在真实 batch forward 前处理必要状态；
- `prepare_inputs()`：构造模型特定的额外输入；
- `prepare_inputs_embeds()`：需要时准备多模态 / prompt embeddings；
- `prepare_attn()`：构造 attention metadata；
- `postprocess_state()`：采样后推进状态。

这意味着 State 与 Model Runner 不是简单的父子对象关系，而是通过多个阶段化 hook 协作。

### 4.3 请求结束阶段

当请求结束或被清理，Model Runner 会通过对应请求生命周期逻辑通知模型状态清理。对有 per-request state 的模型而言，及时清理很重要，否则可能造成状态泄漏或请求 ID / index 重用时的数据污染。

---

## 5. Model Architecture：真正的神经网络在哪里

具体模型类位于 `vllm/model_executor/models/`。

Model Architecture 通常负责：

- 定义模型层级与子模块；
- 加载后的权重如何映射到模块参数；
- token embedding；
- Transformer / Mamba / MoE 等网络结构；
- `forward()`；
- `compute_logits()`；
- pipeline parallel 的 intermediate tensor 输入输出；
- 多模态组件与模型内部融合；
- 模型能力接口声明。

Model Runner 不应该重复实现模型层内部的 QKV projection、MLP、RMSNorm 或 MoE routing；它只负责准备模型调用所需的公共输入和执行上下文。

### 5.1 `model(**model_inputs)`

在 Model Runner 的 eager 路径中，核心调用是：

```python
model_output = self.model(**model_inputs)
```

其中 `model_inputs` 由通用输入与 ModelState 提供的额外参数合并得到。

这是一条非常重要的扩展边界：ModelState 可以为不同模型返回额外 kwargs，而模型 forward 接收这些 kwargs 并执行自己的计算。

### 5.2 Model Forward 的输出

根据并行拓扑和模型类型，forward 输出可能是：

- hidden states Tensor；
- auxiliary hidden states；
- `IntermediateTensors`；
- 其他模型特定中间结构。

Model Runner 根据是否处于 last PP rank，决定是把中间 Tensor 发送给下一个 stage，还是进入 logits / sampling 路径。

---

## 6. ModelState 与 Attention Backend 的边界

ModelState 负责准备当前模型所需的 attention metadata，但并不实现所有 Attention kernel。

要区分：

- **ModelState.prepare_attn()**：从 InputBatch、block tables、slot mappings、KV cache groups 等信息构造 metadata；
- **Attention Backend**：根据 metadata 选择和执行具体 Attention 实现；
- **Kernel**：执行底层 GPU 算子。

例如 DefaultModelState 可以为常见 causal attention 构造 metadata；EncoderDecoder State 需要考虑 cross attention；Mamba Hybrid State 还可能需要额外状态边界和缓存处理。

Attention backend 如何消费 metadata，留给第 10 篇详细展开。

---

## 7. ModelState 与多模态输入

多模态模型除了 token IDs，还可能需要：

- 图像 / 视频 / 音频 encoder 输出；
- multimodal embeddings；
- M-RoPE / position delta；
- modality-specific metadata；
- encoder cache 中已有的特征；
- LoRA 与多模态 adapter 状态。

Model Runner 的公共执行路径不应该把每一种 modality 的逻辑都写死在一起。

### 7.1 Encoder Cache

对支持 multimodal inputs 的模型，Model Runner 可以创建 EncoderCache。ModelState / 模型特定路径从缓存中取得本轮 scheduled encoder inputs 对应的 embeddings，再组合成 `inputs_embeds`。

### 7.2 `prepare_inputs_embeds()`

当模型需要 embedding 输入时，ModelState 可以返回本轮所需的 embeddings。Model Runner 再根据模型是否要求 raw input tokens 决定 `input_ids` 是否保留。

### 7.3 为什么多模态需要独立 State？

因为多模态模型可能在相同的 GPUModelRunner 公共流程下，拥有不同的输入结构、position 语义和 attention mask。State 让这些差异在模型边界内实现。

---

## 8. ModelState 与 Hybrid / Mamba

Hybrid 模型可能同时包含 Full Attention、Sliding Window、Mamba 等不同状态机制。

它们不一定只需要普通的 token position 和 KV block table，还可能需要：

- recurrent state 的缓存与迁移；
- prefix cache hit 的边界对齐；
- block boundary checkpoint；
- forward 前的 state pre-copy；
- forward 后的 state update。

ModelState 的 `preprocess_state()` / `postprocess_state()` 等 hook 可以把这些模型特有状态操作放在共享 Runner 之外。

例如 Model Runner 在构造 attention metadata 前调用 `preprocess_state()`，以确保某些 block boundary state 已经按当前请求状态准备好。

---

## 9. 自定义 Sampler 与模型输出语义

ModelState 还可能提供 `custom_sampler()`，让模型覆盖默认 sampler 或 rejection sampler。

这很重要，因为并不是所有模型的输出都严格等价于标准 causal LM 的“从 logits 中采样一个 token”。

例如：

- pooling / embedding 模型不走常规生成采样；
- diffusion / 非自回归模型可能需要自定义迭代或输出逻辑；
- speculative decoding 需要 target / draft logits 与 rejection sampling；
- structured output 需要 grammar mask 与 sampler 配合。

GPUModelRunner 保持公共采样框架，但可以通过 ModelState / model hooks 为特殊模型提供扩展点。

---

## 10. Model Interfaces：模型能力声明

vLLM 模型实现通常通过 interfaces / mixins 声明模型能力，例如：

- 是否支持 multimodal inputs；
- 是否支持 quantization；
- 是否支持 pipeline parallel；
- 是否支持 LoRA；
- 是否支持 speculative decoding 所需的 hidden states；
- 是否能提供自定义 ModelState；
- 是否有特定 pooling / logits 行为。

这些接口让模型 loader、GPU Worker、Model Runner 和其他组件能够通过能力检查选择适合的执行路径，而不是只依赖模型类名进行大量硬编码分支。

### 10.1 能力声明与实际实现

需要区分：

- 声明支持某项能力；
- 实际实现该能力的 forward / loader / State hook；
- 当前配置是否启用了该能力；
- 当前设备 / backend 是否支持该能力。

例如模型可能声明支持某种量化格式，但当前设备不一定有对应 kernel；也可能模型支持 multimodal inputs，但当前请求是纯文本。

---

## 11. 从 Linux 内核 / 系统软件角度理解 ModelState

| vLLM 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| ModelState | 设备 / 模型专属状态适配层 | 不等于通用驱动 ops table |
| Model Architecture | 具体执行算法实现 | 不等于设备驱动 |
| `prepare_inputs()` | 构造设备命令输入 | 实际是模型 Tensor kwargs |
| `prepare_attn()` | 构造执行 metadata | 不执行 Attention kernel |
| `preprocess_state()` | 提交设备工作前的状态准备 | 不是 DMA mapping API |
| `postprocess_state()` | 完成后状态推进 | 不等于 IRQ completion |
| `custom_sampler()` | 算法可插拔回调 | 不是 kernel callback |

最值得关注的是职责解耦：

- 公共框架掌握生命周期与资源；
- 模型特定 State 提供差异化行为；
- 模型类实现具体 forward；
- Attention backend / kernel 实现底层算子。

这是一种典型的“稳定公共执行路径 + 可扩展模型策略”的架构设计。

---

## 12. 性能与正确性观察点

| 现象 | 可能原因 | 进一步检查 |
|---|---|---|
| 某模型无法进入 graph 路径 | State / 输入 shape 不满足 capture 条件 | prepare_inputs / prepare_attn |
| 模型 forward 缺少参数 | ModelState 返回 kwargs 与 forward 签名不匹配 | State + model.forward |
| 多模态输入异常 | encoder cache、embedding 或 position metadata 不一致 | prepare_inputs_embeds |
| Hybrid 模型 prefix hit 后结果异常 | state checkpoint / boundary 对齐问题 | preprocess_state / Mamba State |
| 请求结束后状态污染 | per-request State 未正确清理 | add_request / remove_request |
| Pooling 模型进入错误采样路径 | runner type / custom output handling 不匹配 | ModelState / PoolingRunner |
| Spec decode 结果异常 | draft / target logits、aux hidden states、sampler contract 不匹配 | custom_sampler / speculator |

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：先看 `load_model()` 如何加载模型并初始化 ModelState。
2. [`gpu/model_states/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states)：阅读 ModelState 接口与具体 State。
3. [`model_executor/models/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models)：选择一个具体模型阅读 forward。
4. [`model_executor/model_loader/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/model_loader)：追踪权重加载与模型实例构造。
5. 回到 [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) 的 `execute_model()`：观察 State hooks 如何被调用，以及 kwargs 如何传入模型 forward。

### 13.1 关键函数入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `GPUModelRunner.load_model` | 模型加载与 ModelState 初始化 | [model_runner.py#L380](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L380) |
| `init_model_state` | 选择具体 ModelState | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `resolve_model_state_cls` | 根据模型 / attention 类型选择 State | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `ModelState.prepare_inputs` | 生成模型特定 forward kwargs | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `ModelState.prepare_attn` | 生成模型相关 attention metadata | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `ModelState.preprocess_state` | forward 前状态准备 | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `ModelState.postprocess_state` | sampling 后状态推进 | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `model.forward` | 具体模型网络计算 | [models/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models) |
| `model.compute_logits` | hidden states 到 logits | [models/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models) |

> 行号策略：本篇只标注固定分支 `gpu/model_runner.py` 中已核对的 `load_model()` 入口。ModelState 子文件和模型实现的具体函数行号没有在本轮 Blob 页面中逐个核实，因此使用固定分支目录链接，不猜测行号。

---

## 14. 本篇总结

Model Runner、ModelState 和 Model Architecture 的协作关系可以记成：

```text
Model Loader
     │
     ▼
Model Architecture (nn.Module)
     │
     ▼
init_model_state()
     │
     ▼
ModelState
     │
     ├─ prepare_inputs_embeds()
     ├─ prepare_inputs()
     ├─ prepare_attn()
     ├─ preprocess_state()
     └─ postprocess_state()
     │
     ▼
GPUModelRunner.execute_model()
     │
     ▼
model(**model_inputs)
     │
     ▼
hidden states / intermediate tensors
     │
     ▼
sampling / custom sampler / logits
```

请记住：

1. Model Runner 维护通用执行框架；ModelState 维护模型特有状态和输入逻辑。
2. Model Architecture 才是具体网络结构与 forward 的实现者。
3. Model Loader 负责从配置和 checkpoint 构造模型实例。
4. ModelState 的 hook 是扩展模型特有输入、attention 和状态逻辑的关键边界。
5. 研究一个新模型时，应同时阅读它的 model class、ModelState、Model Loader 路径和 GPUModelRunner 调用点。

**下一篇：10｜Attention Backend：Attention Metadata、Backend 选择与 KV 访问。**
