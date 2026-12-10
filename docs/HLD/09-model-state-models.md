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
