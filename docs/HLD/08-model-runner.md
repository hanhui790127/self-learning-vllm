# 08｜Model Runner：SchedulerOutput 到模型输入、Forward 与输出

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **核心实现：** [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)  
> **相关实现：** [`input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py)、[`block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)、[`attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)

本篇是从 SchedulerOutput 进入 GPU 模型执行的关键章节。它要回答一个核心问题：

**Scheduler 已经告诉 GPU Worker 本轮执行哪些请求、每个请求处理多少 token，Model Runner 如何把这些抽象的调度数据变成模型真正能执行的 Tensor、Position、Block Table、Slot Mapping、Attention Metadata 和 Forward Context？**

本篇以固定分支 `vllm/v1/worker/gpu/model_runner.py` 为主线。该文件顶部明确要求保持通用性：只保留所有模型共享的执行逻辑，模型特有行为应放到对应模型文件或辅助模块中。

---

## 1. Model Runner 在系统中的位置

![GPUModelRunner 架构](assets/model-runner-architecture.svg)

Model Runner 位于 GPU Worker 内部，是 SchedulerOutput 到模型计算之间的核心适配层。

它负责：

- 更新 Worker 侧 request state；
- 将 SchedulerOutput 中的请求组织成 batch；
- 准备输入 token、位置、序列长度和 logits 行索引；
- 根据 KV block IDs 构建 block table / slot mapping；
- 构造 attention metadata；
- 选择 eager、piecewise CUDA Graph、full CUDA Graph 或 uBatch 执行路径；
- 调用模型 forward；
- 在需要时完成 sampling、rejection sampling、draft proposal；
- 将执行结果封装为 ModelRunnerOutput 或 PP 中间 Tensor。

### 1.1 与前面各层的关系

| 层 | 主要问题 |
|---|---|
| Scheduler | 本轮安排哪些请求、每个请求处理多少 token |
| Executor | 将 SchedulerOutput 分发到哪些 Worker |
| GPU Worker | 在本地设备调用 Model Runner |
| Model Runner | 把调度计划变成实际模型输入并组织执行 |
| Model / Attention Backend | 执行 Transformer 层、Attention 和其他算子 |
| Kernel | 具体 GPU 算子实现 |

---

## 2. GPUModelRunner 的初始化状态

`GPUModelRunner.__init__(vllm_config, device)` 建立后续执行所需的长期对象与 buffer。

从固定分支源码可以看到，它保存：

- `vllm_config` 及 model / cache / scheduler / compilation / parallel / speculative 等配置；
- `device`、模型 dtype、KV cache dtype；
- `max_model_len`、`max_num_tokens`、`max_num_reqs`；
- PP rank 状态；
- DCP / context parallel 状态；
- multimodal registry 与 encoder cache；
- `RequestState`；
- `InputBuffers`；
- `BlockTables`（后续 KV 初始化阶段挂接）；
- sampler / rejection sampler；
- CUDA graph manager；
- KV connector；
- speculator；
- LoRA state；
- batch sharder；
- step timing collector；
- `execute_model_state`。

这意味着 Model Runner 不是一个无状态函数。它维护请求在 Worker 侧的执行状态和大量可复用的设备 buffer。

### 2.1 为什么需要 RequestState？

Scheduler 侧的 Request 是 Python 对象；GPU 侧要高效处理一个 batch 中大量 token，需要把请求状态映射到 CPU / GPU tensor 和紧凑索引结构。

`RequestState` 管理 Worker 侧请求状态，包括 request ID 到内部 index 的映射、token history、已计算 token 数、prompt 长度、draft token 等信息。

Model Runner 每轮通过 SchedulerOutput 更新这些状态，再将本轮实际执行输入填入 InputBuffers。

### 2.2 为什么需要 InputBuffers？

每轮都重新创建大量 Tensor 会带来内存分配开销，并且不利于 CUDA Graph capture / replay。

因此 Model Runner 预先建立可复用的输入 buffer。每轮根据 batch descriptor 填充有效区间，必要时为 CUDA Graph padding 扩展输入形状。

---

## 3. `execute_model()`：Model Runner 主入口

源码入口：[`GPUModelRunner.execute_model()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)

![execute_model 流程](assets/model-runner-execute-flow.svg)

该函数接收：

```python
execute_model(
    scheduler_output,
    intermediate_tensors=None,
    dummy_run=False,
    ...
)
```

常规服务路径中，最重要的输入是 `SchedulerOutput`。其他参数主要用于 dummy run、profiling、warmup、PP 中间 Tensor 等执行场景。

### 3.1 第一步：同步 Worker 侧请求状态

非 dummy run 时，入口会按顺序处理：

- `draft_tokens_handler.begin_step(scheduler_output)`；
- `update_pp_decode_requests()`；
- `finish_requests(scheduler_output)`；
- `free_states(scheduler_output)`；
- `add_requests(scheduler_output)`；
- `update_requests(scheduler_output)`；
- 更新 encoder input cache；
- `block_tables.apply_staged_writes()`；
- 通知 aux output connector 开始本轮。

这一步非常关键：SchedulerOutput 描述了本轮请求状态变化，Model Runner 必须先把自己的本地 request state / block table 与之同步。

### 3.2 为什么先 finish/free，再 add/update？

同一轮可能同时包含：

- 上一轮已经结束、需要清理的请求；
- 本轮新加入的请求；
- 仍在运行、只更新 token 数或 draft 状态的请求。

如果不按正确顺序处理，可能出现 request index 复用冲突、旧 block table 仍占用位置或新请求覆盖旧状态等问题。

具体状态操作由 `finish_requests()`、`free_states()`、`add_requests()`、`update_requests()` 分别承担。

### 3.3 零 token step

若 `scheduler_output.total_num_scheduled_tokens == 0`，Model Runner 不需要运行模型 forward。

但这不代表本轮完全没有工作：KV connector / EC connector 仍可能需要执行 no-forward 路径上的传输或状态操作。

因此函数会返回相应 empty output，并合并 EC connector output，而不是强行构造一个无意义的 GPU batch。

---

## 4. Gather Batch Request State：将调度计划转为批次视图

入口更新完请求状态后，会计算：

- `num_reqs`：本轮参与调度的请求数量；
- `num_toks`：本轮 token 总数；
- `max_query_len`：单请求本轮 scheduled token 数的最大值。

随后调用 `gather_batch_req_state()`。

该函数主要完成：

1. 依据 `num_scheduled_tokens` 和 speculative token 信息对 request IDs 排序；
2. 将 request ID 映射到 Worker 内部 request index；
3. 收集每个请求的 scheduled token 数；
4. 读取 prefill 长度和已计算 prefill token 数；
5. 判断请求是否处于 prefill；
6. 计算本轮是否满足 uniform decode 条件；
7. 识别某些可作为 decode graph 执行的特殊短 prefill 情况。

### 4.1 为什么要排序 Request IDs？

SchedulerOutput 的字典顺序不一定是 GPU 执行最合适的 batch 顺序。Model Runner 可以根据 scheduled token 数、draft token 数和 decode query length 等信息重新组织 batch。

这样可以改善输入组织、decode graph eligibility 和后续 Tensor 布局。

### 4.2 Prefill 与 Decode 的分类

Model Runner 不是简单地读取一个 `request.phase == PREFILL` 字段就决定全部执行路径。

它会根据：

- 本轮 scheduled token 数；
- 请求 prompt 已计算进度；
- draft token 数；
- 是否仍处于 prefill；
- query 长度是否符合 decode graph 条件；

推导本轮 batch 的工作形态。

---

## 5. Dispatch：选择 Eager / CUDA Graph / uBatch

Model Runner 使用 `dispatch_cg_and_sync_dp()` 形成 `BatchExecutionDescriptor`，并协调 DP ranks。

这一步决定本轮执行的形状与路径，例如：

- 本轮请求数；
- token 数；
- uniform decode token count；
- query length；
- active LoRA 数；
- 是否需要 eager；
- 是否允许 uBatch；
- 是否可以跳过 drafts；
- CUDA Graph mode。

### 5.1 为什么需要 BatchExecutionDescriptor？

同样是一个 SchedulerOutput，不同 batch shape 可能适合不同执行模式。

例如：

- token 数与 batch shape 满足 capture 条件时，可能使用 CUDA Graph；
- 动态 shape 或某些特殊输入可能需要 eager；
- 某些路径可使用 piecewise graph；
- 需要双 batch overlap 时可能拆成 microbatches。

因此 Model Runner 在准备模型输入之前，先决定本轮采用哪一种执行描述。

### 5.2 DP 同步

Data Parallel 场景下，不同 DP rank 的 token 工作量可能不同。Model Runner 需要同步 batch dispatch 状态，保证相关 rank 在执行路径上保持兼容。

如果全局 DP ranks 本轮没有 token 需要运行，Model Runner 会走 no-forward 路径。

---

## 6. `prepare_inputs()`：将请求状态变成模型输入 Tensor

![Prefill / Decode 输入组织](assets/model-runner-prefill-decode-inputs.svg)

`prepare_inputs()` 是本篇最值得逐行阅读的函数之一。

它把 BatchReqState 和 SchedulerOutput 转换成 `InputBatch`，核心内容包括：

- request IDs；
- request index mapping；
- scheduled tokens；
- draft token 数；
- `query_start_loc`；
- `seq_lens`；
- input IDs；
- positions；
- logits indices；
- padding mask；
- structured output 状态；
- prompt / prefill 元信息。

### 6.1 Request Index Mapping

Scheduler 使用 request ID 管理请求；GPU Tensor 则需要整数 index。

`prepare_inputs()` 会把 request IDs 对应的 Worker request index 转换成 GPU Tensor，后续所有 request state 的 gather / scatter 都依赖这些 index。

### 6.2 `query_start_loc`

`query_start_loc` 描述 batch 中每个 request 的 query token 在扁平化 token buffer 中的起止位置。

假设本轮三个请求分别安排 4、1、3 个 token，则：

```text
num_scheduled_tokens = [4, 1, 3]

query_start_loc = [0, 4, 5, 8]
```

可以理解为：

```text
Request A: token rows [0, 4)
Request B: token rows [4, 5)
Request C: token rows [5, 8)
```

这使得变长请求可以放在一个扁平化 token Tensor 中，同时保留每个请求的边界。

### 6.3 Prefill 输入

当 batch 中存在 prefill request 时，`prepare_prefill_inputs()` 从 Worker request state 的 token history 中取出本轮需要处理的 prompt token chunk，填入输入 buffer。

然后 `prepare_pos_seq_lens()` 计算 position 与 seq_lens。

### 6.4 Decode 输入

Decode 需要把上一轮采样 token 与 speculative draft tokens 组合成当前输入，并计算 logits 所需的行索引。

`combine_sampled_and_draft_tokens()` 负责组合输入 token 和 logits indices。它必须保证 logits rows 与 request / draft token 的映射正确，否则会出现从错误 hidden state 位置采样的严重问题。

### 6.5 InputBatch 是统一执行结构

Prefill 和 Decode 最终都进入 `InputBatch`。它携带 batch request mapping、token buffer、position、seq length、logits index 等信息。

因此不要把 Prefill Runner 与 Decode Runner 当成两套独立对象。两者的输入组织细节不同，但共享统一的 Model Runner 执行框架。

---

## 7. `prepare_attn()`：Block Table、Slot Mapping 与 Attention Metadata

`prepare_inputs()` 之后，Model Runner 调用 `prepare_attn(input_batch)`。

这一阶段把 KVCacheManager 已经分配好的 block IDs 与当前 token 的写入位置结合起来，构造 Attention backend 所需的映射数据。

### 7.1 Block Table

Block Table 维护逻辑 token block 到物理 KV block 的映射。

例如某请求的 token blocks：

```text
Logical token block:   0   1   2   3
Physical KV block ID: 17  42  11  65
```

Attention 在读取历史 KV 时，需要通过 block table 找到正确的物理 block。

### 7.2 Slot Mapping

Slot mapping 将本轮要写入的 token 位置映射到 KV cache 的物理 slot。

简化理解：

```text
physical_slot = physical_block_id * block_size + offset_in_block
```

真实实现还需要考虑 KV cache groups、不同 block size、不同 attention layout、并行切分和模型类型。

### 7.3 Attention Metadata

Attention metadata 包含 backend 执行 attention 所需的 batch / sequence / block / query 信息。它通常由 Model State 与 Attention backend 的 metadata builder 协同生成。

Model Runner 负责提供请求和 KV 映射上下文；具体 FlashAttention、FlashInfer 或其他 backend 如何解释 metadata，将在第 10 篇展开。

---

## 8. 构造 Model Inputs 与 Forward Context

在 block table、slot mapping 和 attention metadata 准备完成后，Model Runner 组装模型输入字典：

- `input_ids`；
- `positions`；
- `inputs_embeds`；
- `intermediate_tensors`；
- `model_state.prepare_inputs(...)` 返回的模型特定输入。

### 8.1 `inputs_embeds`

多模态模型或 prompt embeds 场景下，模型可能消费 `inputs_embeds` 而不是纯 token IDs。

在 PP 第一阶段，Model Runner 可以通过 model state / encoder cache 准备多模态 embeddings。对于某些模型，若不要求 raw input tokens，可以将 `input_ids` 置空，让模型直接使用 embeddings。

### 8.2 Pipeline Parallel 中间 Tensor

非 first PP rank 不一定直接接收原始 token IDs / embeddings。它可能从上一个 pipeline stage 收到 `IntermediateTensors`，再复制到本 rank 持久化的中间 Tensor buffer。

因此不同 PP stage 的模型输入形式不同：

- first stage：从 token IDs / embeddings 开始；
- intermediate stage：消费上游 stage 的中间激活；
- last stage：产生最终 hidden states / logits 路径。

### 8.3 `set_forward_context()`

Eager / piecewise 路径下，Model Runner 使用 `set_forward_context()` 提供本轮执行上下文，包括：

- attention metadata；
- vLLM config；
- token 数；
- CUDA Graph runtime mode；
- DP token count；
- batch descriptor；
- uBatch slices；
- slot mapping；
- padding mask；
- compiled path 是否跳过等。

模型层和 Attention backend 可以通过 forward context 获取当前 step 的执行元数据。

---

## 9. Model Forward：Eager、Piecewise Graph、Full Graph

Model Runner 根据 `BatchExecutionDescriptor.cg_mode` 选择不同 forward 路径。

### 9.1 FULL CUDA Graph

Full graph 路径调用 CUDA Graph manager replay 已捕获的完整图。由于输入 Tensor 地址和执行形状必须符合 capture 约束，Model Runner 需要提前把输入复制到 graph input buffers。

### 9.2 PIECEWISE CUDA Graph

Piecewise 路径使用编译 / capture 的局部图执行。它保留一定动态灵活性，同时减少重复 Python / eager 调度开销。

### 9.3 Eager

Eager 路径直接调用：

```python
model_output = self.model(**model_inputs)
```

在此之前，Model Runner 已经通过 `set_forward_context()` 提供 attention metadata、slot mapping 等上下文。

### 9.4 uBatch

当 `batch_desc.num_ubatches > 1` 时，Model Runner 通过 `UBatchRunner` 将输入拆分并执行 microbatch 路径。

uBatch 是执行侧的 batch 切分机制，不是 Scheduler 的 waiting/running 请求队列，也不等于 continuous batching。

---

## 10. Forward 后的输出分支：PP Rank 不同，结果不同

模型 forward 结束后，Model Runner 根据是否是 last PP rank 走不同路径。

### 10.1 非 Last PP Rank

非 last rank 可能得到 `IntermediateTensors`，而不是最终 hidden states。它将中间结果通过 PP handler 发送到下一 stage，并返回中间 Tensor。

### 10.2 Last PP Rank

Last rank 得到最终 hidden states（某些模型还可能产生 auxiliary hidden states），随后进入 `sample_tokens()` 完成采样。

因此“Worker execute_model 返回值”不一定是最终 token 输出。Pipeline Parallel 下，非末端 stage 返回中间激活是正常路径。

---

## 11. `sample_tokens()`：Logits、Sampling 与 Draft Proposal

`sample_tokens(grammar_output)` 使用前一步保存在 `execute_model_state` 中的状态。

主流程包括：

1. 取出 input batch、attention metadata、hidden states 和其他执行状态；
2. 若非 last PP rank，则接收 last rank 广播的 sampled tokens / draft 信息，并更新本地状态；
3. 若为 last rank，则根据 hidden states 计算 logits；
4. 应用 masked token IDs 和 grammar bitmask；
5. 调用普通 sampler 或 speculative rejection sampler；
6. 通过 PP handler 向其他 stage 广播采样结果；
7. 计算 prompt logprobs；
8. 构造 ModelRunnerOutput；
9. 创建 AsyncOutput，安排异步 D2H copy；
10. 更新 Worker 侧 request state；
11. 若启用 speculator，则提出下一轮 draft tokens；
12. 完成 KV connector / EC connector 相关后处理。

### 11.1 Logits 计算

普通路径中，Model Runner 根据 `input_batch.logits_indices` 从 hidden states 中选择需要计算 logits 的行，再调用 model state 的 `compute_sample_logits()` 或模型的 logits 计算路径。

Speculative decoding 下，可能需要更多 logits rows，以验证 draft tokens。

### 11.2 Grammar Bitmask

当请求有 structured output 约束时，grammar bitmask 会作用到 logits 上，将当前状态不允许的 token logits 设为负无穷，从而阻止 sampler 选中非法 token。

### 11.3 普通 Sampling 与 Rejection Sampling

没有 draft tokens 时，调用普通 sampler。

有 draft tokens 且配置了 rejection sampler 时，执行 speculative rejection sampling，根据 target logits 与 draft logits 决定接受或拒绝 draft tokens。

### 11.4 Draft Proposal

采样结束后，如果启用了 speculator，Model Runner 可以基于 hidden states / auxiliary hidden states 生成下一轮 draft tokens，并更新 Worker 侧 request state。

这形成：

```text
Target model forward
       │
       ▼
Target logits / sample
       │
       ▼
Draft proposal
       │
       ▼
Next step SchedulerOutput
       │
       ▼
Target verification
```

Scheduler 决定下一轮可安排多少 speculative tokens；Model Runner / Speculator 负责生成和验证相关 Tensor 数据。

---

## 12. AsyncOutput 与 ModelRunnerOutput

Model Runner 的输出路径可能涉及异步 D2H copy。

`AsyncOutput` 封装：

- `ModelRunnerOutput`；
- sampler output；
- sampled token 数；
- main stream；
- output copy stream；
- EP fault check；
- aux output；
- drafted / verified token 计数；
- KV transfer results。

这样可以让输出拷贝与部分后续工作重叠，减少主执行流的等待。

最终返回的 `ModelRunnerOutput` 是 Scheduler `update_from_output()` 消费的结果数据合同。它包含 request IDs、sampled token IDs、logprobs、prompt logprobs、KV connector output、draft / verified token 计数等信息（具体字段以当前分支 `vllm/v1/outputs.py` 为准）。

---

## 13. 与 Linux 内核 / 系统软件视角的联系

| Model Runner 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| RequestState | 设备侧 request context | 不等于 CPU 线程结构体 |
| InputBuffers | 预分配 DMA / command buffer | 不是实际 DMA descriptor |
| BlockTables | 逻辑地址到物理资源映射 | 不是 CPU 页表 |
| Slot Mapping | 物理写入位置映射 | 不是 MMU address translation |
| Forward Context | 当前设备执行上下文 | 不等于 Linux task context |
| CUDA Graph | 预录制设备执行图 | 不等于静态 batch |
| Future / AsyncOutput | 异步完成与数据回传对象 | 还要考虑 CUDA stream/event |
| IntermediateTensors | pipeline stage 间传递的中间数据 | 不等于请求最终输出 |

对于内核 / RDMA 工程师，建议重点理解：

- CPU 侧元数据如何变成 GPU Tensor；
- block table 如何映射到设备物理 KV；
- host-to-device copy 与 GPU stream 如何协作；
- forward 与 sampling 如何分阶段；
- D2H output copy 如何和后续计算重叠；
- PP 中间 Tensor 如何跨 rank 传递。

---

## 14. 性能观察点

| 现象 | 可能原因 | 观察位置 |
|---|---|---|
| CPU 侧准备耗时高 | request state 更新、输入整理、索引构建 | `prepare_inputs()` |
| GPU kernel 启动碎片化 | eager 路径比例高、graph eligibility 低 | `dispatch_cg_and_sync_dp()` |
| KV 写入位置异常 | block table / slot mapping 错误 | `prepare_attn()` |
| Prefill 延迟高 | prompt token 数大、chunk / attention backend 路径 | input preparation + forward |
| Decode TPOT 高 | decode graph 未命中、采样 / 通信开销 | dispatch / sample |
| 输出回传慢 | D2H copy、同步或聚合 | AsyncOutput / output copy stream |
| Spec decode 加速不明显 | draft proposal / rejection cost 高 | `sample_tokens()` / speculator |
| PP stage 等待 | 中间 Tensor 传输或 stage imbalance | PP handler / stage timing |

---

## 15. 源码阅读路线

按固定分支阅读：

1. [`GPUModelRunner.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：理解长期状态、buffers、RequestState、speculator、PP / DCP 初始化。
2. [`GPUModelRunner.load_model()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：理解模型加载、ModelState、Sampler 初始化。
3. [`gather_batch_req_state()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：理解 request 排序与 batch 分类。
4. [`prepare_inputs()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：理解 InputBatch 构建。
5. [`prepare_attn()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：理解 block table、slot mapping 和 attention metadata。
6. [`execute_model()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：主入口，跟踪 request state → input → attention → forward。
7. [`sample_tokens()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：跟踪 logits、sampling、output、draft proposal。
8. [`input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py)：理解 InputBatch 和辅助输入构造。
9. [`block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)：理解 GPU 侧 block table。
10. [`attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)：理解 attention backend 初始化与 KV cache / slot mapping 工具。

### 15.1 关键函数入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `GPUModelRunner.__init__` | 初始化执行状态与持久 buffer | [model_runner.py#L203](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L203) |
| `GPUModelRunner.load_model` | 加载模型并初始化 sampler / model state | [model_runner.py#L380](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L380) |
| `gather_batch_req_state` | 从 SchedulerOutput 收集 batch 请求状态 | [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) |
| `prepare_inputs` | 构造 InputBatch | [model_runner.py#L1388](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1388) |
| `execute_model` | 执行准备、attention metadata、forward | [model_runner.py#L1735](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1735) |
| `sample_tokens` | logits、采样、异步输出、draft proposal | [model_runner.py#L2129](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2129) |
| `prepare_attn` | BlockTables / slot mappings / attention metadata | [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) |
| `InputBatch` | 统一 batch 输入结构 | [input_batch.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py) |
| `BlockTables` | GPU block table 管理 | [block_table.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py) |

> 行号策略：上述行号来自固定分支 `gpu/model_runner.py` 的 Blob / Raw 源码核对；若后续该 study 分支有更新，应重新以 Blob 页面为准。未确认具体位置的函数只给文件链接。

---

## 16. 本篇总结

Model Runner 是 SchedulerOutput 到真实模型执行之间的核心转换层：

```text
SchedulerOutput
      │
      ▼
Update Worker RequestState
      │
      ▼
gather_batch_req_state()
      │
      ▼
dispatch_cg_and_sync_dp()
      │
      ▼
prepare_inputs() → InputBatch
      │
      ▼
prepare_attn()
      │
      ├─ Block Tables
      ├─ Slot Mappings
      └─ Attention Metadata
      │
      ▼
Construct model_inputs / Forward Context
      │
      ▼
Model Forward
      │
      ├─ non-last PP rank → IntermediateTensors
      │
      └─ last PP rank → hidden states
                           │
                           ▼
                     sample_tokens()
                           │
                           ├─ logits
                           ├─ grammar mask
                           ├─ sampler / rejection sampler
                           ├─ output copy
                           └─ draft proposal
                           │
                           ▼
                    ModelRunnerOutput
```

对这一章最重要的认识：

1. SchedulerOutput 不是直接送入 Transformer 的输入 Tensor，它首先要更新 Worker 侧 request state。
2. `prepare_inputs()` 把 request-level 信息转换成统一 InputBatch。
3. `prepare_attn()` 将 KV block IDs 转换成 block table、slot mapping 和 attention metadata。
4. Forward 与 Sampling 在当前实现中有明确的状态边界，尤其是 async / PP / speculative decoding 场景。
5. Model Runner 同时承担输入准备、执行路径选择、模型 forward、采样和结果回传，是理解 vLLM V1 GPU 执行的关键模块。

**下一篇：09｜Model Executor / Models：模型执行接口、ModelState 与模型实现层。**
