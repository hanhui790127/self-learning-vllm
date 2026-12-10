# 08｜Model Runner：SchedulerOutput 到模型输入、Forward 与输出：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 08  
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

**本章核心问题：** SchedulerOutput 是面向调度的描述，Model Runner 如何把它变成模型真正能够消费的 batch tensors？

**设计关注点：** 深入 Model Runner 如何将调度元数据转成 GPU 批次视图、输入 token/position/block table 张量，执行模型 forward、采样并返回输出。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **调度描述** | SchedulerOutput | 本轮请求、token 数量、KV block 与控制标志 |
| **请求状态** | RequestState | Model Runner 侧请求局部状态 |
| **批次容器** | InputBatch | 将多个请求组织为设备执行批次 |
| **KV 地址映射** | BlockTable | 把逻辑 block ID 转为 kernel 可访问的映射 |
| **张量准备** | prepare_inputs | 构造模型输入和执行所需索引张量 |
| **模型执行** | model forward / sampling | 执行神经网络并产生 token / 状态输出 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. GPUModelRunner.execute_model 接收 SchedulerOutput
2. 同步请求完成、释放与新增/更新状态
3. RequestState 与 InputBatch 更新本地请求槽位
4. Gather Batch Request State 形成当前 batch 视图
5. BlockTable 根据 KV block IDs 构造设备侧 block 映射
6. prepare_inputs 生成 input_ids、positions、slot mappings 等输入张量
7. 构建 attention metadata 并调用模型 forward
8. 处理 logits / sampling / speculative 等输出分支
9. 封装 ModelRunnerOutput 返回 Worker / Executor

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** Scheduler 是调度状态的权威来源；Model Runner 维护设备侧高效执行所需的镜像状态与槽位。两者必须通过 SchedulerOutput / ModelRunnerOutput 同步，而不是共享同一个可变 Request 对象。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

CPU 侧 batch 构造、host-to-device 数据准备、CUDA graph / stream 执行和采样输出可能跨越不同同步点。prepare_inputs 完成不等于 forward 完成；forward 提交也不等于所有结果已可被 CPU 读取。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 RequestState 当作 Scheduler 的 Request
- 忽略 finish/free 与 add/update 的顺序约束
- 把 block table 当作 KV tensor 数据本身
- 把零 token step 简单视为没有执行意义

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [`vllm/v1/worker/gpu_input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_input_batch.py)
- [`vllm/v1/worker/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/block_table.py)
- [`vllm/v1/attention/backends/abstract.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
- [`vllm/v1/outputs.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)
- [`vllm/v1/worker/gpu/input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py)
- [`vllm/v1/worker/gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)
- [`vllm/v1/worker/gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 固定分支源码审计补充：SchedulerOutput 到 Forward / Sampling 的真实路径

> 本节直接核验 `vllm/v1/worker/gpu/model_runner.py`（固定分支 `v0.35.0-study`）。该文件头部明确限定：这里只保留各模型共享的执行逻辑；模型特有行为应位于具体模型实现或辅助模块中。

### 9.1 先更新请求状态，再形成 GPU batch

`GPUModelRunner.execute_model()` 收到 `SchedulerOutput` 后，非 dummy 路径并不是立即构造 Tensor。它先按固定顺序完成：`draft_tokens_handler.begin_step()`、`update_pp_decode_requests()`、`finish_requests()`、`free_states()`、`add_requests()`、`update_requests()`；多模态 encoder cache 的输入更新随后应用，接着 `block_tables.apply_staged_writes()`，并启动本轮 aux-output connector step。

这个顺序对应状态生命周期：

- `finish_requests()` 处理 finished 与 preempted request，并通过 `_remove_request()` 清理 ModelState、RequestState、PoolingRunner、PPHandler、EncoderCache、PromptLogprobsWorker 和 LoRA state。先移除 `model_state` 再移除 `req_states`，是为了在释放 slot 前仍能查到 request index。
- `add_requests()` 消费 `scheduled_new_reqs`，为请求分配 RequestState slot，初始化 token history / computed-token 数，向 ModelState、BlockTables、LoRA、Sampler、EncoderCache 等组件注册请求，最后统一 apply staged writes。
- `update_requests()` 消费 `scheduled_cached_reqs`，更新 computed-token 计数并追加新 KV block IDs；新 block 需要 zero 时先清零，再执行 partial prefix hit 的 copy-on-write block copy，保证后续 forward 不会读到 stale 数据。

源码：[`execute_model()` 的状态更新顺序，model_runner.py L1735-L1763](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1735-L1763)；[`finish_requests()` / `_remove_request()`，L1182-L1214](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1182-L1214)；[`add_requests()`，L1226-L1280](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1226-L1280)；[`update_requests()`，L1281-L1312](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1281-L1312)。

### 9.2 SchedulerOutput 字段如何变成 InputBatch

`gather_batch_req_state()` 先从 `num_scheduled_tokens` 和 `scheduled_spec_decode_tokens` 生成 batch 顺序；再通过 `req_states.req_id_to_index` 建立 `idx_mapping_np`，并收集每条请求的 prefill 长度、已计算 prefill token、prefill/decode 标志和 speculative draft token 数。`BatchReqState` 因而是 CPU 侧请求状态的本轮 batch 快照，不是 GPU Tensor 本身。

`prepare_inputs()` 再把映射搬到设备，并将 SchedulerOutput 中的调度 token 数、draft token 数、model-state 每步采样 token 数，转换为：

- `idx_mapping`：batch 行到 RequestState slot 的映射；
- `cu_num_logits` / `logits_indices`：确定每个 request 需要计算哪些 logits 行；
- `query_start_loc`：每个 request 的 query token 在拼接 batch 中的起止位置；
- `seq_lens`、`positions`、`input_ids`：forward 所需 token / 位置 / 上下文长度；
- padding 与 speculative decode 辅助字段：使不同请求在同一 batch 中对齐执行。

这一步不是简单地把 `SchedulerOutput` 复制到 GPU；它要将 request-id 语义转换为连续 batch index 和 packed token row 语义。

- [`gather_batch_req_state()`，model_runner.py L1313-L1387](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1313-L1387)
- [`prepare_inputs()`，model_runner.py L1388-L1582](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1388-L1582)

### 9.3 BlockTables、Slot Mapping 与 Attention Metadata 的关系

`prepare_attn()` 接收 `InputBatch`，根据 `idx_mapping` 从常驻 `BlockTables` 中 gather 本 batch 的 block table，并用 `query_start_loc`、`positions` 和 padding 后 token 数生成 slot mappings。Block table 表达逻辑请求所持有的 KV block 序列；slot mapping 则把本轮 query token 映射到 KV cache 物理 slot。两者不能混为一张表。

随后 `execute_model()` 通过 `build_slot_mappings_by_layer()` 将 slot mapping 按 KV cache group / layer 组织，并调用 `model_state.prepare_attn()` 生成 Attention metadata。后者结合 block tables、slot mappings、attention groups、KVCacheConfig 和 CUDA Graph mode，构造 Attention Backend 消费的运行时元数据。若启用 uBatch，则先由 `ubatch_runner.prepare()` 分片并生成 uBatch 状态。

- [`prepare_attn()`，model_runner.py L1583-L1602](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1583-L1602)
- [`build_slot_mappings_by_layer()` 与 `model_state.prepare_attn()` 调用点，model_runner.py L1911-L1952](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1911-L1952)

### 9.4 Forward 的执行模式选择与上下文注入

完成 `InputBatch`、block tables、slot mappings 和 Attention metadata 后，Model Runner 还要组装 `model_inputs`。首个 PP rank 可能需要通过 `model_state.prepare_inputs_embeds()` 准备多模态 embeddings；非首 PP rank 则把接收的 intermediate tensors 复制到 persistent buffer，并通过 PPHandler 接收 positions。随后调用 `set_forward_context()`，把 attention metadata、KV slot mapping、CUDA Graph mode、DP token 数和 uBatch slices 放入当前 forward 上下文。

实际执行路径由 `batch_desc.cg_mode` 决定：

- `FULL`：通过 `cudagraph_manager.run_fullgraph(batch_desc)` 重放完整图；输入已经写入 capture 时的固定 buffer。
- `PIECEWISE`：通过 `cudagraph_manager.run_pw_graph(self.model, model_inputs)` 执行 piecewise graph。
- `NONE` / eager：直接 `self.model(**model_inputs)`。
- 若启用 uBatch：`ubatch_runner.run()` 承担 microbatch forward，优先级高于普通 piecewise/eager 分支。

在 forward 前后，KV connector 分别收到 `pre_forward()` / `finish_forward()`；这意味着 KV 传输并不是一个与模型 forward 无关的独立旁路。

源码：[`model_inputs` 与 PP 输入处理，model_runner.py L1953-L2021](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1953-L2021)；[`FULL / PIECEWISE / eager / uBatch forward，L2027-L2075](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2027-L2075)。

### 9.5 execute_model 与 sample_tokens 是有状态的两阶段接口

`execute_model()` 完成模型 forward 后，将 `input_batch`、attention metadata、slot mappings、hidden states、DP sync state、finished request IDs、connector output、CUDA Graph stats 和 speculative token 预算封装进 `ExecuteModelState`。最后 PP rank 返回 `None`，由 Worker / Executor 随后调用 `sample_tokens()`；非最后 PP rank 返回 `IntermediateTensors`，由 Worker 送往下一 PP stage。

`sample_tokens()` 取出并清空 `execute_model_state`。非最后 PP rank 通过 PPHandler 接收最后 rank 广播的 sampled tokens，更新本地 computed-token 状态并返回 connector 输出；最后 PP rank 才真正调用 `sample()`，执行 logits / grammar mask / sampler 或 rejection sampler，广播 token 给前序 PP ranks，构造 `ModelRunnerOutput`，并通过 `AsyncOutput` 把 D2H copy 与后续 speculative proposal 尽量重叠。`postprocess_sampled()` 更新 computed-token、last sampled tokens 和 ModelState。

因此不能把 `execute_model()` 等同于“完成采样并返回 token”；也不能把 `sample_tokens()` 解释为另一次完整模型 forward。

- [`ExecuteModelState` 保存与 PP 中间结果返回，model_runner.py L2088-L2126](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2088-L2126)
- [`sample_tokens()`，model_runner.py L2127-L2264](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L2127-L2264)
- [`postprocess_sampled()`，model_runner.py L1694-L1725](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py#L1694-L1725)

![SchedulerOutput 到 InputBatch、Attention Metadata 和 Forward 的数据准备链](assets/08-model-runner-data-preparation-audited.svg)

![Model Runner execute_model 与 sample_tokens 的两阶段输出路径](assets/08-model-runner-execute-sample-audited.svg)

### 9.6 本轮审计边界

本轮已核验 GPUModelRunner 构造、请求状态更新顺序、batch state 收集、InputBatch 构造、BlockTables / slot mapping、Attention metadata 构造调用点、forward mode 分支、ExecuteModelState 和 sample_tokens 的 PP / sampling / AsyncOutput 路径。Attention backend 的具体 metadata builder、backend capability 选择和 kernel dispatch 属于第 10、11 章；ModelState 的模型特定输入与 forward 细节属于第 09 章。

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：Model Runner：SchedulerOutput 到模型输入、Forward 与输出（详细设计 LLD · 深化修订版）

> 对应 HLD：`08-model-runner.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 将调度器的 request/token/block 计划转换成 GPU batch tensors、attention metadata，执行模型并形成采样输出。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Model Runner：SchedulerOutput 到模型输入、Forward 与输出架构图](assets/08-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/worker/gpu/model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [vllm/v1/worker/gpu_input_batch.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_input_batch.py)
- [vllm/v1/worker/block_table.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/block_table.py)
- [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
- [vllm/v1/outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['RequestState', 'InputBatch', 'InputBuffers'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | RequestState；InputBatch；InputBuffers；BlockTable；query_start_loc；seq_lens；slot_mapping；AttentionMetadata；ForwardContext；ModelRunnerOutput；AsyncOutput | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `RequestState` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `InputBatch` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `InputBuffers` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `BlockTable` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `query_start_loc` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `seq_lens` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `slot_mapping` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionMetadata` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ForwardContext` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ModelRunnerOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AsyncOutput` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | `GPUModelRunner.execute_model()` | 每轮执行主入口；更新请求状态、准备 batch、forward、采样或构造中间输出。 | 见 §1.1 源码入口地图 |
| 2 | `finish_requests()/free_states()` | 先处理结束请求和本地状态释放，避免 index/state 生命周期冲突。 | 见 §1.1 源码入口地图 |
| 3 | `add_requests()/update_requests()` | 把 SchedulerOutput 的新请求/增量状态同步到 worker 侧 RequestState。 | 见 §1.1 源码入口地图 |
| 4 | `GPUModelRunner.prepare_inputs()` | 从 request state/input batch 构造 input_ids、positions、query offsets、seq lens 等张量。 | 见 §1.1 源码入口地图 |
| 5 | `GPUModelRunner.prepare_attn()` | 更新 block table/slot mapping 并构造 AttentionMetadata。 | 见 §1.1 源码入口地图 |
| 6 | `set_forward_context()` | 为模型层与 attention backend 设置本轮执行上下文。 | 见 §1.1 源码入口地图 |
| 7 | `GPUModelRunner.sample_tokens()` | 从 logits 产生 sampled tokens，并处理 grammar/speculative 分支。 | 见 §1.1 源码入口地图 |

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
同步 request state -> 组装 batch view -> dispatch descriptor -> prepare_inputs -> prepare_attn -> model forward -> sample/async output
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Model Runner：SchedulerOutput 到模型输入、Forward 与输出主流程图](assets/08-02-main-flow.svg)

### 4.1 RequestState 与 InputBatch 的分工
RequestState 是请求级持久状态，按 request ID 追踪 token history、已计算位置、prompt/output 长度、draft token 等；InputBatch 是当前 step 的批次视图，用于将若干请求组织成连续 Tensor 与索引。二者不能混为一个结构：前者跨 step 存活，后者每轮按调度结果重建/更新。

### 4.2 先 finish/free 再 add/update
SchedulerOutput 同时包含结束请求和新请求。先处理 finished/free 可释放 request slot、block table entry 和索引，再加入新请求，避免新请求分配到尚未释放的旧 index 或覆盖旧状态。这个顺序是状态一致性要求，不是单纯代码风格。

### 4.3 prepare_inputs 的核心张量
`query_start_loc` 是压平后的 query token buffer 的 CSR 风格边界数组：第 i 个请求的 query 位于 `[query_start_loc[i], query_start_loc[i+1])`。`seq_lens` 表示每个请求 attention 看到的序列长度；`positions` 表示本轮 query token 的位置。Prefill 每请求可能有多个 query token，Decode 通常每请求一个或少量 token，但 speculative decode 会改变形态。

### 4.4 BlockTable 与 slot mapping
BlockTable 描述每个请求历史 token block 到物理 KV block 的映射；slot mapping 描述当前写入 token 对应的物理 KV slot。前者用于读取历史 K/V，后者用于把本轮新 K/V 写到正确位置。两者缺一不可，且必须与 request index/query offsets 一致。

### 4.5 Dispatch 与 Forward
BatchExecutionDescriptor 等 dispatch 元数据用于决定 eager、CUDA Graph、piecewise graph 或 uBatch 路径。输入形状、请求数、token 数、DP 同步和 graph capture 限制都会影响选择。`set_forward_context()` 将 attention metadata、KV cache 与本轮执行配置传递到模型层；模型层不需要重新解析 Python Request。

### 4.6 输出分支
非 last PP rank 通常返回 IntermediateTensors，last PP rank 才持有最终 logits/sampling 路径。`sample_tokens()` 还要处理 grammar bitmask、speculative acceptance/rejection、draft proposal 和异步输出。最终 ModelRunnerOutput 是 Engine/Scheduler 的反馈数据，不等同于用户可见文本。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 同步 request state | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | 组装 batch view | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | dispatch descriptor | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | prepare_inputs | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | prepare_attn | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | model forward | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | sample/async output | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Model Runner：SchedulerOutput 到模型输入、Forward 与输出协作闭环](assets/08-03-collaboration.svg)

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

本篇重点对象：`RequestState；InputBatch；InputBuffers；BlockTable；query_start_loc；seq_lens；slot_mapping；AttentionMetadata；ForwardContext；ModelRunnerOutput；AsyncOutput`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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
2. [vllm/v1/worker/gpu_input_batch.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_input_batch.py)
3. [vllm/v1/worker/block_table.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/block_table.py)
4. [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
5. [vllm/v1/outputs.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)

### 10.2 本地检索命令

```bash
rg -n "execute_model|finish_requests|add_requests|prepare_inputs|prepare_attn" vllm/
rg -n "class .*|def .*" vllm/v1/worker/gpu/model_runner.py vllm/v1/worker/gpu_input_batch.py vllm/v1/worker/block_table.py vllm/v1/attention/backends/abstract.py vllm/v1/outputs.py
```

### 10.3 建议验证场景

对比 prefill/decode/chunked prefill 的输入 tensor；检查 query_start_loc 单调性、seq_lens、block table、slot mapping 与 logits row 映射；验证 eager/CUDA Graph/uBatch 分支。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

将调度器的 request/token/block 计划转换成 GPU batch tensors、attention metadata，执行模型并形成采样输出。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `GPUModelRunner.execute_model()` | 每轮执行主入口；更新请求状态、准备 batch、forward、采样或构造中间输出。 | 见 §1.1 源码入口地图 |
| `finish_requests()/free_states()` | 先处理结束请求和本地状态释放，避免 index/state 生命周期冲突。 | 见 §1.1 源码入口地图 |
| `add_requests()/update_requests()` | 把 SchedulerOutput 的新请求/增量状态同步到 worker 侧 RequestState。 | 见 §1.1 源码入口地图 |
| `GPUModelRunner.prepare_inputs()` | 从 request state/input batch 构造 input_ids、positions、query offsets、seq lens 等张量。 | 见 §1.1 源码入口地图 |
| `GPUModelRunner.prepare_attn()` | 更新 block table/slot mapping 并构造 AttentionMetadata。 | 见 §1.1 源码入口地图 |
| `set_forward_context()` | 为模型层与 attention backend 设置本轮执行上下文。 | 见 §1.1 源码入口地图 |
| `GPUModelRunner.sample_tokens()` | 从 logits 产生 sampled tokens，并处理 grammar/speculative 分支。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/08-01-architecture.svg`：架构边界与状态归属。
- `assets/08-02-main-flow.svg`：主流程阶段图。
- `assets/08-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 08｜Model Runner：SchedulerOutput 到模型输入、Forward 与输出

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **核心实现：** [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)  
> **相关实现：** [`input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py)、[`block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)、[`attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)

本篇是从 SchedulerOutput 进入 GPU 模型执行的关键章节。它要回答一个核心问题：

**Scheduler 已经告诉 GPU Worker 本轮执行哪些请求、每个请求处理多少 token，Model Runner 如何把这些抽象的调度数据变成模型真正能执行的 Tensor、Position、Block Table、Slot Mapping、Attention Metadata 和 Forward Context？**

本篇以固定分支 `vllm/v1/worker/gpu/model_runner.py` 为主线。该文件顶部明确要求保持通用性：只保留所有模型共享的执行逻辑，模型特有行为应放到对应模型文件或辅助模块中。

---

## 1. Model Runner 在系统中的位置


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
| `GPUModelRunner.__init__` | 初始化执行状态与持久 buffer | 见 §1.1 源码入口地图 |
| `GPUModelRunner.load_model` | 加载模型并初始化 sampler / model state | 见 §1.1 源码入口地图 |
| `gather_batch_req_state` | 从 SchedulerOutput 收集 batch 请求状态 | 见 §1.1 源码入口地图 |
| `prepare_inputs` | 构造 InputBatch | 见 §1.1 源码入口地图 |
| `execute_model` | 执行准备、attention metadata、forward | 见 §1.1 源码入口地图 |
| `sample_tokens` | logits、采样、异步输出、draft proposal | 见 §1.1 源码入口地图 |
| `prepare_attn` | BlockTables / slot mappings / attention metadata | 见 §1.1 源码入口地图 |
| `InputBatch` | 统一 batch 输入结构 | 见 §1.1 源码入口地图 |
| `BlockTables` | GPU block table 管理 | 见 §1.1 源码入口地图 |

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


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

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
