# 10｜Attention Backend：Metadata、Backend 选择与 KV 访问：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 10  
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

**本章核心问题：** 同一模型 Attention 层如何根据设备能力、dtype、head size、block size、attention type 与 KV layout 选择合适的执行后端？

**设计关注点：** 解释 Attention Backend / Impl / Builder 的职责分离、后端选择约束、metadata 构建以及 KV cache layout 如何决定 attention 执行路径。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **抽象能力** | AttentionBackend | 定义后端能力、支持条件和实现类型 |
| **选择策略** | selector | 按硬件/模型/KV 约束选择 backend |
| **运行实现** | AttentionImpl | 执行 attention 的具体实现路径 |
| **动态参数** | AttentionMetadataBuilder | 将本轮请求与 block 状态压缩为 kernel 可用元数据 |
| **存储映射** | KV layout / block table | 定义 KV 数据布局与寻址方式 |
| **底层执行** | CUDA / Triton kernels | 完成 attention 计算与 KV 读写 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. 模型 Attention 层通过统一接口请求 attention 执行
2. Backend selector 收集设备与模型配置约束
3. 根据 dtype、head size、block size、attention type、KV layout 等选择 backend
4. Backend 提供能力与实现类型
5. Builder 根据本轮 batch / KV 状态构建 attention metadata
6. Impl 使用 metadata、query/key/value 与 KV cache 执行 attention
7. 后端实现调用具体 CUDA / Triton kernel
8. 结果回到模型层继续后续网络计算

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** Backend 选择通常属于配置/初始化决策；Metadata 是每轮或每批次动态执行参数；KV cache tensor 与 block table 分别代表物理数据和逻辑到物理的索引映射。三者生命周期不同。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

Backend selection 与 metadata build 不等于 kernel execution。metadata 通常在 host 侧构造或准备，再被 kernel 消费；具体同步和传输方式必须按 backend 实现核验。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 Backend、Impl、Builder 三个角色合并
- 把 metadata 当作静态模型配置
- 只按 GPU 型号判断 backend 是否可用
- 忽略 KV layout 与 block size 对后端选择和寻址的影响

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/v1/attention/backends/abstract.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
- [`vllm/v1/attention/backends/registry.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/registry.py)
- [`vllm/v1/attention/layer.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/layer.py)
- [`vllm/v1/worker/gpu_model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)
- [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)
- [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)
- [`vllm/v1/attention/backends/utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/utils.py)
- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [`vllm/v1/worker/gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)
- [`vllm/v1/worker/gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 固定分支源码审计补充：Backend 选择、Metadata Builder 与 KV 绑定

> 本节核验 `backend.py`、`selector.py` 和 `worker/gpu/attn_utils.py`。Attention Backend 不只是“选一个 FlashAttention kernel”：它同时约束 KV block size / layout、metadata 结构、CUDA Graph 支持、并行模式能力以及 KV cache 的绑定方式。

### 9.1 Backend / Impl / Metadata Builder 三个角色不是同一层

| 角色 | 主要接口 | 设计责任 | 输出/被谁使用 |
|---|---|---|---|
| `AttentionBackend` | `get_name()`、`get_impl_cls()`、`get_builder_cls()`、`supports_*()` | 声明后端能力、实现类型和 builder 类型；参与 selector 的能力决策 | 后端类，由 Attention layer / init_attn_backend 使用 |
| `AttentionImpl` | `__init__()`、`forward()` | 持有 heads、head size、scale、KV dtype 等实例参数，执行 attention 计算 | attention 输出 Tensor，由模型层 forward 消费 |
| `AttentionMetadataBuilder` | `build()`、`build_for_cudagraph_capture()`、`get_cudagraph_support()` | 将 CommonAttentionMetadata 转成 kernel 专用 metadata，并声明 graph / reorder / block-table update 能力 | 后端 metadata，由 AttentionImpl.forward 读取 |
| `CommonAttentionMetadata` | query starts、seq lens、block table、slot mapping 等 | 不绑定某个 kernel 的通用 batch 描述 | 被各 builder 适配为专用结构 |

`AttentionBackend` 的能力声明包括 dtype、KV cache dtype、head size、kernel block size、MLA、sliding window、sink、non-causal、PCP/DCP、KV connector、batch invariance 等。这里的 `supports_*` 是能力合同；最终是否选择该 backend 由平台 selector 和运行配置共同决定。

- [`AttentionBackend` 能力与工厂接口，backend.py L52-L160](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py#L52-L160)
- [`AttentionMetadataBuilder`，backend.py L557-L698](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py#L557-L698)
- [`AttentionImplBase` / `AttentionImpl`，backend.py L720-L851](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py#L720-L851)

### 9.2 get_attn_backend：把模型/配置条件压缩成 SelectorConfig，再委托平台

`get_attn_backend()` 首先验证 KV cache dtype，再读取当前 VllmConfig，提取用户显式指定的 block size、KV connector 是否启用、adaptive verification 是否启用、attention type 等配置。随后构造 `AttentionSelectorConfig`，把 head size、dtype、KV dtype、MLA、sparse、MM prefix、per-head quant scale、sliding window、non-causal、batch-invariant、PCP、DCP、RSWA、HiSparse 等特征打包。

若设置 `backend_per_kind`，会先根据 `attn_type` / MLA / sliding window 推导 `KVCacheSpecKind`，再选择该 kind 的覆盖 backend；没有覆盖时回退全局 backend。最后 `_cached_get_attn_backend()` 调用 `current_platform.get_attn_backend_cls()`，把平台返回的限定类名解析为实际 Python class。缓存键包含 selector config 和 run-wide cache dtype，避免不同 cache dtype 的平台选择结果错误复用。

需要注意源码注释的边界：KV cache layout 是 EngineCore 跨模型所有 backend 统一解析的，单次 `get_attn_backend()` 无法独立看到其他层的 backend peer，因此不能把 backend selector 误读成“同时完成全局 KV layout 决策”。

- [`AttentionSelectorConfig`，selector.py L22-L63](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py#L22-L63)
- [`get_attn_spec_kind()`，selector.py L65-L100](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py#L65-L100)
- [`get_attn_backend()`，selector.py L102-L194](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py#L102-L194)
- [`_cached_get_attn_backend()`，selector.py L196-L217](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py#L196-L217)

### 9.3 init_attn_backend：按 KV group 发现 AttentionGroup，再创建 Metadata Builder

`init_attn_backend()` 不是简单遍历模型层并创建一个 builder。它分为三个阶段：

1. **发现分组。** 将 KV-sharing layers 加入 target layer 所属 group；按 KVCacheConfig 的 KV cache groups 迭代，读取各层 `get_attn_backend()` 结果，并按 `(backend class, KVCacheSpec, num_heads_q)` 聚合为 `AttentionGroup`。当 `VLLM_BATCH_INVARIANT` 打开时，会先检查 backend 是否支持 batch invariance；不支持就抛错。
2. **确定 kernel block size。** 对每个 KV group 选择该 group 所有 backend 都支持的 kernel block size，避免同一 KV group 内层使用不兼容的 block geometry。
3. **构造 Metadata Builder 与 graph 能力。** 每个 AttentionGroup 创建一个或多个 metadata builders；uBatch 下会为不同 microbatch 建独立 builder，因为部分 builder 将 metadata 暂存在自身对象上。随后复用 backend workspace，并计算该组最低 CUDA Graph 支持等级。

因此 AttentionGroup 是层分组和 builder 组织边界；KVCacheGroup 是缓存规格/布局边界；二者有关联但不应在文档中当作同一个类型。

- [`get_kv_cache_layer_configs()`，attn_utils.py L129-L149](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py#L129-L149)
- [`init_attn_backend()` 三阶段分组与 builder 创建，attn_utils.py L187-L290](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py#L187-L290)
- [`get_attn_cg_support()`，attn_utils.py L292-L317](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py#L292-L317)

### 9.4 build_attn_metadata：CommonAttentionMetadata 是桥接合同

`build_attn_metadata()` 按 KV cache group 读取 block table 与 slot mapping，构造 `CommonAttentionMetadata`。其中包括 query_start_loc（CPU/GPU 两份）、seq_lens、CPU upper bound、max_seq_len、num_reqs、num_actual_tokens、max_query_len、block_table_tensor、slot_mapping、causal、DCP local seq lens、positions、is_prefilling、multimodal doc ranges、RSWA prefix lengths 和 request indices。

之后对每个 AttentionGroup 获取当前 uBatch 的 builder：

- 若 builder 支持 `update_block_table` 且属于可复用的 MambaSpec metadata，更新已有 metadata 中的 block table / slot mapping。
- CUDA Graph capture 时调用 `build_metadata_for_cudagraph_capture()`，生成适用于 capture 的稳定 metadata。
- 普通运行时调用 `group.build_metadata()`，并可将 `ModelSpecificAttnMetadata.get_extra_attn_kwargs()` 注入 builder。

最终同一个 AttentionGroup 的 metadata 被映射到该组的每个 layer name，形成 `dict[layer_name, metadata]`，供模型 Attention layer 在 forward context 中按层读取。

- [`build_attn_metadata()`，attn_utils.py L434-L562](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py#L434-L562)
- [`AttentionMetadataBuilder.build()` / capture / update contracts，backend.py L648-L698](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py#L648-L698)

### 9.5 KV Cache allocation 与 layer binding：缓存 Tensor 不是直接按层随意分配

`init_kv_cache()` 在给定 allocation context 中执行：HiSparse 配置走 `init_hisparse_kv_cache()`；普通路径调用 `allocate_kv_cache()`，并传入 KVCacheConfig、device、resolved KV layout 和 kernel block sizes。随后调用 `bind_kv_caches()`。

`bind_kv_caches()` 首先把 KV-sharing layer 映射到 target layer 已分配的 cache Tensor；再按 AttentionGroup / kernel block 需要将 cache 映射成可绑定视图；最后调用 `bind_kv_cache_to_layers()`，把每层实际使用的 KV view 写入 forward context。这个阶段把全局缓存分配结果转化为 layer-level 可访问对象。

- [`init_kv_cache()`，attn_utils.py L370-L405](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py#L370-L405)
- [`bind_kv_caches()`，attn_utils.py L407-L422](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py#L407-L422)

![Attention Backend 选择与 AttentionGroup / Builder 初始化](assets/10-attention-backend-selection-audited.svg)

![CommonAttentionMetadata 到 backend-specific metadata 的构建与 KV 绑定](assets/10-attention-metadata-kv-binding-audited.svg)

### 9.6 本轮审计边界

本轮已核验 AttentionBackend 能力合同、selector 输入特征与 platform dispatch、AttentionGroup 分组、kernel block size 协商、metadata builder 创建、CUDA Graph 支持汇总、CommonAttentionMetadata 构建和 KV Tensor allocation / layer binding。尚未在本节追踪某个具体 backend（例如 FlashAttention、FlashInfer 或 Triton MLA）的 `AttentionImpl.forward()` 到底层 kernel；这属于第 11 章的实现/Kernel 纵向链路。

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：Attention Backend：Metadata、Backend 选择与 KV 访问（详细设计 LLD · 深化修订版）

> 对应 HLD：`10-attention-backend.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 把模型层的 attention 语义映射到适配设备、dtype、head size、KV layout 与 attention type 的实现后端。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![Attention Backend：Metadata、Backend 选择与 KV 访问架构图](assets/10-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
- [vllm/v1/attention/backends/registry.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/registry.py)
- [vllm/v1/attention/layer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/layer.py)
- [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['AttentionBackend', 'AttentionImpl', 'AttentionMetadataBuilder'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | AttentionBackend；AttentionImpl；AttentionMetadataBuilder；AttentionMetadata；KVCacheSpec；block_table；slot_mapping；query_start_loc；seq_lens；ForwardContext | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `AttentionBackend` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionImpl` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionMetadataBuilder` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `AttentionMetadata` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVCacheSpec` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `block_table` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `slot_mapping` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `query_start_loc` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `seq_lens` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ForwardContext` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | Attention backend selection/factory 路径（以 registry/abstract 实现为准） | 根据设备能力、dtype、head size、block size、attention type 和 layout 选择实现。 | [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py) |
| 2 | `AttentionBackend.get_builder_cls()` | 提供 metadata builder 类型。 | 见 §1.1 源码入口地图 |
| 3 | `AttentionMetadataBuilder.build()` | 把 batch/request 视图转为 kernel 可消费的紧凑 metadata。 | 见 §1.1 源码入口地图 |
| 4 | `AttentionImpl.forward()` | 执行 KV 写入与 attention 计算的后端实现入口。 | 见 §1.1 源码入口地图 |
| 5 | `Attention.forward()` | 模型层统一入口，使用 forward context 中的 KV cache 与 metadata。 | 见 §1.1 源码入口地图 |
| 6 | `set_forward_context()` | 把本轮 metadata、slot mapping、cache 与运行模式注入上下文。 | 见 §1.1 源码入口地图 |
| 7 | `customize_spec()` | 按后端约束调整 KV cache spec/layout 等配置。 | 见 §1.1 源码入口地图 |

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
模型 Attention layer -> backend capability selection -> metadata builder -> block/slot mapping -> KV cache write -> attention kernel dispatch -> output projection
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![Attention Backend：Metadata、Backend 选择与 KV 访问主流程图](assets/10-02-main-flow.svg)

### 4.1 Backend/Impl/Builder 三角色
Backend 是能力与实现族的抽象入口，提供支持能力和 builder/impl 类型；Impl 承担具体 attention 运算实现；Builder 将本轮 InputBatch、block table、seq lens 等信息整理成后端所需 metadata。选择 backend 与构造 metadata 是两个不同阶段。

### 4.2 Backend selection 的约束
候选实现必须同时满足设备 compute capability、query/key/value dtype、head size、block size、attention type、KV cache layout、MLA/sparse/sliding-window 等能力。不能简单认为“某 GPU 默认用 FlashAttention”；真实选择受配置、安装的 kernel、模型结构和 cache spec 共同约束。

### 4.3 Metadata 的必要性
Python Request 对象结构动态、字段多且不适合 kernel 直接消费。Builder 把它转换成紧凑 tensor/标量元数据，例如 query_start_loc、seq_lens、block_table、slot_mapping、context lengths 等。这样 kernel 只处理规整的设备数据，减少 Python 解释和动态分支。

### 4.4 KV 读写路径
Attention layer 在 forward context 中拿到当前层 KV cache；先按 slot mapping 写入新 K/V，再由 attention impl 根据 block table 和 seq_lens 读取历史 K/V 并计算 attention。Prefix hit 只改变 block table 指向，不改变 attention 数学语义。

### 4.5 Graph 与 metadata 稳定性
CUDA Graph 捕获/重放要求 buffer 地址、shape 和执行路径受控。Builder 可能需要预分配/填充 metadata buffer，避免每次请求创建动态对象或改变内存布局。分析 graph bug 时同时检查 metadata 内容与 buffer 生命周期。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 模型 Attention layer | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | backend capability selection | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | metadata builder | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | block/slot mapping | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | KV cache write | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | attention kernel dispatch | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | output projection | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![Attention Backend：Metadata、Backend 选择与 KV 访问协作闭环](assets/10-03-collaboration.svg)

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

本篇重点对象：`AttentionBackend；AttentionImpl；AttentionMetadataBuilder；AttentionMetadata；KVCacheSpec；block_table；slot_mapping；query_start_loc；seq_lens；ForwardContext`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
2. [vllm/v1/attention/backends/registry.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/registry.py)
3. [vllm/v1/attention/layer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/layer.py)
4. [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
5. [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)

### 10.2 本地检索命令

```bash
rg -n "get_attn_backend|get_builder_cls|build|forward|forward" vllm/
rg -n "class .*|def .*" vllm/v1/attention/backends/abstract.py vllm/v1/attention/backends/registry.py vllm/v1/attention/layer.py vllm/v1/worker/gpu_model_runner.py vllm/v1/attention/backends/
```

### 10.3 建议验证场景

固定同一模型输入，切换 backend/dtype/block size；检查选择原因、metadata 形状、KV layout 和数值一致性；区分 builder 开销与 kernel 时间。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

把模型层的 attention 语义映射到适配设备、dtype、head size、KV layout 与 attention type 的实现后端。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| Attention backend selection/factory 路径（以 registry/abstract 实现为准） | 根据设备能力、dtype、head size、block size、attention type 和 layout 选择实现。 | [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py) |
| `AttentionBackend.get_builder_cls()` | 提供 metadata builder 类型。 | 见 §1.1 源码入口地图 |
| `AttentionMetadataBuilder.build()` | 把 batch/request 视图转为 kernel 可消费的紧凑 metadata。 | 见 §1.1 源码入口地图 |
| `AttentionImpl.forward()` | 执行 KV 写入与 attention 计算的后端实现入口。 | 见 §1.1 源码入口地图 |
| `Attention.forward()` | 模型层统一入口，使用 forward context 中的 KV cache 与 metadata。 | 见 §1.1 源码入口地图 |
| `set_forward_context()` | 把本轮 metadata、slot mapping、cache 与运行模式注入上下文。 | 见 §1.1 源码入口地图 |
| `customize_spec()` | 按后端约束调整 KV cache spec/layout 等配置。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/10-01-architecture.svg`：架构边界与状态归属。
- `assets/10-02-main-flow.svg`：主流程阶段图。
- `assets/10-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 10｜Attention Backend：Metadata、Backend 选择与 KV 访问

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Attention Backend 接口：** [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)  
> **Backend 目录：** [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)  
> **Backend 选择与工具：** [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)、[`backends/utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/utils.py)  
> **Model Runner 调用点：** [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)

本篇承接第 08 篇 `prepare_attn()`，解释 vLLM V1 的 Attention Backend 如何把统一的请求 / KV 信息转化为具体 Attention kernel 可消费的 metadata，并根据设备、dtype、head size、KV cache layout 和 block size 等条件选择可用实现。

**核心区分：**
- Attention Layer：模型计算图中的 Attention 模块；
- Attention Backend：选择具体实现、声明能力、提供 metadata builder；
- Attention Impl：具体实现前向计算的 Python / Triton / CUDA 调用层；
- Attention Metadata：本轮 batch 的序列长度、block table、query offset 等运行时描述；
- Kernel：真正执行 GPU 计算的底层算子。

---

## 1. Attention Backend 在整体系统中的位置


Model Runner 在每轮执行中已经准备好 InputBatch、BlockTables 和 Slot Mappings。ModelState / metadata builder 根据这些信息生成 Attention Metadata，Attention Layer 调用对应 Backend Impl，最后由 kernel 完成 KV 写入和 attention 计算。

### 1.1 为什么需要 Backend 抽象？

不同硬件和不同模型参数组合，适合的 Attention kernel 可能不同：

- NVIDIA GPU 上可能使用 FlashAttention、FlashInfer 或 Triton 路径；
- AMD GPU 有 ROCm / AITER 等实现；
- 不同 head size、dtype、KV cache dtype 对 kernel 的支持范围不同；
- MLA、Sparse Attention、Sliding Window、Cross Attention 等有不同的数据布局和计算约束；
- 不同 backend 对 block size、KV cache layout、head size 等有特定要求。

如果模型代码直接绑定一个 kernel，就很难适配不同硬件和模型配置。

Backend 抽象把“选择哪个实现”和“如何准备该实现需要的 metadata”从模型结构中分离出来。

---

## 2. Backend 的接口职责

Attention Backend 接口通常需要提供以下能力：

| 接口 / 能力 | 作用 |
|---|---|
| `get_name()` | Backend 名称 |
| `get_impl_cls()` | 返回具体 Attention Impl 类 |
| `get_builder_cls()` | 返回 metadata builder 类 |
| `get_supported_head_sizes()` | 支持的 head size |
| `supports_dtype()` | 支持的 activation dtype |
| `supports_kv_cache_dtype()` | 支持的 KV cache dtype |
| `supports_block_size()` | 支持的 kernel block size |
| `supports_attn_type()` | 支持的 attention type |
| `supported_kv_cache_layouts()` | 支持的 KV cache layout |
| `supports_sliding_window()` | 是否支持 sliding window |
| `supports_compute_capability()` | 设备能力约束 |
| `supports_combination()` | 判断一组参数组合是否可用 |
| `customize_spec()` | 按 backend 要求调整 KV cache spec |

具体接口会随固定分支版本有所变化，阅读时以该分支 `backend.py` 为准。

### 2.1 Backend / Impl / Builder 的关系

```text
AttentionBackend
   │
   ├─ get_impl_cls()
   │       └─ AttentionImpl
   │
   └─ get_builder_cls()
           └─ AttentionMetadataBuilder
```

Backend 是能力和工厂入口；Impl 负责计算；Builder 负责将当前 batch 的输入元数据变成 Impl 需要的 runtime metadata。

---

## 3. Backend 选择：为什么不是简单按 GPU 型号选一个？


Backend 选择需要综合多个约束。

### 3.1 设备能力

包括：

- device type；
- compute capability；
- 平台特性；
- 可用 CUDA / HIP / Triton kernel；
- 相关 runtime / dependency 是否存在。

### 3.2 Tensor dtype

Activation dtype 与 KV cache dtype 是不同维度：

- activation 可能是 FP16 / BF16 / FP32；
- KV cache 可能使用 auto、FP8 等不同存储格式。

某个 backend 支持 BF16 activation，不代表它支持所有 FP8 KV cache 格式。

### 3.3 Head Size / Head Size V

Attention backend 可能要求 Q/K head size 满足特定集合。有些实现还允许 V head size 与 K head size 不同，因此会有独立能力检查。

### 3.4 Block Size

Paged KV 的 block size 需要与 kernel 的读写粒度匹配。

某个 kernel 可能要求固定 block size，另一个 kernel 可能支持若干离散值或 `MultipleOf(N)`。Framework block size 与 kernel block size 的约束还可能通过 hybrid block 或 block packing 方式协调。

### 3.5 Attention Type

至少要区分：

- Decoder causal attention；
- Encoder-only attention；
- Encoder-decoder cross attention；
- MLA；
- Sparse attention；
- Sliding window 等特定语义。

一个 backend 即使支持常见 decoder attention，也不意味着支持 cross attention 或 sparse MLA。

### 3.6 KV Cache Layout

KV cache layout 决定 K/V 数据在物理 Tensor 中的维度顺序和组织方式。Backend 必须能正确解释这种 layout，不能只凭相同 dtype 就认为兼容。

---

## 4. Attention Metadata：为什么需要单独构建？

Attention kernel 需要的不只是 Q、K、V Tensor。对于变长请求和 paged KV，还需要大量运行时信息：

- 当前 batch 的 request 数；
- 每个 request 的 query token 数；
- `query_start_loc`；
- `seq_lens`；
- block table；
- slot mapping；
- causal / sliding window 参数；
- prefix cache / speculative token 相关边界；
- context parallel 的局部长度；
- encoder / decoder 的序列信息；
- KV cache group 与 layer 维度信息。

这些信息由 Attention Metadata 表达。

### 4.1 Metadata Builder 的职责

Builder 根据当前 InputBatch、BlockTables、SlotMappings 和 backend 类型，构造对应 backend 的 metadata。

不同 backend 的 kernel 需要的数据结构不一样，因此 builder 也可以是 backend-specific。

### 4.2 为什么不让 Kernel 自己读取 Python Request？

Kernel 不能直接理解 Python Request 对象、字典或 Scheduler 队列。必须先将这些信息转换为设备可访问的 Tensor / 索引结构。

这就是 Model Runner / ModelState / Metadata Builder 的价值：在进入 GPU kernel 前，把请求级控制信息变成适合设备执行的数据结构。

---

## 5. Paged KV：Block Table 与 Slot Mapping


第 05 篇已经介绍 KV Cache Manager 如何分配 blocks。本篇从 Attention 视角解释它们如何被访问。

### 5.1 逻辑 token block 到物理 block

假设 block size = 16：

```text
Token position:       0 ... 15 | 16 ... 31 | 32 ... 47
Logical block index:       0    |     1     |     2
Physical block ID:        17    |    42     |    11
```

逻辑上连续的 token block 可以映射到不连续的物理 block。Attention kernel 通过 block table 查找正确的 K/V 数据。

### 5.2 Slot Mapping

本轮新 token 的 K/V 需要写入某个物理 block 的 slot。

简化公式：

\[
\text{slot} =
\text{physical\_block\_id}\times\text{block\_size}
+\text{offset}
\]

其中：

\[
\text{logical\_block} =
\left\lfloor\frac{\text{token\_position}}{\text{block\_size}}\right\rfloor
\]

\[
\text{offset} =
\text{token\_position}\bmod\text{block\_size}
\]

真实实现还会考虑多 KV groups、不同 cache layout、层映射和并行分片。

### 5.3 Attention 为什么既需要 Block Table 又需要 Slot Mapping？

- Block Table：用于找到请求历史 token 的物理 KV blocks；
- Slot Mapping：用于把当前新 token 的 K/V 写到正确物理位置。

一个偏向历史读取，一个偏向当前写入，但两者共同保证 Paged KV 的正确访问。

---

## 6. Attention Layer：模型 forward 中的统一调用点

模型中的 Attention layer 通常接收 query、key、value，并通过 Attention backend 完成：

1. 处理 K/V cache 写入；
2. 根据当前 metadata 读取历史 KV；
3. 执行 attention；
4. 返回 attention output。

它把模型结构与具体 backend 实现分离开来。模型代码只需要构造 Attention layer 并在 forward 中调用它，不必为每种硬件写一套独立 Transformer block。

### 6.1 KV Cache 写入与 Attention 计算

在常见 causal attention 中，本轮输入 token 的 K/V 会写入对应 KV cache slots，然后 attention 计算根据 query 和历史 KV 做加权聚合。

部分 backend 将 KV cache update 与 attention forward 融合；另一些实现可能通过单独的 cache update kernel 完成写入。

所以不能假设所有 backend 的 K/V 写入都发生在完全相同的函数或 kernel 中。

### 6.2 Prefix Cache 命中

Prefix Cache 命中的历史 KV 已经存在于 block table 指向的物理 blocks 中。Attention 计算可以直接读取这些 blocks，而不需要重算全部历史 K/V。

但当前 token 的新 K/V 仍需按本轮 slot mapping 写入。

---

## 7. Prefill 与 Decode 的 Attention 差异

### 7.1 Prefill

Prefill 一般有较长 query，涉及多个新 token 的并行计算。Attention kernel 需要处理：

- query start offsets；
- 变长 query；
- prompt 的 causal mask；
- prefix cache 已有上下文；
- chunked prefill 的 context 边界。

### 7.2 Decode

Decode 通常每个请求每轮只产生少量 query token，但需要访问较长的历史 KV。

其性能往往更容易受到 KV cache 带宽、block table 访问、kernel launch 和小 batch 效率影响。

### 7.3 Backend 可能有不同 kernel 路径

同一个 backend 可能针对 Prefill 和 Decode 使用不同 kernel 或不同 metadata 路径。Backend 不一定等于单个 kernel 函数。

---

## 8. MLA / Sparse / Sliding Window / Cross Attention

### 8.1 MLA

Multi-head Latent Attention 的缓存表示与传统 K/V head layout 不同。Backend 可能需要专门的 KV cache spec、压缩表示或不同 attention kernel。

### 8.2 Sparse Attention

Sparse Attention 不一定读取完整历史 KV，而是根据稀疏索引、选择器或模型策略访问部分 token / block。其 metadata 通常还包含 sparse index / selected block 等信息。

### 8.3 Sliding Window

Sliding Window Attention 只需要读取窗口范围内的历史 KV。Backend 必须正确应用窗口边界，Manager 则负责在安全条件下释放窗口之外的 block。

### 8.4 Cross Attention

Cross Attention 的 Query 来自 decoder，而 K/V 来自 encoder 输出。它与 self-attention 的 K/V 产生时机和 cache 生命周期不同，因此 backend 必须明确支持对应 AttentionType。

---

## 9. KV Cache Dtype / Layout 与 Kernel 约束

### 9.1 KV Cache dtype

KV cache 可以使用低精度存储以减少显存占用和带宽消耗。量化 KV cache 需要 scale / quantization metadata，并且 backend 必须支持对应 dtype。

### 9.2 Layout

Layout 决定 K/V 的维度组织。不同 backend 可能要求：

- block 维度在前；
- head 维度在前；
- K/V 交错或分开；
- 对 MLA 使用特殊 packed layout。

### 9.3 `customize_spec()`

某些 backend 的 kernel 要求特定的 KV page packing。Backend 可以通过 `customize_spec()` 调整 KV cache spec，使 framework 的分配和 kernel 的读写布局保持一致。

这说明 Backend 不只是选择一个 kernel，它还可能影响 KV cache 的资源规格。

---

## 10. 与 CUDA Graph / Forward Context 的关系

Model Runner 会在每轮执行前选择 eager / piecewise / full CUDA Graph 路径，并构建 forward context。

Attention Metadata 通常需要与当前 batch shape 和 graph capture / replay 条件兼容。

### 10.1 为什么 Metadata Builder 需要考虑 CUDA Graph？

Full graph replay 要求输入地址和 metadata buffer 的组织方式符合 capture 约束。若每轮动态创建不稳定的 metadata Tensor，可能破坏 graph replay 的正确性或性能。

因此 Model Runner 会准备可复用 buffer，metadata builder 负责将当前 batch 数据写入适当的结构。

### 10.2 Forward Context

模型 Attention layer 在 forward 时可以通过 forward context 获取本轮 attention metadata、slot mapping 和其他执行信息。

这让模型结构与本轮 batch 的具体调度信息解耦。

---

## 11. 性能分析：Attention Backend 看什么

| 指标 / 现象 | 可能瓶颈 | 检查方向 |
|---|---|---|
| Prefill 慢 | 长序列 attention 计算量、kernel 路径、mask / metadata | Prefill backend / query shape |
| Decode TPOT 高 | KV bandwidth、block gather、kernel launch | Decode backend / block table |
| Backend fallback | dtype / head size / block size 不兼容 | supports_* 能力检查 |
| CUDA Graph 不命中 | batch shape / metadata 动态性 | graph eligibility / metadata buffers |
| KV cache 带宽高 | 历史 KV 读取量大、layout 不理想 | cache dtype / layout / sequence length |
| 多模态 attention 慢 | cross attention / encoder metadata | AttentionType / encoder cache |
| Sliding Window 内存未下降 | block 生命周期或异步安全边界 | KV manager / processed token |

---

## 12. 从 Linux 内核 / RDMA 视角理解 Attention Backend

| vLLM 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| Backend registry | 设备能力匹配 / 驱动选择 | 不是 Linux bus driver model |
| supports_* | 硬件能力与参数约束检查 | 不是 ioctl capability |
| Metadata Builder | 设备命令描述符准备 | 不是硬件 DMA descriptor |
| Block Table | 逻辑到物理资源映射 | 不是 CPU 页表 |
| Slot Mapping | 设备写入地址映射 | 不是 DMA address translation |
| Attention Impl | 算法执行适配层 | 不等于底层 kernel |
| Kernel | GPU 设备算子 | 不等于 CPU kernel |

你可以把 Backend 看成“算法实现与设备能力之间的适配层”，Metadata Builder 则把上层请求和 KV 资源状态转化为 kernel 能够消费的运行时描述。

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：从 `prepare_attn()` 看 Model Runner 如何构建 attention metadata。
2. [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)：理解 Backend / Impl / Metadata Builder 接口。
3. [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)：理解 backend selection。
4. [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)：选一个平台 backend 深入。
5. [`model_executor/layers/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers/attention)：理解模型 Attention layer 如何调用 backend。
6. [`gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)：理解 backend 初始化与 KV cache / attention 相关工具。
7. [`gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)：理解物理 block mapping。

### 13.1 关键入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `GPUModelRunner.prepare_attn` | 由 InputBatch 准备 block table / slot mapping | 见 §1.1 源码入口地图 |
| `ModelState.prepare_attn` | 构造模型 / backend 相关 metadata | 见 §1.1 源码入口地图 |
| `AttentionBackend` | Backend 能力与实现接口 | 见 §1.1 源码入口地图 |
| `get_attn_backend` | 根据配置选择 backend | 见 §1.1 源码入口地图 |
| `AttentionMetadataBuilder` | 构建运行时 metadata | 见 §1.1 源码入口地图 |
| `AttentionImpl` | 实现 attention 前向 | 见 §1.1 源码入口地图 |
| `Attention` layer | 模型 forward 中的统一 Attention 调用层 | [attention/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers/attention) |
| `build_slot_mappings_by_layer` | 按层构造 slot mapping | 见 §1.1 源码入口地图 |

> 行号策略：本篇已核对固定分支 Model Runner 中 `prepare_attn()` 的调用链；Backend interface / selector 文件的 Blob 页面本轮未能稳定读取，因此不标注未经确认的行号。

---

## 14. 本篇总结

Attention Backend 的完整主链可以记成：

```text
GPUModelRunner
     │
     ▼
InputBatch + BlockTables + SlotMappings
     │
     ▼
ModelState / Metadata Builder
     │
     ▼
Attention Metadata
     │
     ▼
Attention Layer
     │
     ▼
Backend Selection / AttentionImpl
     │
     ▼
Attention Kernel
     │
     ├─ 写入当前 K/V
     ├─ 按 Block Table 读取历史 KV
     └─ 计算 Attention Output
```

请记住：

1. Backend 不是 kernel 本身，它声明能力并提供 Impl / Builder。
2. Metadata Builder 把请求级信息转换成 backend-specific runtime metadata。
3. Block Table 解决历史 KV 的物理读取映射；Slot Mapping 解决新 K/V 的写入位置。
4. Backend 选择必须同时考虑设备、dtype、head size、block size、attention type 和 KV layout。
5. Prefill / Decode、MLA / Sparse、Sliding Window / Cross Attention 可能走不同 backend 或 kernel 路径。

**下一篇：11｜CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子。**


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

# 10｜Attention Backend：Metadata、Backend 选择与 KV 访问

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Attention Backend 接口：** [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)  
> **Backend 目录：** [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)  
> **Backend 选择与工具：** [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)、[`backends/utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/utils.py)  
> **Model Runner 调用点：** [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)

本篇承接第 08 篇 `prepare_attn()`，解释 vLLM V1 的 Attention Backend 如何把统一的请求 / KV 信息转化为具体 Attention kernel 可消费的 metadata，并根据设备、dtype、head size、KV cache layout 和 block size 等条件选择可用实现。

**核心区分：**
- Attention Layer：模型计算图中的 Attention 模块；
- Attention Backend：选择具体实现、声明能力、提供 metadata builder；
- Attention Impl：具体实现前向计算的 Python / Triton / CUDA 调用层；
- Attention Metadata：本轮 batch 的序列长度、block table、query offset 等运行时描述；
- Kernel：真正执行 GPU 计算的底层算子。

---

## 1. Attention Backend 在整体系统中的位置

![Attention Backend 架构](assets/attention-backend-architecture.svg)

Model Runner 在每轮执行中已经准备好 InputBatch、BlockTables 和 Slot Mappings。ModelState / metadata builder 根据这些信息生成 Attention Metadata，Attention Layer 调用对应 Backend Impl，最后由 kernel 完成 KV 写入和 attention 计算。

### 1.1 为什么需要 Backend 抽象？

不同硬件和不同模型参数组合，适合的 Attention kernel 可能不同：

- NVIDIA GPU 上可能使用 FlashAttention、FlashInfer 或 Triton 路径；
- AMD GPU 有 ROCm / AITER 等实现；
- 不同 head size、dtype、KV cache dtype 对 kernel 的支持范围不同；
- MLA、Sparse Attention、Sliding Window、Cross Attention 等有不同的数据布局和计算约束；
- 不同 backend 对 block size、KV cache layout、head size 等有特定要求。

如果模型代码直接绑定一个 kernel，就很难适配不同硬件和模型配置。

Backend 抽象把“选择哪个实现”和“如何准备该实现需要的 metadata”从模型结构中分离出来。

---

## 2. Backend 的接口职责

Attention Backend 接口通常需要提供以下能力：

| 接口 / 能力 | 作用 |
|---|---|
| `get_name()` | Backend 名称 |
| `get_impl_cls()` | 返回具体 Attention Impl 类 |
| `get_builder_cls()` | 返回 metadata builder 类 |
| `get_supported_head_sizes()` | 支持的 head size |
| `supports_dtype()` | 支持的 activation dtype |
| `supports_kv_cache_dtype()` | 支持的 KV cache dtype |
| `supports_block_size()` | 支持的 kernel block size |
| `supports_attn_type()` | 支持的 attention type |
| `supported_kv_cache_layouts()` | 支持的 KV cache layout |
| `supports_sliding_window()` | 是否支持 sliding window |
| `supports_compute_capability()` | 设备能力约束 |
| `supports_combination()` | 判断一组参数组合是否可用 |
| `customize_spec()` | 按 backend 要求调整 KV cache spec |

具体接口会随固定分支版本有所变化，阅读时以该分支 `backend.py` 为准。

### 2.1 Backend / Impl / Builder 的关系

```text
AttentionBackend
   │
   ├─ get_impl_cls()
   │       └─ AttentionImpl
   │
   └─ get_builder_cls()
           └─ AttentionMetadataBuilder
```

Backend 是能力和工厂入口；Impl 负责计算；Builder 负责将当前 batch 的输入元数据变成 Impl 需要的 runtime metadata。

---

## 3. Backend 选择：为什么不是简单按 GPU 型号选一个？

![Backend 选择流程](assets/attention-backend-selection.svg)

Backend 选择需要综合多个约束。

### 3.1 设备能力

包括：

- device type；
- compute capability；
- 平台特性；
- 可用 CUDA / HIP / Triton kernel；
- 相关 runtime / dependency 是否存在。

### 3.2 Tensor dtype

Activation dtype 与 KV cache dtype 是不同维度：

- activation 可能是 FP16 / BF16 / FP32；
- KV cache 可能使用 auto、FP8 等不同存储格式。

某个 backend 支持 BF16 activation，不代表它支持所有 FP8 KV cache 格式。

### 3.3 Head Size / Head Size V

Attention backend 可能要求 Q/K head size 满足特定集合。有些实现还允许 V head size 与 K head size 不同，因此会有独立能力检查。

### 3.4 Block Size

Paged KV 的 block size 需要与 kernel 的读写粒度匹配。

某个 kernel 可能要求固定 block size，另一个 kernel 可能支持若干离散值或 `MultipleOf(N)`。Framework block size 与 kernel block size 的约束还可能通过 hybrid block 或 block packing 方式协调。

### 3.5 Attention Type

至少要区分：

- Decoder causal attention；
- Encoder-only attention；
- Encoder-decoder cross attention；
- MLA；
- Sparse attention；
- Sliding window 等特定语义。

一个 backend 即使支持常见 decoder attention，也不意味着支持 cross attention 或 sparse MLA。

### 3.6 KV Cache Layout

KV cache layout 决定 K/V 数据在物理 Tensor 中的维度顺序和组织方式。Backend 必须能正确解释这种 layout，不能只凭相同 dtype 就认为兼容。

---

## 4. Attention Metadata：为什么需要单独构建？

Attention kernel 需要的不只是 Q、K、V Tensor。对于变长请求和 paged KV，还需要大量运行时信息：

- 当前 batch 的 request 数；
- 每个 request 的 query token 数；
- `query_start_loc`；
- `seq_lens`；
- block table；
- slot mapping；
- causal / sliding window 参数；
- prefix cache / speculative token 相关边界；
- context parallel 的局部长度；
- encoder / decoder 的序列信息；
- KV cache group 与 layer 维度信息。

这些信息由 Attention Metadata 表达。

### 4.1 Metadata Builder 的职责

Builder 根据当前 InputBatch、BlockTables、SlotMappings 和 backend 类型，构造对应 backend 的 metadata。

不同 backend 的 kernel 需要的数据结构不一样，因此 builder 也可以是 backend-specific。

### 4.2 为什么不让 Kernel 自己读取 Python Request？

Kernel 不能直接理解 Python Request 对象、字典或 Scheduler 队列。必须先将这些信息转换为设备可访问的 Tensor / 索引结构。

这就是 Model Runner / ModelState / Metadata Builder 的价值：在进入 GPU kernel 前，把请求级控制信息变成适合设备执行的数据结构。

---

## 5. Paged KV：Block Table 与 Slot Mapping

![Paged Attention 映射](assets/paged-attention-mapping.svg)

第 05 篇已经介绍 KV Cache Manager 如何分配 blocks。本篇从 Attention 视角解释它们如何被访问。

### 5.1 逻辑 token block 到物理 block

假设 block size = 16：

```text
Token position:       0 ... 15 | 16 ... 31 | 32 ... 47
Logical block index:       0    |     1     |     2
Physical block ID:        17    |    42     |    11
```

逻辑上连续的 token block 可以映射到不连续的物理 block。Attention kernel 通过 block table 查找正确的 K/V 数据。

### 5.2 Slot Mapping

本轮新 token 的 K/V 需要写入某个物理 block 的 slot。

简化公式：

\[
\text{slot} =
\text{physical\_block\_id}\times\text{block\_size}
+\text{offset}
\]

其中：

\[
\text{logical\_block} =
\left\lfloor\frac{\text{token\_position}}{\text{block\_size}}\right\rfloor
\]

\[
\text{offset} =
\text{token\_position}\bmod\text{block\_size}
\]

真实实现还会考虑多 KV groups、不同 cache layout、层映射和并行分片。

### 5.3 Attention 为什么既需要 Block Table 又需要 Slot Mapping？

- Block Table：用于找到请求历史 token 的物理 KV blocks；
- Slot Mapping：用于把当前新 token 的 K/V 写到正确物理位置。

一个偏向历史读取，一个偏向当前写入，但两者共同保证 Paged KV 的正确访问。

---

## 6. Attention Layer：模型 forward 中的统一调用点

模型中的 Attention layer 通常接收 query、key、value，并通过 Attention backend 完成：

1. 处理 K/V cache 写入；
2. 根据当前 metadata 读取历史 KV；
3. 执行 attention；
4. 返回 attention output。

它把模型结构与具体 backend 实现分离开来。模型代码只需要构造 Attention layer 并在 forward 中调用它，不必为每种硬件写一套独立 Transformer block。

### 6.1 KV Cache 写入与 Attention 计算

在常见 causal attention 中，本轮输入 token 的 K/V 会写入对应 KV cache slots，然后 attention 计算根据 query 和历史 KV 做加权聚合。

部分 backend 将 KV cache update 与 attention forward 融合；另一些实现可能通过单独的 cache update kernel 完成写入。

所以不能假设所有 backend 的 K/V 写入都发生在完全相同的函数或 kernel 中。

### 6.2 Prefix Cache 命中

Prefix Cache 命中的历史 KV 已经存在于 block table 指向的物理 blocks 中。Attention 计算可以直接读取这些 blocks，而不需要重算全部历史 K/V。

但当前 token 的新 K/V 仍需按本轮 slot mapping 写入。

---

## 7. Prefill 与 Decode 的 Attention 差异

### 7.1 Prefill

Prefill 一般有较长 query，涉及多个新 token 的并行计算。Attention kernel 需要处理：

- query start offsets；
- 变长 query；
- prompt 的 causal mask；
- prefix cache 已有上下文；
- chunked prefill 的 context 边界。

### 7.2 Decode

Decode 通常每个请求每轮只产生少量 query token，但需要访问较长的历史 KV。

其性能往往更容易受到 KV cache 带宽、block table 访问、kernel launch 和小 batch 效率影响。

### 7.3 Backend 可能有不同 kernel 路径

同一个 backend 可能针对 Prefill 和 Decode 使用不同 kernel 或不同 metadata 路径。Backend 不一定等于单个 kernel 函数。

---

## 8. MLA / Sparse / Sliding Window / Cross Attention

### 8.1 MLA

Multi-head Latent Attention 的缓存表示与传统 K/V head layout 不同。Backend 可能需要专门的 KV cache spec、压缩表示或不同 attention kernel。

### 8.2 Sparse Attention

Sparse Attention 不一定读取完整历史 KV，而是根据稀疏索引、选择器或模型策略访问部分 token / block。其 metadata 通常还包含 sparse index / selected block 等信息。

### 8.3 Sliding Window

Sliding Window Attention 只需要读取窗口范围内的历史 KV。Backend 必须正确应用窗口边界，Manager 则负责在安全条件下释放窗口之外的 block。

### 8.4 Cross Attention

Cross Attention 的 Query 来自 decoder，而 K/V 来自 encoder 输出。它与 self-attention 的 K/V 产生时机和 cache 生命周期不同，因此 backend 必须明确支持对应 AttentionType。

---

## 9. KV Cache Dtype / Layout 与 Kernel 约束

### 9.1 KV Cache dtype

KV cache 可以使用低精度存储以减少显存占用和带宽消耗。量化 KV cache 需要 scale / quantization metadata，并且 backend 必须支持对应 dtype。

### 9.2 Layout

Layout 决定 K/V 的维度组织。不同 backend 可能要求：

- block 维度在前；
- head 维度在前；
- K/V 交错或分开；
- 对 MLA 使用特殊 packed layout。

### 9.3 `customize_spec()`

某些 backend 的 kernel 要求特定的 KV page packing。Backend 可以通过 `customize_spec()` 调整 KV cache spec，使 framework 的分配和 kernel 的读写布局保持一致。

这说明 Backend 不只是选择一个 kernel，它还可能影响 KV cache 的资源规格。

---

## 10. 与 CUDA Graph / Forward Context 的关系

Model Runner 会在每轮执行前选择 eager / piecewise / full CUDA Graph 路径，并构建 forward context。

Attention Metadata 通常需要与当前 batch shape 和 graph capture / replay 条件兼容。

### 10.1 为什么 Metadata Builder 需要考虑 CUDA Graph？

Full graph replay 要求输入地址和 metadata buffer 的组织方式符合 capture 约束。若每轮动态创建不稳定的 metadata Tensor，可能破坏 graph replay 的正确性或性能。

因此 Model Runner 会准备可复用 buffer，metadata builder 负责将当前 batch 数据写入适当的结构。

### 10.2 Forward Context

模型 Attention layer 在 forward 时可以通过 forward context 获取本轮 attention metadata、slot mapping 和其他执行信息。

这让模型结构与本轮 batch 的具体调度信息解耦。

---

## 11. 性能分析：Attention Backend 看什么

| 指标 / 现象 | 可能瓶颈 | 检查方向 |
|---|---|---|
| Prefill 慢 | 长序列 attention 计算量、kernel 路径、mask / metadata | Prefill backend / query shape |
| Decode TPOT 高 | KV bandwidth、block gather、kernel launch | Decode backend / block table |
| Backend fallback | dtype / head size / block size 不兼容 | supports_* 能力检查 |
| CUDA Graph 不命中 | batch shape / metadata 动态性 | graph eligibility / metadata buffers |
| KV cache 带宽高 | 历史 KV 读取量大、layout 不理想 | cache dtype / layout / sequence length |
| 多模态 attention 慢 | cross attention / encoder metadata | AttentionType / encoder cache |
| Sliding Window 内存未下降 | block 生命周期或异步安全边界 | KV manager / processed token |

---

## 12. 从 Linux 内核 / RDMA 视角理解 Attention Backend

| vLLM 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| Backend registry | 设备能力匹配 / 驱动选择 | 不是 Linux bus driver model |
| supports_* | 硬件能力与参数约束检查 | 不是 ioctl capability |
| Metadata Builder | 设备命令描述符准备 | 不是硬件 DMA descriptor |
| Block Table | 逻辑到物理资源映射 | 不是 CPU 页表 |
| Slot Mapping | 设备写入地址映射 | 不是 DMA address translation |
| Attention Impl | 算法执行适配层 | 不等于底层 kernel |
| Kernel | GPU 设备算子 | 不等于 CPU kernel |

你可以把 Backend 看成“算法实现与设备能力之间的适配层”，Metadata Builder 则把上层请求和 KV 资源状态转化为 kernel 能够消费的运行时描述。

---

## 13. 源码阅读路线

固定分支建议按以下顺序：

1. [`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)：从 `prepare_attn()` 看 Model Runner 如何构建 attention metadata。
2. [`vllm/v1/attention/backend.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py)：理解 Backend / Impl / Metadata Builder 接口。
3. [`vllm/v1/attention/selector.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py)：理解 backend selection。
4. [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)：选一个平台 backend 深入。
5. [`model_executor/layers/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers/attention)：理解模型 Attention layer 如何调用 backend。
6. [`gpu/attn_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py)：理解 backend 初始化与 KV cache / attention 相关工具。
7. [`gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)：理解物理 block mapping。

### 13.1 关键入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `GPUModelRunner.prepare_attn` | 由 InputBatch 准备 block table / slot mapping | [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) |
| `ModelState.prepare_attn` | 构造模型 / backend 相关 metadata | [model_states/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker/gpu/model_states) |
| `AttentionBackend` | Backend 能力与实现接口 | [backend.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py) |
| `get_attn_backend` | 根据配置选择 backend | [selector.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/selector.py) |
| `AttentionMetadataBuilder` | 构建运行时 metadata | [backend.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backend.py) |
| `AttentionImpl` | 实现 attention 前向 | [backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends) |
| `Attention` layer | 模型 forward 中的统一 Attention 调用层 | [attention/](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers/attention) |
| `build_slot_mappings_by_layer` | 按层构造 slot mapping | [attn_utils.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/attn_utils.py) |

> 行号策略：本篇已核对固定分支 Model Runner 中 `prepare_attn()` 的调用链；Backend interface / selector 文件的 Blob 页面本轮未能稳定读取，因此不标注未经确认的行号。

---

## 14. 本篇总结

Attention Backend 的完整主链可以记成：

```text
GPUModelRunner
     │
     ▼
InputBatch + BlockTables + SlotMappings
     │
     ▼
ModelState / Metadata Builder
     │
     ▼
Attention Metadata
     │
     ▼
Attention Layer
     │
     ▼
Backend Selection / AttentionImpl
     │
     ▼
Attention Kernel
     │
     ├─ 写入当前 K/V
     ├─ 按 Block Table 读取历史 KV
     └─ 计算 Attention Output
```

请记住：

1. Backend 不是 kernel 本身，它声明能力并提供 Impl / Builder。
2. Metadata Builder 把请求级信息转换成 backend-specific runtime metadata。
3. Block Table 解决历史 KV 的物理读取映射；Slot Mapping 解决新 K/V 的写入位置。
4. Backend 选择必须同时考虑设备、dtype、head size、block size、attention type 和 KV layout。
5. Prefill / Decode、MLA / Sparse、Sliding Window / Cross Attention 可能走不同 backend 或 kernel 路径。

**下一篇：11｜CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子。**
