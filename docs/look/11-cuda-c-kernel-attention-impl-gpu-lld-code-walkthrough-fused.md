# 11｜CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 11  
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

**本章核心问题：** Python 层调用的 attention / fused op 最终如何落到 C++、CUDA 或 Triton 实现，性能由哪些计算与内存因素决定？

**设计关注点：** 从模型/Attention 调用点下钻到 custom op、C++ binding、CUDA/Triton kernel，理解算子输入输出、GPU 执行层级、访存与并行策略。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **模型算子语义** | AttentionImpl / op wrapper | 定义计算的数学语义与张量合同 |
| **语言边界** | Custom Op / C++ binding | 参数校验、类型转换与 native dispatch |
| **执行实现** | CUDA / Triton kernel | 线程块、warp、tile 与流水线实现 |
| **数据布局** | Tensor stride / KV layout | 决定访存合并、索引与缓存行为 |
| **性能约束** | occupancy / bandwidth / compute | 决定 kernel 的吞吐与延迟 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. Model / AttentionImpl 调用算子接口
2. Python custom op 或 wrapper 进行参数与 dispatch
3. C++ binding / extension 将 Python Tensor 与 native 实现连接
4. CUDA / Triton kernel 根据 grid、block、warp 与 tile 配置启动
5. kernel 读取 query、KV cache 与 metadata
6. 执行 attention / quantization / sampling 等并行计算
7. 将结果写回输出 tensor 或 KV cache
8. 上层 Model Runner 继续消费输出

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** Kernel 通常不拥有请求生命周期或 KV block 分配策略；它消费上层准备好的 tensor、block table 和 metadata，并按既定 layout 读写设备内存。其输出被 Model Runner / Model forward 继续消费。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

Python 调用返回、kernel launch 返回、CUDA stream 中 kernel 完成以及结果可被 host 读取是不同时间点。异步 stream 语义不能被普通同步函数调用图替代。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 Python 层包装函数当成 kernel 本体
- 把 CUDA thread、warp、block、grid 混成一个执行单元
- 只分析 FLOPs 而忽略 KV 访存和带宽
- 把 kernel launch 返回当作设备计算完成

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)
- [`vllm/attention/ops/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/attention/ops/)
- [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/)
- [`vllm/_custom_ops.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py)
- [`vllm/utils/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/utils/)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 固定分支源码审计补充：Triton Paged Attention 的 Python → JIT Kernel 执行链

> 本节选取仓库内可完整追踪的 `TRITON_ATTN` 路径作为代表性 kernel slice。它是 Triton JIT kernel，不是 C++/CUDA `.cu` kernel；本节不会把 Triton 代码误称为 C++ binding。FlashAttention backend 的另一条路径会调用 `vllm_flash_attn` 扩展，本节将其视为独立 native dependency 边界，不把外部库内部实现冒充成当前仓库源码。

### 9.1 从 Backend / Impl 到 Triton kernel 的入口关系

`TritonAttentionBackend` 声明 `get_impl_cls() -> TritonAttentionImpl`、`get_builder_cls() -> TritonAttentionMetadataBuilder`，并声明其支持的 dtype、KV cache dtype、block size（16 的倍数）、attention type、sliding window、RSWA、batch invariance 等能力。`TritonAttentionMetadataBuilder.build()` 将 `CommonAttentionMetadata` 复制为 `TritonAttentionMetadata`，并准备 2D/3D split-KV 所需的 scratch buffers。

`TritonAttentionImpl.forward()` 的输入合同是 Q/K/V、KV cache、`TritonAttentionMetadata` 和 output buffer。Encoder / Encoder-only attention 走无 KV cache 的 `_forward_encoder_attention()`；Decoder / Cross-attention 先解析 KV cache 的逻辑 layout 与量化 scale，再调用 `unified_attention()`。因此这一条路径的关键调用链是：

`GPUModelRunner → model forward → Attention layer → TritonAttentionImpl.forward() → unified_attention() → kernel_unified_attention[grid]()`。

- [`TritonAttentionMetadataBuilder`，triton_attn.py L87-L280](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/triton_attn.py#L87-L280)
- [`TritonAttentionBackend` 能力声明，triton_attn.py L282-L377](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/triton_attn.py#L282-L377)
- [`TritonAttentionImpl.forward()`，triton_attn.py L553-L700](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/triton_attn.py#L553-L700)

### 9.2 KV 写入和 Attention 读取分离

`TritonAttentionBackend.forward_includes_kv_cache_update = False`。因此该 backend 的 `forward()` 只负责读取已有 KV cache 并计算 attention；新 token 的 K/V 写入通过 `TritonAttentionImpl.do_kv_cache_update()` 单独执行。普通量化路径会将 KV cache 转成 K/V view 后调用 `triton_reshape_and_cache_flash()`；per-token-head quant 路径会先准备 scale cache view，再调用 `triton_reshape_and_cache_flash_per_token_head_quant()`。

这一区分很关键：`slot_mapping` 参与的是 K/V 写入目标 slot 的确定；`block_table` 参与的是历史 KV 读取时逻辑 block 到物理 block 的查找。它们是同一 KV cache 生命周期的两个方向，但调用点和数据用途不同。

- [`forward_includes_kv_cache_update = False`，triton_attn.py L322-L323](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/triton_attn.py#L322-L323)
- [`do_kv_cache_update()`，triton_attn.py L758-L803](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/triton_attn.py#L758-L803)
- [`forward()` 的 K/V cache view 与统一 Attention 调用，triton_attn.py L612-L699](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/triton_attn.py#L612-L699)

### 9.3 unified_attention：先判定语义与数据布局，再选择 2D / 3D launch

`unified_attention()` 是 Python/Triton wrapper，不是 kernel 本体。它首先识别 KV quant mode：INT4 per-token-head 走独立 `unified_attention_int4()`；其他模式继续走统一 kernel。随后根据 Q shape、head size、GQA ratio、block size、query length、seq count、sliding window、MM prefix、RSWA、batch invariance、device family 和 scratch buffer 容量决定 launch 参数。

主要决策包括：

- `BLOCK_M` / `BLOCK_Q`：根据 `num_queries_per_kv` 组织 Q tile；`HEAD_SIZE_PADDED` 对齐到 next power of two。
- `TILE_SIZE_PREFILL` / `TILE_SIZE_DECODE`：prefill 与 decode 使用不同 K/V tile 尺寸。
- `use_3d`：在短 query、causal、足够 scratch、batch 不变性关闭且 2D grid 可能不足以填满 SM 时启用 split-KV 3D；prefill、多 query 特殊情况、MM prefix、非 causal 或 batch-invariant 会倾向 2D。
- `grid`：2D 为 `(total_num_q_blocks, num_kv_heads)`；3D 增加 `num_par_softmax_segments` 维度。
- Tensor Descriptor：只有满足 block size、head size、GQA ratio 和连续 stride 条件时才启用 Q/O descriptor 路径；否则使用 pointer arithmetic，避免 descriptor shape 与实际 padding 不一致。

- [`unified_attention()` 输入合同与 INT4 分流，triton_unified_attention.py L936-L1042](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L936-L1042)
- [`BLOCK_M/BLOCK_Q`、tile 与 2D/3D 选择，triton_unified_attention.py L1058-L1233](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L1058-L1233)
- [`grid` 与 kernel launch 参数，triton_unified_attention.py L1362-L1482](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L1362-L1482)

### 9.4 kernel_unified_attention：一个 program 的计算与访存责任

`kernel_unified_attention` 是 `@triton.jit` kernel。其 program id 语义为：`program_id(0)` 选择 Q block，`program_id(1)` 选择 KV head，3D 模式下 `program_id(2)` 选择 split-KV segment。`resolve_seq_and_query_len()` 把全局 Q block 映射回 request index、request 内 Q block、batch token 起点、query length 和 sequence length；超出本 request query 范围的 block 直接 return。

随后 kernel 生成 Q tile 的 token/head/feature offset，读取 Q；根据 `block_table` 和当前 KV tile 的逻辑 block index 取出 physical block id，再结合 `BLOCK_SIZE` 内偏移与 K/V strides 读取 KV tile。它不会把一条请求的所有历史 KV 复制成连续大 Tensor，而是按 paged block table 逐 tile gather。

每个 KV tile 的计算阶段：

1. 将 KV tile cast / dequantize 到与 Q 匹配的计算 dtype；per-token-head quant 时读取对应 token/head scale。
2. 通过 `compute_kv_seq_mask()` 组合 causal、sliding-window、MM prefix、RSWA、chunked attention 等可见性条件。
3. 计算 `S = scale * QKᵀ`，并按需叠加 softcap、ALiBi、QQ bias。
4. `softmax_step(S, M, L)` 更新 online softmax 的 running max / denominator，并返回当前 tile 的归一化权重 P 和重标定系数 alpha。
5. 先将旧 accumulator 乘 alpha，再累加当前 tile 的 `P @ V`；FP8 / per-token-head quant 分支会在 P 或 V 上融合缩放，避免额外完整 Tensor pass。

2D 模式在 epilogue 中除以累计 softmax denominator 后直接写 output；3D 模式只写当前 segment 的 partial output、max 和 exp-sum，最终由 `reduce_segments` 做跨 segment 稳定归并。

- [`kernel_unified_attention()` program id、Q tile 与 block table 地址映射，triton_unified_attention.py L272-L489](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L272-L489)
- [`compute_tile_loop_bounds()` 与 paged K/V tile load，triton_unified_attention.py L498-L643](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L498-L643)
- [`QK score / mask / online softmax / PV accumulate，triton_unified_attention.py L644-L698`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L644-L698)
- [`2D / 3D epilogue，triton_unified_attention.py L699-L794`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L699-L794)

### 9.5 Split-KV 的 partial result 为什么需要 reduce_segments

当 3D split-KV 被启用，同一个 query block 的历史 KV sequence 被拆成多个 segment 并行处理。每个 segment 独立得到：

- `segm_output`：该 segment 的未最终归一化输出累积；
- `segm_max`：online softmax 的局部最大值 M；
- `segm_expsum`：局部指数和 L。

不同 segment 的最大值不同，不能直接把 partial output 相加。`reduce_segments()` 先求所有有效 segment 的 `overall_max`，再计算 `exp(segm_max - overall_max)` 的缩放因子，重标定每个 segment 的 exp-sum 和输出，求和后除以整体 exp-sum，得到数值稳定的最终 output。无效 segment 的 M=-inf / L=0 不参与整体最大值和加权和。

- [`reduce_segments()`，triton_unified_attention.py L796-L892](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L796-L892)
- [`unified_attention()` 3D launch 后调用 reduce_segments，L1483-L1505](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/ops/triton_unified_attention.py#L1483-L1505)

![TRITON_ATTN 从 AttentionImpl 到 Triton JIT kernel 的调用链](assets/11-triton-attention-call-chain-audited.svg)

![Paged KV 的 2D / 3D split-KV 执行与稳定归并](assets/11-triton-attention-splitkv-audited.svg)

### 9.6 C++ / CUDA KV Cache 写入完整纵向链：AttentionImpl → torch.ops → stable ABI → CUDA kernel

除前述 Triton Attention read path 外，固定分支还提供了一条可以在仓库内从 Python 完整追踪到 `.cu` kernel 的 KV cache 写入路径。以 `FlashAttentionImpl.do_kv_cache_update()` 为例：

`FlashAttentionImpl.do_kv_cache_update()`
→ `fa_utils.reshape_and_cache_flash`
→ `vllm._custom_ops.reshape_and_cache_flash()`
→ `torch.ops._C_cache_ops.reshape_and_cache_flash`
→ `STABLE_TORCH_LIBRARY_FRAGMENT` schema / `STABLE_TORCH_LIBRARY_IMPL` registration
→ C++ host wrapper `reshape_and_cache_flash()`
→ `CALL_RESHAPE_AND_CACHE_FLASH` macro
→ `reshape_and_cache_flash_kernel` 或 asymmetric variant。

**Python backend 入口。** `FlashAttentionBackend.forward_includes_kv_cache_update=False`，因此 K/V 写入由 `FlashAttentionImpl.do_kv_cache_update()` 独立完成。该方法将 KV cache 按 `[B,H,N,2D]` 视图拆成 key/value cache，保留 `slot_mapping` 原始长度，并调用 `reshape_and_cache_flash()`；源码注释明确说明 V1 中 K/V Tensor 可能含 CUDA Graph padding，而 `slot_mapping` 不含 padding，因此 C++ op 用 slot_mapping 的长度确定实际写入 token 数。

- [`FlashAttentionImpl.do_kv_cache_update()`，flash_attn.py L1427-L1459](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/flash_attn.py#L1427-L1459)
- [`fa_utils` 按平台导入 reshape_and_cache_flash，fa_utils.py L15-L60](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/fa_utils.py#L15-L60)
- [`_custom_ops.reshape_and_cache_flash()`，_custom_ops.py L2490-L2509](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py#L2490-L2509)

**算子 schema 与 dispatch registration。** `torch_bindings.cpp` 在 `_C_cache_ops` namespace 中定义 `reshape_and_cache_flash` schema，参数为 key/value、可变的 key/value cache、slot mapping、cache dtype 和 k/v scale。CUDA dispatch key 下把同名 op 绑定到 `reshape_and_cache_flash` C++ 函数指针。这个算子使用 stable ABI namespace `_C_cache_ops`，不是 Python `torch.ops.vllm.*` 复合算子，也不是 Triton kernel。

- [`STABLE_TORCH_LIBRARY_FRAGMENT(_C_cache_ops)` schema，torch_bindings.cpp L986-L1012](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/torch_bindings.cpp#L986-L1012)
- [`STABLE_TORCH_LIBRARY_IMPL(_C_cache_ops, CUDA)`，torch_bindings.cpp L1165-L1169](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/torch_bindings.cpp#L1165-L1169)
- [`REGISTER_EXTENSION(_C_stable_libtorch)`，torch_bindings.cpp L1195](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/torch_bindings.cpp#L1195)

**C++ host wrapper。** `reshape_and_cache_flash()` 先从 `slot_mapping.size(0)` 取得 `num_tokens`，读取 num_heads / head_size / v_head_size，设置 DeviceGuard 和 current CUDA stream，再校验 KV cache strides 与 K/V scale shape。`kv_cache_dtype` 为 NVFP4 时进入单独 dispatch（要求对应 SM100+ build）；其他 FP8/auto 路径根据 `key_cache.size(1)` 获取 block_size，并将输入 Tensor stride 转成 kernel 参数。若 `v_head_size == head_size`，使用 symmetric kernel，blockDim 为 `min(num_heads * head_size, 512)`；否则验证 key/value cache 共享 page/head geometry，使用 asymmetric kernel，每个 warp 处理一个 head，blockDim 为 `32 * min(num_heads, 16)`。

- [`reshape_and_cache_flash()` host validation / dtype / shape dispatch，cache_kernels.cu L861-L948](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/cache_kernels.cu#L861-L948)
- [`CALL_RESHAPE_AND_CACHE_FLASH` / asymmetric launch macro，cache_kernels.cu L836-L860](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/cache_kernels.cu#L836-L860)

**CUDA kernel 的索引和写入语义。** `reshape_and_cache_flash_kernel` 的 grid.x 对应 token：

1. `token_idx = blockIdx.x`，读取 `slot_idx = slot_mapping[token_idx]`；`slot_idx < 0` 的 padded / invalid token 直接 return。
2. 将一维 slot 解码为 `block_idx = slot_idx / block_size` 与 `block_offset = slot_idx % block_size`。
3. 通过 `block_stride`、`page_stride`、`head_stride` 和 input strides 定位 K/V 源与 KV cache 目标地址；这使 kernel 能适配 NHD / HND layout，而不是假设 Tensor contiguous。
4. 若 head 维连续且 scale 为 per-tensor，走 vectorized copy；否则以 warp 为单位按 head 读取，并用每 head 的 k/v scale 转换到 cache dtype。
5. `CopyWithScaleOp` 在 `kv_dt == kAuto` 时直接 cast；量化 cache 路径调用 `fp8::scaled_convert`，将 scale 融合进写入，不额外产生完整中间 Tensor。

Asymmetric variant 只在 `v_head_size != head_size` 时启用，单独保留 K/V head width，避免改变 symmetric kernel 的 codegen。`interleaved_v` 由另一个 `reshape_and_cache_kernel` 路径处理；不能把两种 cache layout 的地址公式混用。

- [`reshape_and_cache_flash_kernel`，cache_kernels.cu L315-L394](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/cache_kernels.cu#L315-L394)
- [`reshape_and_cache_flash_kernel_asym`，cache_kernels.cu L399-L456](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/cache_kernels.cu#L399-L456)
- [`CopyWithScaleOp`，cache_kernels.cu L238-L250](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/cache_kernels.cu#L238-L250)

![FlashAttention KV 写入从 Python custom op 到 C++ stable ABI 与 CUDA kernel 的完整调用链](assets/11-cpp-kv-cache-write-call-chain-audited.svg)

### 9.7 C++ / CUDA 路径与 Triton 路径的边界总结

| 比较项 | Triton Paged Attention read path | C++ / CUDA KV cache write path |
|---|---|---|
| Python 入口 | `TritonAttentionImpl.forward()` | `FlashAttentionImpl.do_kv_cache_update()` |
| wrapper | `unified_attention()` 普通 Python 函数 | `_custom_ops.reshape_and_cache_flash()` |
| dispatcher | Python import + Triton JIT launch | `torch.ops._C_cache_ops` stable ABI |
| kernel | `@triton.jit kernel_unified_attention` | `__global__ reshape_and_cache_flash_kernel` |
| 主要输入映射 | block_table → physical KV blocks | slot_mapping → physical KV slots |
| 主要输出 | Attention output Tensor | 写入已有 KV cache，不返回 Tensor |
| 同步语义 | Triton launch 在当前 stream 上排队 | C++ wrapper 使用 current CUDA stream，launch kernel |

这两条路径不是竞争关系：一个负责根据 paged KV 读取历史 K/V 并计算 attention；另一个负责将本轮新 K/V 写到 slot mapping 指定的 cache slot。两条链共同构成一次 Attention layer 的 KV 生命周期。

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子（详细设计 LLD · 深化修订版）

> 对应 HLD：`11-cuda-kernels.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 从 Python backend dispatch 追踪到 Triton/CUDA/C++ custom op，再解释 GPU 线程层次、访存和 attention 数学优化。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子架构图](assets/11-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)
- [vllm/attention/ops/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/attention/ops/)
- [csrc/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/)
- [vllm/_custom_ops.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py)
- [vllm/utils/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/utils/)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['Q/K/V', 'HBM', 'L2'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | Q/K/V；HBM；L2；shared memory；registers；CTA；warp；thread；grid；block_table；slot_mapping；CUDA stream；Tensor strides | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `Q/K/V` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `HBM` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `L2` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `shared memory` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `registers` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `CTA` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `warp` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `thread` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `grid` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `block_table` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `slot_mapping` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `CUDA stream` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Tensor strides` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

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
| 1 | `AttentionImpl.forward()` | 根据 metadata/KV layout 选择实际 attention 实现路径。 | 见 §1.1 源码入口地图 |
| 2 | Triton kernel wrapper（具体符号随 backend 实现变化） | 准备 grid、block/warp、dtype、stride 和 stream 等 launch 参数。 | [vllm/attention/ops/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/attention/ops/) |
| 3 | torch.ops / custom-op wrapper（具体注册符号随算子变化） | 将 Python API 绑定到编译扩展或注册算子。 | [csrc/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/) |
| 4 | C++ binding entry（具体函数由所选算子决定） | 校验参数、解析 Tensor/Scalar 并转调 CUDA 实现。 | [vllm/_custom_ops.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py) |
| 5 | CUDA kernel global function（具体 kernel 由 backend/算子决定） | 执行 CTA/warp/thread 级计算与 global/shared/register 数据搬运。 | [vllm/utils/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/utils/) |
| 6 | `kernel launch` | 在当前 CUDA stream 排队执行；通常异步返回。 | 见 §1.1 源码入口地图 |
| 7 | `event/synchronize` | 需要测量或跨 stream 依赖时建立完成/可见性边界。 | 见 §1.1 源码入口地图 |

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
Python AttentionImpl -> 选择算子路径 -> 参数/metadata准备 -> Triton或C++ binding -> CUDA kernel launch -> HBM/L2/SM计算 -> 输出Tensor
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子主流程图](assets/11-02-main-flow.svg)

### 4.1 从模型层到 kernel 的调用链
典型逻辑链为 Model forward → Attention layer → Backend/Impl → Python/Triton/C++ operator wrapper → kernel launch → GPU 执行。并非每条路径都经过自定义 C++ extension：有的 backend 使用 Triton，有的调用外部库，有的调用编译扩展。必须从具体 impl 的 forward 分支追踪到真实算子。

### 4.2 Attention 的计算目标
对每个 query head，计算 `softmax(QK^T / sqrt(d) + mask) V`。朴素实现需要物化大规模 score matrix；FlashAttention 类算法通过 tiling 和 online softmax 分块累积 max/sum/output，避免把完整中间矩阵写回 HBM。

### 4.3 Prefill 与 Decode 的硬件行为
Prefill 同时处理大量 query token，矩阵乘法规模较大，通常更容易利用 Tensor Core/计算吞吐；Decode 每步 query token 很少，却需要读取较长历史 KV，常受 memory bandwidth、cache locality 和 launch latency 影响。优化方向不同，不能用单一 FLOPs 指标评价。

### 4.4 Paged KV 的地址计算
kernel 根据 block_table 找到逻辑 token 所在的物理 block，再结合 block 内 offset、head、token stride 和 KV layout 计算实际地址。slot mapping 用于写入本轮新 K/V；历史读取通过 block table/sequence metadata 完成。block table 错误会导致跨请求 KV 污染，slot mapping 错误会导致写入覆盖或读到未初始化数据。

### 4.5 访存与 occupancy
HBM 是主要容量层，L2 可缓存重复访问，shared memory/registers 用于 tile 内复用和累积。寄存器使用过多会降低 active warps/CTA 数；shared memory 占用过大也会限制 occupancy。增加 warp 数或 tile size 并不总是更快，必须结合寄存器、共享内存、访存合并和实际 profiler 结果。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | Python AttentionImpl | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | 选择算子路径 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | 参数/metadata准备 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | Triton或C++ binding | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | CUDA kernel launch | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | HBM/L2/SM计算 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | 输出Tensor | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子协作闭环](assets/11-03-collaboration.svg)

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

本篇重点对象：`Q/K/V；HBM；L2；shared memory；registers；CTA；warp；thread；grid；block_table；slot_mapping；CUDA stream；Tensor strides`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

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

1. [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)
2. [vllm/attention/ops/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/attention/ops/)
3. [csrc/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/)
4. [vllm/_custom_ops.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py)
5. [vllm/utils/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/utils/)

### 10.2 本地检索命令

```bash
rg -n "forward|Triton\ kernel\ wrapper|ops\ /\ custom\ op\ wrapper|C\+\+\ binding\ entry|CUDA\ kernel\ global\ function" vllm/
rg -n "class .*|def .*" vllm/v1/attention/backends/ vllm/attention/ops/ csrc/ vllm/_custom_ops.py vllm/utils/
```

### 10.3 建议验证场景

无 GPU 时先追踪 wrapper/签名/launch config；有 GPU 时用 profiler 观察 kernel、memory throughput、occupancy、register spill、launch gap 和 stream overlap。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

从 Python backend dispatch 追踪到 Triton/CUDA/C++ custom op，再解释 GPU 线程层次、访存和 attention 数学优化。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `AttentionImpl.forward()` | 根据 metadata/KV layout 选择实际 attention 实现路径。 | 见 §1.1 源码入口地图 |
| Triton kernel wrapper（具体符号随 backend 实现变化） | 准备 grid、block/warp、dtype、stride 和 stream 等 launch 参数。 | [vllm/attention/ops/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/attention/ops/) |
| torch.ops / custom-op wrapper（具体注册符号随算子变化） | 将 Python API 绑定到编译扩展或注册算子。 | [csrc/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/) |
| C++ binding entry（具体函数由所选算子决定） | 校验参数、解析 Tensor/Scalar 并转调 CUDA 实现。 | [vllm/_custom_ops.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py) |
| CUDA kernel global function（具体 kernel 由 backend/算子决定） | 执行 CTA/warp/thread 级计算与 global/shared/register 数据搬运。 | [vllm/utils/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/utils/) |
| `kernel launch` | 在当前 CUDA stream 排队执行；通常异步返回。 | 见 §1.1 源码入口地图 |
| `event/synchronize` | 需要测量或跨 stream 依赖时建立完成/可见性边界。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/11-01-architecture.svg`：架构边界与状态归属。
- `assets/11-02-main-flow.svg`：主流程阶段图。
- `assets/11-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 11｜CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Attention Backend：** [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)  
> **Attention Ops：** [`vllm/v1/attention/ops/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/ops)  
> **FlashAttention Wrapper：** [`vllm/vllm_flash_attn/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/vllm_flash_attn)  
> **C++ / CUDA 源码：** [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc)

本篇从第 10 篇 Attention Backend 继续向下，解释 AttentionImpl 如何调用 Triton、CUDA C++ 或外部 Attention 库，GPU kernel 又如何利用 thread block、warp、register、shared memory 和 HBM 完成计算。

这篇不仅是 vLLM 源码阅读文档，也是一份面向系统工程师的 CUDA kernel 阅读路线。重点不是要求你马上写出高性能 Attention kernel，而是建立读懂 kernel 代码和性能瓶颈的能力。

---

## 1. 从 AttentionImpl 到 GPU Kernel 的软件栈


典型调用链：

```text
Model forward
   │
   ▼
Attention Layer
   │
   ▼
Attention Backend / AttentionImpl
   │
   ├─ 准备 Q/K/V / KV cache / metadata
   ├─ 选择 prefill / decode 路径
   └─ 调用 wrapper / custom op
           │
           ▼
      CUDA / Triton / External Library
           │
           ▼
       GPU Kernel
           │
           ▼
     SM / Tensor Core / HBM
```

### 1.1 Python 层不等于慢路径

Python 主要负责：

- 调用组织；
- 参数检查；
- 选择实现；
- Tensor / metadata 准备；
- 调用 custom op 或外部库。

真正的大规模并行计算在 GPU kernel 中完成。不要仅凭代码中出现 Python 就认定性能热点在 Python。

### 1.2 C++ Extension 的作用

C++ / CUDA extension 可以提供：

- Python 到 C++ 的绑定；
- custom operator 注册；
- Tensor shape / dtype / device 检查；
- CUDA kernel launch；
- 与 PyTorch dispatcher 的集成；
- 与外部库的桥接。

C++ wrapper 负责把上层 Tensor 参数转换为底层 kernel 所需的参数和 launch 配置。

---

## 2. CUDA 执行模型：Thread、Warp、Block、Grid

CUDA kernel 的基本层次：

| 概念 | 含义 |
|---|---|
| Thread | 执行最小粒度的线程 |
| Warp | 一组硬件协作执行的线程，NVIDIA CUDA 通常为 32 threads |
| Thread Block / CTA | 一组线程共享部分资源，可进行 block 内同步 |
| Grid | 一次 kernel launch 的所有 CTA |
| SM | Streaming Multiprocessor，调度并执行多个 warp / CTA |
| Register | 每个线程的高速寄存器资源 |
| Shared Memory | 同一 CTA 内线程共享的片上存储 |
| Global Memory / HBM | GPU 设备显存 |

### 2.1 为什么要分层？

GPU 需要同时运行大量线程，以隐藏内存访问和指令延迟。一个 CTA 执行时，如果部分 warp 等待数据，SM 可以切换执行其他 ready warp。

因此 kernel 性能不仅由计算量决定，还与：

- CTA 数量；
- 每个 CTA 的线程数；
- register 使用量；
- shared memory 使用量；
- memory coalescing；
- warp divergence；
- occupancy；

密切相关。

### 2.2 Thread Block 与 CTA

在 CUDA 源码中常见：

```cpp
dim3 grid(...);
dim3 block(...);
kernel<<<grid, block, shared_mem_bytes, stream>>>(...);
```

含义：

- `grid`：启动多少个 CTA；
- `block`：每个 CTA 包含多少线程；
- `shared_mem_bytes`：每个 CTA 的动态 shared memory；
- `stream`：在哪个 CUDA stream 中提交 kernel。

### 2.3 vLLM 阅读时的重点

阅读一个 kernel launch 时，至少要问：

1. grid 维度映射到 batch、head、sequence 还是 tile？
2. block 维度映射到哪些 token / head / feature？
3. 每个 CTA 处理多少 query / KV 数据？
4. 一个 warp 内线程如何分工？
5. 需要多少 shared memory 和 registers？
6. 访问 KV cache 是否连续、是否 coalesced？

---

## 3. Attention 数学：Kernel 优化的对象

标准 Attention：

\[
Q\in\mathbb{R}^{N_q\times d},\quad
K\in\mathbb{R}^{N_k\times d},\quad
V\in\mathbb{R}^{N_k\times d_v}
\]

\[
S=\frac{QK^\top}{\sqrt d}+M
\]

\[
P=\operatorname{softmax}(S)
\]

\[
O=PV
\]

其中：

- Q：Query；
- K：Key；
- V：Value；
- M：causal / padding / sliding window 等 mask；
- O：Attention output。

### 3.1 为什么朴素 Attention 不够高效？

若直接构造完整 score matrix：

\[
S\in\mathbb{R}^{N_q\times N_k}
\]

长序列会产生巨大的中间矩阵。读写它需要大量 HBM 带宽和显存容量。

FlashAttention 的核心思路是分块计算，避免将完整 score matrix 写回 HBM。

---

## 4. FlashAttention：Tiling 与 Online Softmax


### 4.1 Tiling

把 Q、K、V 切分为 tile：

- 一个 CTA 负责一块 query rows；
- 循环加载多个 K/V tiles；
- 每次只计算当前 tile 的 score；
- 更新 softmax 统计量；
- 最后输出归一化结果。

### 4.2 Online Softmax

对于当前处理的 score tile，维护：

- running maximum \(m\)；
- running denominator \(l\)；
- running weighted output accumulator \(o\)。

每读入新的 K/V tile，就更新这三个统计量，而不需要保存完整 score matrix。

合并两个分块统计量的基本形式：

\[
m'=\max(m,m_b)
\]

\[
l'=e^{m-m'}l+e^{m_b-m'}l_b
\]

\[
o'=e^{m-m'}o+e^{m_b-m'}o_b
\]

最终：

\[
O=\frac{o'}{l'}
\]

这里的公式是理解 online softmax 的数学骨架；具体 kernel 会根据数据类型、tile、warp 分工和数值稳定性进行实现优化。

### 4.3 FlashAttention 的性能收益从哪里来？

- 避免完整 N×N score matrix 的 HBM 写回；
- 利用 shared memory / registers 复用 tile；
- 减少中间 Tensor；
- 将矩阵乘与 softmax 组织成高效的分块流水线；
- 改善长序列 attention 的内存访问行为。

---

## 5. Prefill Kernel 与 Decode Kernel 的差异

### 5.1 Prefill

Prefill 有多个 query tokens，计算通常更接近大规模矩阵乘和 tiled attention。

主要关注：

- query / KV tile 大小；
- Tensor Core 利用率；
- causal mask；
- 长序列分块；
- batch 变长输入；
- attention metadata 构建。

### 5.2 Decode

Decode 通常每个请求每轮只有一个或少量 query token，但需要读取很长的历史 KV。

此时可能更受：

- HBM / L2 带宽；
- KV block gather；
- batch size；
- GQA / MQA 复用；
- split-KV；
- kernel launch latency；

影响。

因此 Prefill 和 Decode 即使属于同一个 Attention Backend，也可能采用不同 kernel / launch strategy。

---

## 6. Paged KV 在 Kernel 中如何访问

Attention kernel 不应该假设某个请求的 KV 在一段连续物理内存中。

它会根据：

- `block_table`；
- `seq_lens`；
- `query_start_loc`；
- 当前 token 的 slot mapping；

确定每个请求的历史 KV blocks 和本轮新 K/V 写入位置。

### 6.1 读取历史 KV

对于请求 r 的第 j 个逻辑 block：

```text
physical_block = block_table[r][j]
```

kernel 根据 physical block ID 计算 K/V cache 地址，再读取相应 token 范围。

### 6.2 写入当前 K/V

当前 token 位置对应的 slot mapping 决定 K/V 应写入哪个物理 slot。

### 6.3 GQA / MQA

当 Query heads 数大于 KV heads 数时，多个 Query heads 可以共享一组 K/V heads。

这能减少 KV cache 容量和部分内存带宽需求，但 kernel 需要正确映射 Q head 到 KV head。

---

## 7. Memory Hierarchy：HBM、L2、Shared Memory、Registers

| 存储层 | 典型用途 | 性能关注点 |
|---|---|---|
| Registers | 线程私有临时变量、累加器 | register pressure / spill |
| Shared Memory | CTA 内 tile 复用、协作加载 | bank conflict / 容量 / 同步 |
| L1 / Texture | 部分数据缓存 | cache hit / access pattern |
| L2 | 多 CTA / 多 SM 间共享缓存 | reuse / cache locality |
| HBM | 权重、KV cache、输入输出 Tensor | 带宽 / coalescing |

### 7.1 为什么 Decode 常常是 Memory Bound？

Decode query 很短，但要读取历史 KV。每个新 token 都要访问长上下文中的 K/V 数据。

随着上下文长度增加，KV 读取量增长，kernel 可能受 HBM 带宽约束，而不是受矩阵乘 FLOPs 约束。

### 7.2 Register Pressure

每个线程使用过多 registers，可能减少一个 SM 同时驻留的 warp / CTA 数量，甚至导致 register spill 到 local memory。

### 7.3 Shared Memory

Shared memory 用于 CTA 内 tile 复用和数据交换。分块算法能减少 HBM 访问，但 shared memory 使用过多也会降低 occupancy。

---

## 8. Occupancy 与 Latency Hiding

Occupancy 通常描述一个 SM 上同时驻留的 warp 数相对于硬件上限的比例。

它受到：

- 每 CTA threads；
- 每线程 registers；
- 每 CTA shared memory；
- SM 资源上限；

共同影响。

高 occupancy 不一定意味着最高性能。一个 kernel 即使 occupancy 较低，也可能因为 Tensor Core 利用率高、数据复用充分而表现很好。

真正目标是：

- 有足够 ready warps 隐藏延迟；
- 不因寄存器或 shared memory 过度占用资源；
- 保持高效 memory access；
- 尽量减少同步与分支开销。

---

## 9. CUDA C++ 与 Triton：两种实现路径

### 9.1 CUDA C++

优点：

- 控制粒度细；
- 可以精确管理线程布局和 shared memory；
- 易于使用 CUDA intrinsic / Tensor Core；
- 适合高度优化的固定算子。

代价：

- 模板和编译复杂度高；
- 需要处理硬件架构差异；
- 调试与性能调优成本高。

### 9.2 Triton

Triton 通过更高层的 tile / program abstraction 编写 GPU kernel。

常见抽象：

- `program_id`；
- `tl.arange`；
- `tl.load` / `tl.store`；
- block pointer；
- `num_warps`；
- `num_stages`。

Triton 会把 tile program 编译为 GPU 指令，但仍需要理解数据布局、内存访问和并行分工。

### 9.3 外部库

vLLM 还会调用 FlashAttention / FlashInfer 等外部库或项目内封装。不能认为所有 Attention 计算都在 vLLM 自己的 `csrc` 目录中实现。

阅读时要追踪 wrapper 最终调用的是：

- vLLM 自有 CUDA kernel；
- vLLM Triton kernel；
- vLLM FlashAttention fork / wrapper；
- FlashInfer；
- 其他 backend 专属算子。

---

## 10. C++ Extension 与 Custom Operator

典型 Python 调用可能经过：

```text
Python AttentionImpl
    │
    ▼
torch.ops / custom op
    │
    ▼
C++ binding
    │
    ▼
CUDA kernel launch
```

C++ wrapper 通常处理：

- Tensor 参数；
- shape / stride；
- dtype / device；
- optional 参数；
- stream；
- launch grid / block；
- error checking。

kernel 本身负责设备并行计算。

### 10.1 为什么需要 Custom Op？

PyTorch custom op 可以把自定义 C++ / CUDA 算子注册到 dispatcher，使 Python / Torch compile 路径能够识别和调用它。

### 10.2 CUDA Stream

Kernel launch 通常提交到当前或指定 CUDA stream。Stream 决定设备操作的顺序关系；多个 stream 可以并行，但跨 stream 依赖需要 event 或其他同步机制。

不要把 Python Future 与 CUDA stream 混为一谈：Future 表达主机侧结果可用性，stream 表达设备命令的执行顺序。

---

## 11. Kernel 性能：Roofline 思路


优化前先判断瓶颈类型：

### 11.1 Compute Bound

如果计算量相对内存访问量很高，性能更可能受算力限制。优化方向包括：

- Tensor Core；
- 更合适的 tile；
- 更高的指令吞吐；
- 减少不必要算术；
- 提高数据复用。

### 11.2 Memory Bound

如果主要时间花在读写 HBM，优化方向包括：

- 合并访存；
- 减少重复读取；
- KV cache dtype / layout；
- tile reuse；
- cache locality；
- 减少中间 Tensor。

### 11.3 Latency / Occupancy Bound

如果工作量太小或并行度不足，优化方向可能是：

- 增加并行 CTA；
- 减少 kernel launch；
- 融合 kernel；
- 改善 occupancy；
- 使用 CUDA Graph；
- 调整 batch / split strategy。

### 11.4 Prefill 与 Decode 的性能模型不同

Prefill 更可能在大 query / 大矩阵计算上受算力影响；Decode 更容易受到 KV 读取带宽和小 batch launch latency 影响。实际瓶颈需要 profiler 验证。

---

## 12. 如何阅读 vLLM Kernel 源码

建议按如下路径：

1. 从 `AttentionImpl.forward()` 开始，记录调用的 wrapper / op。
2. 找到 Python wrapper 最终调用的函数。
3. 如果是 custom op，找到注册与 C++ binding。
4. 如果调用外部库，追踪外部库接口和实际 kernel 类型。
5. 找到 CUDA / Triton kernel 的 launch 位置。
6. 读 kernel 的 grid / block / tile mapping。
7. 分析 Q/K/V / KV cache 的 memory layout。
8. 观察 shared memory / registers / warp-level primitives。
9. 用 profiler 判断瓶颈，而不是只凭源码推测。

### 12.1 建议的固定分支目录入口

| 目录 / 文件 | 关注内容 |
|---|---|
| [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends) | Backend Impl 与 kernel 调用 |
| [`vllm/v1/attention/ops/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/ops) | Attention 相关辅助算子 |
| [`vllm/vllm_flash_attn/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/vllm_flash_attn) | FlashAttention wrapper / fork |
| [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) | C++ / CUDA extension |
| [`vllm/triton_utils/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/triton_utils) | Triton 支撑代码（若该路径在当前分支存在） |
| [`vllm/model_executor/layers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers) | Attention / Linear / MoE 等模型算子调用 |

> 不同算子可能位于不同目录；目录链接用于从固定分支进入源码树，不意味着所有 backend 都有对应自有 CUDA kernel。

### 12.2 关键入口索引

| 入口 | 阅读目的 | 源码 |
|---|---|---|
| `AttentionImpl.forward` | 从 backend 进入实际 attention 计算 | 见 §1.1 源码入口地图 |
| `flash_attn_varlen_func` | FlashAttention variable-length wrapper | 见 §1.1 源码入口地图 |
| `reshape_and_cache_flash` | K/V cache 写入路径（若 backend 选用） | 见 §1.1 源码入口地图 |
| `torch.ops` custom op | Python 到 C++ / CUDA 的调用桥梁 | [csrc](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) |
| CUDA kernel launch | grid / block / stream | [csrc](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) |
| Triton kernel | tile / program / warp / memory layout | [attention/ops](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/ops) |

> 行号策略：本篇侧重 kernel 阅读方法和目录级调用链。本轮没有对固定分支的每一个 C++ / CUDA kernel 文件逐个打开核对，因此不虚构具体 kernel 行号或函数名；后续若选定某一个 backend（例如 FlashAttention 或 Triton decode）再单独做逐函数追踪。

---

## 13. 在没有独立 GPU 的环境下如何学习

你目前的本地学习环境没有独立 GPU，因此可以分层学习，不需要一开始就跑 CUDA kernel。

### 13.1 第一阶段：读懂源码

- 先读 Attention 数学；
- 再读 AttentionImpl；
- 追踪 Python wrapper；
- 阅读 C++ binding；
- 看 CUDA / Triton kernel 的线程布局；
- 用图解释 Q/K/V、KV block 和 tile 的映射。

### 13.2 第二阶段：CPU / 小规模验证

可以用 PyTorch CPU 实现一个朴素 Attention 作为数学基线：

- 对比 full attention 与 causal mask；
- 验证 online softmax 的数值结果；
- 验证 block table 映射；
- 比较不同 tile 方案的理论访存量。

这不能代替 GPU 性能测试，但足以帮助理解算法正确性和数据结构。

### 13.3 第三阶段：使用远程 GPU 或 CI

当需要验证真实 kernel 性能时，再使用远程 GPU / 云 GPU / CI 环境：

- 跑单元测试；
- 跑 microbenchmark；
- 使用 Nsight Systems / Nsight Compute；
- 对比不同 kernel；
- 观察 HBM bandwidth、SM utilization、occupancy、warp stalls。

### 13.4 对 Linux 内核工程师的学习重点

你已有 C/C++、内存管理、并发和设备 I/O 背景。学习 CUDA 时建议重点补齐：

- SIMT 执行模型；
- warp / CTA；
- memory hierarchy；
- shared memory；
- Tensor Core；
- CUDA stream / event；
- occupancy；
- kernel launch；
- profiling。

---

## 14. 本篇总结

从 vLLM Attention 到 GPU kernel 的主链：

```text
GPUModelRunner
      │
      ▼
Attention Layer
      │
      ▼
AttentionBackend / AttentionImpl
      │
      ▼
Metadata + KV Cache + Q/K/V
      │
      ▼
Python Wrapper / Custom Op / External Library
      │
      ▼
C++ / CUDA / Triton
      │
      ▼
GPU Kernel
      │
      ├─ thread / warp / CTA
      ├─ registers / shared memory
      ├─ L2 / HBM
      └─ Tensor Core / vector instructions
      │
      ▼
Attention Output
```

本篇最重要的结论：

1. Backend / Impl 组织执行语义；Kernel 才是真正并行计算的位置。
2. FlashAttention 通过 tiling 和 online softmax 避免显式构造完整 score matrix。
3. Prefill 更偏向大规模 query 计算；Decode 更容易受到 KV 带宽和小 batch 延迟影响。
4. Paged KV 访问依赖 block table 与 slot mapping。
5. 性能优化先判断 compute / memory / latency 瓶颈，再选择 tile、warp、cache 或 launch 优化方向。
6. 没有独立 GPU 也可以先完成算法、数据结构和 kernel 源码阅读；真实性能测量留给远程 GPU。

**下一篇：12｜Distributed：TP / PP / DP、Collective Communication 与跨节点执行。**


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

# 11｜CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Attention Backend：** [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends)  
> **Attention Ops：** [`vllm/v1/attention/ops/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/ops)  
> **FlashAttention Wrapper：** [`vllm/vllm_flash_attn/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/vllm_flash_attn)  
> **C++ / CUDA 源码：** [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc)

本篇从第 10 篇 Attention Backend 继续向下，解释 AttentionImpl 如何调用 Triton、CUDA C++ 或外部 Attention 库，GPU kernel 又如何利用 thread block、warp、register、shared memory 和 HBM 完成计算。

这篇不仅是 vLLM 源码阅读文档，也是一份面向系统工程师的 CUDA kernel 阅读路线。重点不是要求你马上写出高性能 Attention kernel，而是建立读懂 kernel 代码和性能瓶颈的能力。

---

## 1. 从 AttentionImpl 到 GPU Kernel 的软件栈

![Attention Kernel 软件栈](assets/attention-kernel-stack.svg)

典型调用链：

```text
Model forward
   │
   ▼
Attention Layer
   │
   ▼
Attention Backend / AttentionImpl
   │
   ├─ 准备 Q/K/V / KV cache / metadata
   ├─ 选择 prefill / decode 路径
   └─ 调用 wrapper / custom op
           │
           ▼
      CUDA / Triton / External Library
           │
           ▼
       GPU Kernel
           │
           ▼
     SM / Tensor Core / HBM
```

### 1.1 Python 层不等于慢路径

Python 主要负责：

- 调用组织；
- 参数检查；
- 选择实现；
- Tensor / metadata 准备；
- 调用 custom op 或外部库。

真正的大规模并行计算在 GPU kernel 中完成。不要仅凭代码中出现 Python 就认定性能热点在 Python。

### 1.2 C++ Extension 的作用

C++ / CUDA extension 可以提供：

- Python 到 C++ 的绑定；
- custom operator 注册；
- Tensor shape / dtype / device 检查；
- CUDA kernel launch；
- 与 PyTorch dispatcher 的集成；
- 与外部库的桥接。

C++ wrapper 负责把上层 Tensor 参数转换为底层 kernel 所需的参数和 launch 配置。

---

## 2. CUDA 执行模型：Thread、Warp、Block、Grid

CUDA kernel 的基本层次：

| 概念 | 含义 |
|---|---|
| Thread | 执行最小粒度的线程 |
| Warp | 一组硬件协作执行的线程，NVIDIA CUDA 通常为 32 threads |
| Thread Block / CTA | 一组线程共享部分资源，可进行 block 内同步 |
| Grid | 一次 kernel launch 的所有 CTA |
| SM | Streaming Multiprocessor，调度并执行多个 warp / CTA |
| Register | 每个线程的高速寄存器资源 |
| Shared Memory | 同一 CTA 内线程共享的片上存储 |
| Global Memory / HBM | GPU 设备显存 |

### 2.1 为什么要分层？

GPU 需要同时运行大量线程，以隐藏内存访问和指令延迟。一个 CTA 执行时，如果部分 warp 等待数据，SM 可以切换执行其他 ready warp。

因此 kernel 性能不仅由计算量决定，还与：

- CTA 数量；
- 每个 CTA 的线程数；
- register 使用量；
- shared memory 使用量；
- memory coalescing；
- warp divergence；
- occupancy；

密切相关。

### 2.2 Thread Block 与 CTA

在 CUDA 源码中常见：

```cpp
dim3 grid(...);
dim3 block(...);
kernel<<<grid, block, shared_mem_bytes, stream>>>(...);
```

含义：

- `grid`：启动多少个 CTA；
- `block`：每个 CTA 包含多少线程；
- `shared_mem_bytes`：每个 CTA 的动态 shared memory；
- `stream`：在哪个 CUDA stream 中提交 kernel。

### 2.3 vLLM 阅读时的重点

阅读一个 kernel launch 时，至少要问：

1. grid 维度映射到 batch、head、sequence 还是 tile？
2. block 维度映射到哪些 token / head / feature？
3. 每个 CTA 处理多少 query / KV 数据？
4. 一个 warp 内线程如何分工？
5. 需要多少 shared memory 和 registers？
6. 访问 KV cache 是否连续、是否 coalesced？

---

## 3. Attention 数学：Kernel 优化的对象

标准 Attention：

\[
Q\in\mathbb{R}^{N_q\times d},\quad
K\in\mathbb{R}^{N_k\times d},\quad
V\in\mathbb{R}^{N_k\times d_v}
\]

\[
S=\frac{QK^\top}{\sqrt d}+M
\]

\[
P=\operatorname{softmax}(S)
\]

\[
O=PV
\]

其中：

- Q：Query；
- K：Key；
- V：Value；
- M：causal / padding / sliding window 等 mask；
- O：Attention output。

### 3.1 为什么朴素 Attention 不够高效？

若直接构造完整 score matrix：

\[
S\in\mathbb{R}^{N_q\times N_k}
\]

长序列会产生巨大的中间矩阵。读写它需要大量 HBM 带宽和显存容量。

FlashAttention 的核心思路是分块计算，避免将完整 score matrix 写回 HBM。

---

## 4. FlashAttention：Tiling 与 Online Softmax

![FlashAttention Online Softmax](assets/flashattention-online-softmax.svg)

### 4.1 Tiling

把 Q、K、V 切分为 tile：

- 一个 CTA 负责一块 query rows；
- 循环加载多个 K/V tiles；
- 每次只计算当前 tile 的 score；
- 更新 softmax 统计量；
- 最后输出归一化结果。

### 4.2 Online Softmax

对于当前处理的 score tile，维护：

- running maximum \(m\)；
- running denominator \(l\)；
- running weighted output accumulator \(o\)。

每读入新的 K/V tile，就更新这三个统计量，而不需要保存完整 score matrix。

合并两个分块统计量的基本形式：

\[
m'=\max(m,m_b)
\]

\[
l'=e^{m-m'}l+e^{m_b-m'}l_b
\]

\[
o'=e^{m-m'}o+e^{m_b-m'}o_b
\]

最终：

\[
O=\frac{o'}{l'}
\]

这里的公式是理解 online softmax 的数学骨架；具体 kernel 会根据数据类型、tile、warp 分工和数值稳定性进行实现优化。

### 4.3 FlashAttention 的性能收益从哪里来？

- 避免完整 N×N score matrix 的 HBM 写回；
- 利用 shared memory / registers 复用 tile；
- 减少中间 Tensor；
- 将矩阵乘与 softmax 组织成高效的分块流水线；
- 改善长序列 attention 的内存访问行为。

---

## 5. Prefill Kernel 与 Decode Kernel 的差异

### 5.1 Prefill

Prefill 有多个 query tokens，计算通常更接近大规模矩阵乘和 tiled attention。

主要关注：

- query / KV tile 大小；
- Tensor Core 利用率；
- causal mask；
- 长序列分块；
- batch 变长输入；
- attention metadata 构建。

### 5.2 Decode

Decode 通常每个请求每轮只有一个或少量 query token，但需要读取很长的历史 KV。

此时可能更受：

- HBM / L2 带宽；
- KV block gather；
- batch size；
- GQA / MQA 复用；
- split-KV；
- kernel launch latency；

影响。

因此 Prefill 和 Decode 即使属于同一个 Attention Backend，也可能采用不同 kernel / launch strategy。

---

## 6. Paged KV 在 Kernel 中如何访问

Attention kernel 不应该假设某个请求的 KV 在一段连续物理内存中。

它会根据：

- `block_table`；
- `seq_lens`；
- `query_start_loc`；
- 当前 token 的 slot mapping；

确定每个请求的历史 KV blocks 和本轮新 K/V 写入位置。

### 6.1 读取历史 KV

对于请求 r 的第 j 个逻辑 block：

```text
physical_block = block_table[r][j]
```

kernel 根据 physical block ID 计算 K/V cache 地址，再读取相应 token 范围。

### 6.2 写入当前 K/V

当前 token 位置对应的 slot mapping 决定 K/V 应写入哪个物理 slot。

### 6.3 GQA / MQA

当 Query heads 数大于 KV heads 数时，多个 Query heads 可以共享一组 K/V heads。

这能减少 KV cache 容量和部分内存带宽需求，但 kernel 需要正确映射 Q head 到 KV head。

---

## 7. Memory Hierarchy：HBM、L2、Shared Memory、Registers

| 存储层 | 典型用途 | 性能关注点 |
|---|---|---|
| Registers | 线程私有临时变量、累加器 | register pressure / spill |
| Shared Memory | CTA 内 tile 复用、协作加载 | bank conflict / 容量 / 同步 |
| L1 / Texture | 部分数据缓存 | cache hit / access pattern |
| L2 | 多 CTA / 多 SM 间共享缓存 | reuse / cache locality |
| HBM | 权重、KV cache、输入输出 Tensor | 带宽 / coalescing |

### 7.1 为什么 Decode 常常是 Memory Bound？

Decode query 很短，但要读取历史 KV。每个新 token 都要访问长上下文中的 K/V 数据。

随着上下文长度增加，KV 读取量增长，kernel 可能受 HBM 带宽约束，而不是受矩阵乘 FLOPs 约束。

### 7.2 Register Pressure

每个线程使用过多 registers，可能减少一个 SM 同时驻留的 warp / CTA 数量，甚至导致 register spill 到 local memory。

### 7.3 Shared Memory

Shared memory 用于 CTA 内 tile 复用和数据交换。分块算法能减少 HBM 访问，但 shared memory 使用过多也会降低 occupancy。

---

## 8. Occupancy 与 Latency Hiding

Occupancy 通常描述一个 SM 上同时驻留的 warp 数相对于硬件上限的比例。

它受到：

- 每 CTA threads；
- 每线程 registers；
- 每 CTA shared memory；
- SM 资源上限；

共同影响。

高 occupancy 不一定意味着最高性能。一个 kernel 即使 occupancy 较低，也可能因为 Tensor Core 利用率高、数据复用充分而表现很好。

真正目标是：

- 有足够 ready warps 隐藏延迟；
- 不因寄存器或 shared memory 过度占用资源；
- 保持高效 memory access；
- 尽量减少同步与分支开销。

---

## 9. CUDA C++ 与 Triton：两种实现路径

### 9.1 CUDA C++

优点：

- 控制粒度细；
- 可以精确管理线程布局和 shared memory；
- 易于使用 CUDA intrinsic / Tensor Core；
- 适合高度优化的固定算子。

代价：

- 模板和编译复杂度高；
- 需要处理硬件架构差异；
- 调试与性能调优成本高。

### 9.2 Triton

Triton 通过更高层的 tile / program abstraction 编写 GPU kernel。

常见抽象：

- `program_id`；
- `tl.arange`；
- `tl.load` / `tl.store`；
- block pointer；
- `num_warps`；
- `num_stages`。

Triton 会把 tile program 编译为 GPU 指令，但仍需要理解数据布局、内存访问和并行分工。

### 9.3 外部库

vLLM 还会调用 FlashAttention / FlashInfer 等外部库或项目内封装。不能认为所有 Attention 计算都在 vLLM 自己的 `csrc` 目录中实现。

阅读时要追踪 wrapper 最终调用的是：

- vLLM 自有 CUDA kernel；
- vLLM Triton kernel；
- vLLM FlashAttention fork / wrapper；
- FlashInfer；
- 其他 backend 专属算子。

---

## 10. C++ Extension 与 Custom Operator

典型 Python 调用可能经过：

```text
Python AttentionImpl
    │
    ▼
torch.ops / custom op
    │
    ▼
C++ binding
    │
    ▼
CUDA kernel launch
```

C++ wrapper 通常处理：

- Tensor 参数；
- shape / stride；
- dtype / device；
- optional 参数；
- stream；
- launch grid / block；
- error checking。

kernel 本身负责设备并行计算。

### 10.1 为什么需要 Custom Op？

PyTorch custom op 可以把自定义 C++ / CUDA 算子注册到 dispatcher，使 Python / Torch compile 路径能够识别和调用它。

### 10.2 CUDA Stream

Kernel launch 通常提交到当前或指定 CUDA stream。Stream 决定设备操作的顺序关系；多个 stream 可以并行，但跨 stream 依赖需要 event 或其他同步机制。

不要把 Python Future 与 CUDA stream 混为一谈：Future 表达主机侧结果可用性，stream 表达设备命令的执行顺序。

---

## 11. Kernel 性能：Roofline 思路

![Kernel 性能模型](assets/kernel-performance-roofline.svg)

优化前先判断瓶颈类型：

### 11.1 Compute Bound

如果计算量相对内存访问量很高，性能更可能受算力限制。优化方向包括：

- Tensor Core；
- 更合适的 tile；
- 更高的指令吞吐；
- 减少不必要算术；
- 提高数据复用。

### 11.2 Memory Bound

如果主要时间花在读写 HBM，优化方向包括：

- 合并访存；
- 减少重复读取；
- KV cache dtype / layout；
- tile reuse；
- cache locality；
- 减少中间 Tensor。

### 11.3 Latency / Occupancy Bound

如果工作量太小或并行度不足，优化方向可能是：

- 增加并行 CTA；
- 减少 kernel launch；
- 融合 kernel；
- 改善 occupancy；
- 使用 CUDA Graph；
- 调整 batch / split strategy。

### 11.4 Prefill 与 Decode 的性能模型不同

Prefill 更可能在大 query / 大矩阵计算上受算力影响；Decode 更容易受到 KV 读取带宽和小 batch launch latency 影响。实际瓶颈需要 profiler 验证。

---

## 12. 如何阅读 vLLM Kernel 源码

建议按如下路径：

1. 从 `AttentionImpl.forward()` 开始，记录调用的 wrapper / op。
2. 找到 Python wrapper 最终调用的函数。
3. 如果是 custom op，找到注册与 C++ binding。
4. 如果调用外部库，追踪外部库接口和实际 kernel 类型。
5. 找到 CUDA / Triton kernel 的 launch 位置。
6. 读 kernel 的 grid / block / tile mapping。
7. 分析 Q/K/V / KV cache 的 memory layout。
8. 观察 shared memory / registers / warp-level primitives。
9. 用 profiler 判断瓶颈，而不是只凭源码推测。

### 12.1 建议的固定分支目录入口

| 目录 / 文件 | 关注内容 |
|---|---|
| [`vllm/v1/attention/backends/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends) | Backend Impl 与 kernel 调用 |
| [`vllm/v1/attention/ops/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/ops) | Attention 相关辅助算子 |
| [`vllm/vllm_flash_attn/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/vllm_flash_attn) | FlashAttention wrapper / fork |
| [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) | C++ / CUDA extension |
| [`vllm/triton_utils/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/triton_utils) | Triton 支撑代码（若该路径在当前分支存在） |
| [`vllm/model_executor/layers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/layers) | Attention / Linear / MoE 等模型算子调用 |

> 不同算子可能位于不同目录；目录链接用于从固定分支进入源码树，不意味着所有 backend 都有对应自有 CUDA kernel。

### 12.2 关键入口索引

| 入口 | 阅读目的 | 源码 |
|---|---|---|
| `AttentionImpl.forward` | 从 backend 进入实际 attention 计算 | [attention/backends](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends) |
| `flash_attn_varlen_func` | FlashAttention variable-length wrapper | [vllm_flash_attn](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/vllm_flash_attn) |
| `reshape_and_cache_flash` | K/V cache 写入路径（若 backend 选用） | [attention/backends](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/backends) |
| `torch.ops` custom op | Python 到 C++ / CUDA 的调用桥梁 | [csrc](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) |
| CUDA kernel launch | grid / block / stream | [csrc](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) |
| Triton kernel | tile / program / warp / memory layout | [attention/ops](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/ops) |

> 行号策略：本篇侧重 kernel 阅读方法和目录级调用链。本轮没有对固定分支的每一个 C++ / CUDA kernel 文件逐个打开核对，因此不虚构具体 kernel 行号或函数名；后续若选定某一个 backend（例如 FlashAttention 或 Triton decode）再单独做逐函数追踪。

---

## 13. 在没有独立 GPU 的环境下如何学习

你目前的本地学习环境没有独立 GPU，因此可以分层学习，不需要一开始就跑 CUDA kernel。

### 13.1 第一阶段：读懂源码

- 先读 Attention 数学；
- 再读 AttentionImpl；
- 追踪 Python wrapper；
- 阅读 C++ binding；
- 看 CUDA / Triton kernel 的线程布局；
- 用图解释 Q/K/V、KV block 和 tile 的映射。

### 13.2 第二阶段：CPU / 小规模验证

可以用 PyTorch CPU 实现一个朴素 Attention 作为数学基线：

- 对比 full attention 与 causal mask；
- 验证 online softmax 的数值结果；
- 验证 block table 映射；
- 比较不同 tile 方案的理论访存量。

这不能代替 GPU 性能测试，但足以帮助理解算法正确性和数据结构。

### 13.3 第三阶段：使用远程 GPU 或 CI

当需要验证真实 kernel 性能时，再使用远程 GPU / 云 GPU / CI 环境：

- 跑单元测试；
- 跑 microbenchmark；
- 使用 Nsight Systems / Nsight Compute；
- 对比不同 kernel；
- 观察 HBM bandwidth、SM utilization、occupancy、warp stalls。

### 13.4 对 Linux 内核工程师的学习重点

你已有 C/C++、内存管理、并发和设备 I/O 背景。学习 CUDA 时建议重点补齐：

- SIMT 执行模型；
- warp / CTA；
- memory hierarchy；
- shared memory；
- Tensor Core；
- CUDA stream / event；
- occupancy；
- kernel launch；
- profiling。

---

## 14. 本篇总结

从 vLLM Attention 到 GPU kernel 的主链：

```text
GPUModelRunner
      │
      ▼
Attention Layer
      │
      ▼
AttentionBackend / AttentionImpl
      │
      ▼
Metadata + KV Cache + Q/K/V
      │
      ▼
Python Wrapper / Custom Op / External Library
      │
      ▼
C++ / CUDA / Triton
      │
      ▼
GPU Kernel
      │
      ├─ thread / warp / CTA
      ├─ registers / shared memory
      ├─ L2 / HBM
      └─ Tensor Core / vector instructions
      │
      ▼
Attention Output
```

本篇最重要的结论：

1. Backend / Impl 组织执行语义；Kernel 才是真正并行计算的位置。
2. FlashAttention 通过 tiling 和 online softmax 避免显式构造完整 score matrix。
3. Prefill 更偏向大规模 query 计算；Decode 更容易受到 KV 带宽和小 batch 延迟影响。
4. Paged KV 访问依赖 block table 与 slot mapping。
5. 性能优化先判断 compute / memory / latency 瓶颈，再选择 tile、warp、cache 或 launch 优化方向。
6. 没有独立 GPU 也可以先完成算法、数据结构和 kernel 源码阅读；真实性能测量留给远程 GPU。

**下一篇：12｜Distributed：TP / PP / DP、Collective Communication 与跨节点执行。**
