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
