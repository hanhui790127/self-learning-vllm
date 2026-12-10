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
