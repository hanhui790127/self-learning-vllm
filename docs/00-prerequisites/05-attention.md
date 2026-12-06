# 第 5 章：Attention 深入分析

> 本章目标：从理解 Transformer
> Attention，进一步走向理解推理引擎如何高效执行
> Attention。重点学习张量形状、计算复杂度、Prefill/Decode
> 差异、显存访问和 FlashAttention。

## 5.1 学习目标

完成本章后，你应能够：

1.  推导 Q、K、V 和 Attention Score 的 Shape。
2.  解释 Scaled Dot-Product Attention 的计算过程。
3.  估算 Attention 计算量和中间矩阵显存。
4.  说明 Prefill 与 Decode 的工作负载差异。
5.  解释 FlashAttention 的 Tiling 和 Online Softmax。
6.  理解 MHA、MQA、GQA 对 KV Cache 的影响。
7.  使用 PyTorch SDPA 接口完成实验。
8.  将 Linux 内核中的数据局部性、带宽和性能分析思维迁移到 GPU 优化。

------------------------------------------------------------------------

## 5.2 Attention 计算回顾

输入隐藏状态：

\[ X`\in`{=tex}`\mathbb{R}`{=tex}\^{B`\times `{=tex}S`\times `{=tex}D}
\]

其中 B 是 Batch Size，S 是序列长度，D 是 Hidden Size。经过线性投影得到：

\[ Q=XW_Q,`\quad `{=tex}K=XW_K,`\quad `{=tex}V=XW_V \]

设 Query Head 数为 (H_q)，KV Head 数为 (H\_{kv})，每个 Head 维度为
(d_h)。在 MHA 中：

\[ H_q=H\_{kv},`\quad `{=tex}D=H_qd_h \]

常见的 Head 布局可以表示为：

\[ Q:\[B,H_q,S,d_h\] \] \[ K,V:\[B,H\_{kv},S,d_h\] \]

不同框架可能使用 `[B,S,H,D]` 等布局。阅读源码时必须检查 Shape、Stride
和算子接口，不能只凭变量名判断。

单个 Head 的 Scaled Dot-Product Attention：

\[ A=`\frac{QK^T}{\sqrt{d_h}}`{=tex} \] \[
P=`\operatorname{Softmax}`{=tex}(A+M) \] \[ O=PV \]

其中 (M) 是可选 Mask。自回归模型使用 Causal Mask 屏蔽未来位置：

\[ M\_{ij}=
```{=tex}
\begin{cases}0,&j\le i\\-\infty,&j>i\end{cases}
```
\]

Softmax 后被屏蔽位置的概率为 0。

## 5.3 Attention 计算复杂度

对于单个 Head，QKᵀ 的矩阵形状为：

\[ \[S,d_h\]`\times[d_h,S]`{=tex}=\[S,S\] \]

按一次乘法和一次加法计作 2 FLOPs，计算量约为：

\[ 2S\^2d_h \]

PV 的计算量也约为 (2S\^2d_h)。所有 Head 合计，若
(D=Hd_h)，两次矩阵乘法总量约为：

\[ F\_{`\text{attention}`{=tex}}`\approx`{=tex}4S\^2D \]

这里忽略 Softmax、Mask、缩放和 Q/K/V 投影。因此标准全序列 Attention
的主要计算复杂度为：

\[ O(S\^2D) \]

序列长度从 4K 增长到 8K，主要矩阵乘法计算量约增长到 4 倍。

### 5.3.1 中间矩阵显存估算

传统实现可能显式产生 `[B,H,S,S]` 的 Score 或概率矩阵。若使用 FP16：

\[
M=B`\times `{=tex}H`\times `{=tex}S\^2`\times2`{=tex}`\text{ Bytes}`{=tex}
\]

例如 B=1、H=32、S=8192：

\[
1`\times32`{=tex}`\times8192`{=tex}\^2`\times2`{=tex}=4`\text{ GiB}`{=tex}
\]

这是单个完整矩阵的理论大小，不代表所有现代 Kernel
都会分配这样的显存。FlashAttention 的关键优化之一就是避免把完整的
(S`\times `{=tex}S) 矩阵物化到 HBM。

------------------------------------------------------------------------

## 5.4 Prefill 与 Decode

### Prefill

Prefill 一次处理 Prompt 中的多个 Token。Q/K/V 的序列维度通常为 S：

\[ Q,K,V:\[B,H,S,d_h\] \]

每个 Query 位置需要关注满足因果约束的历史位置。主要矩阵计算与 (S\^2)
相关。Prefill 通常具有较大的矩阵运算，较容易利用 GPU
并行计算能力，但长序列也会带来较高的计算和临时数据开销。

### Decode

Decode 每次通常为每个请求生成一个新 Token：

\[ Q:\[B,H,1,d_h\] \]

历史 KV Cache 的逻辑形状近似为：

\[ K,V:\[B,H,S\_{`\text{total}`{=tex}},d_h\] \]

单个 Query 与历史 Key 的计算形状为：

\[
\[1,d_h\]`\times[d_h,S_{\text{total}}]`{=tex}=\[1,S\_{`\text{total}`{=tex}}\]
\]

再与 V 相乘得到 `[1,d_h]`。单步 Attention
计算量随上下文长度近似线性增长：

\[ O(S\_{`\text{total}`{=tex}}d_h) \]

Decode 的 Query 很短，矩阵规模较小，读取历史 KV 的带宽、Kernel Launch
开销和 Batch 组织可能成为重要瓶颈。

  对比             Prefill                Decode
  ---------------- ---------------------- ----------------------------------
  Query Token 数   通常多个               每请求通常一个
  KV 来源          当前 Prompt            历史 KV Cache
  计算形态         较大的矩阵计算         小 Query 对长 KV
  典型关注点       计算吞吐、长序列处理   KV 读取带宽、批处理、Launch 开销
  KV Cache         生成并写入             读取历史并追加新 KV

这说明推理引擎不能只优化一个 Attention Kernel。Prefill 和 Decode
的负载不同，适合的 Kernel 与调度策略也可能不同。

------------------------------------------------------------------------

## 5.5 Attention 为什么受到显存访问影响

GPU 计算单元需要从存储层次获取数据。简化来看，GPU 存储层次包括：

1.  Register：线程使用的高速寄存器。
2.  Shared Memory：Thread Block 内协作使用的片上存储。
3.  L1/L2 Cache：缓存层次。
4.  HBM：GPU 高带宽显存。

传统 Attention 的一种直观执行流程：

1.  从 HBM 读取 Q、K。
2.  计算 QKᵀ。
3.  将 Score 写回 HBM。
4.  再读取 Score 执行 Softmax。
5.  将概率矩阵写回 HBM。
6.  再读取概率矩阵和 V，计算输出。

大型中间矩阵可能被多次读写。若计算单元等待数据搬运，峰值算力就无法充分发挥。

### 5.5.1 Arithmetic Intensity 与 Roofline

算术强度：

\[ AI=`\frac{\text{FLOPs}}{\text{Bytes transferred}}`{=tex} \]

Roofline 模型给出的性能上界可简化为：

\[
P`\le`{=tex}`\min`{=tex}(P\_{`\text{peak}`{=tex}},BW`\times `{=tex}AI)
\]

其中 (P\_{`\text{peak}`{=tex}}) 是峰值计算能力，BW
是内存带宽。算术强度较低时，Kernel 可能偏
Memory-bound；算术强度较高时，可能偏
Compute-bound。该模型用于判断优化方向，并非精确延迟预测器。

------------------------------------------------------------------------

## 5.6 FlashAttention 核心思想

FlashAttention 是 IO-aware 的精确 Attention
算法。它改变计算组织方式，减少 GPU HBM
与片上高速存储之间的数据传输，并不改变标准 Attention 的数学定义。

核心思路：

-   将 Q、K、V 划分为多个 Tile。
-   在片上存储中执行局部矩阵计算。
-   使用在线 Softmax 逐块维护归一化统计量。
-   不将完整的 (S`\times `{=tex}S) Score 矩阵写回 HBM。

### 5.6.1 Tiling 分块

``` text
Q: [Q block 0] [Q block 1] [Q block 2] ...
K: [K block 0] [K block 1] [K block 2] ...
V: [V block 0] [V block 1] [V block 2] ...

处理一个 Q block：
  依次加载 K/V block
  计算局部 QK^T
  更新 Softmax 统计量
  更新输出累积值
  不物化完整 Attention 矩阵
```

Tile 大小需要结合 Head Dimension、数据类型、寄存器、Shared Memory 和具体
GPU 架构选择。Tile 越大不一定越好，过大的块可能造成片上资源压力。

### 5.6.2 Online Softmax

普通 Softmax：

\[ p_i=`\frac{e^{x_i}}{\sum_j e^{x_j}}`{=tex} \]

为保证数值稳定，通常减去最大值 m：

\[
p_i=`\frac{e^{x_i-m}}{\sum_j e^{x_j-m}}`{=tex},`\quad `{=tex}m=`\max`{=tex}\_jx_j
\]

分块计算时，全局最大值和总和事先未知。Online Softmax 通过递推维护：

-   (m)：已处理 Score 的最大值。
-   (`\ell`{=tex})：以 m 为基准的指数和。
-   (a)：同一归一化尺度下的加权 Value 累积量。

新块 Score 为 (S_b)，Value 为 (V_b)：

\[ m_b=`\max`{=tex}\_j(S_b)\_j,`\quad `{=tex}m'=`\max`{=tex}(m,m_b) \]

\[ `\alpha`{=tex}=e^{m-m'},`\quad`{=tex}`\beta`{=tex}=e^{m_b-m'} \]

\[ `\ell`{=tex}'=`\alpha`{=tex}`\ell`{=tex}+`\beta`{=tex}`\sum`{=tex}\_j
e\^{(S_b)\_j-m_b} \]

\[ a'=`\alpha `{=tex}a+`\beta`{=tex}`\sum`{=tex}\_j e\^{(S_b)\_j-m_b}V_j
\]

全部数据块处理完后：

\[ O=`\frac{a}{\ell}`{=tex} \]

这里是简化的向量记法，实际 Kernel 还要处理矩阵块、行维度、Causal Mask
和硬件指令。核心在于：不必先把所有 Score
放进显存，也能逐块维护得到最终归一化结果，浮点舍入误差除外。

### 5.6.3 FlashAttention 省在哪里

它仍然需要
Q、K、V、输出和局部工作空间，并不是"不使用显存"。它避免显式物化完整
Attention 矩阵，从而减少大型中间数据的 HBM 读写。

还要区分：

-   FlashAttention：精确 Attention 的 IO 优化。
-   Sparse Attention：减少参与计算的注意力连接。
-   Linear Attention：改变计算形式或采用近似机制。
-   Quantized Attention：使用低精度表示降低存储或计算成本。

这些方法解决的问题不同。

------------------------------------------------------------------------

## 5.7 MHA、MQA、GQA 与 KV Cache

MHA 中：

\[ H_q=H\_{kv} \]

MQA 中：

\[ H\_{kv}=1 \]

GQA 中：

\[ 1\<H\_{kv}\<H_q \]

例如 Query Heads=32、KV Heads=8 时，平均每 4 个 Query Head 共享一组 KV
Head。减少 KV Head 数量可以降低 KV Cache 容量，也可能减少 Decode 时的 KV
读取量；实际性能收益还取决于 Kernel 是否有效复用 KV、Batch
组成和内存布局。

### 5.7.1 KV Cache 容量公式

忽略对齐、元数据和分页开销，单 Token 的 KV Cache 大小约为：

\[
M\_{`\text{token}`{=tex}}=2`\times `{=tex}L`\times `{=tex}H\_{kv}`\times `{=tex}d_h`\times `{=tex}B_e
\]

其中 2 表示 K 和 V，L 是层数，(B_e) 是每元素字节数。

例：L=32、KV Heads=8、Head Dimension=128、FP16：

\[
2`\times32`{=tex}`\times8`{=tex}`\times128`{=tex}`\times2`{=tex}=131072`\text{ Bytes}`{=tex}=128`\text{ KiB}`{=tex}
\]

上下文 8192 Token 时：

\[ 128`\text{ KiB}`{=tex}`\times8192`{=tex}=1`\text{ GiB}`{=tex} \]

这是单请求理论数据量，不含 Block
分配粒度、元数据、碎片和共享前缀等因素。KV Heads 从 8 降到 4，理论 KV
容量减半。

------------------------------------------------------------------------

## 5.8 Kernel Launch 与算子融合

例如：

``` python
scores = q @ k.transpose(-2, -1)
scores = scores / math.sqrt(head_dim)
probs = torch.softmax(scores, dim=-1)
output = probs @ v
```

高层代码中的多个操作可能对应多个 GPU Kernel 和中间
Tensor。对于小输入，Kernel Launch 固定开销可能占比较高。

算子融合可以：

-   减少 Kernel Launch 次数。
-   减少中间 Tensor 写回和再次读取。
-   提高数据局部性。
-   降低临时显存分配压力。

但融合并非越多越好，过度融合可能增加寄存器压力、降低 Occupancy，或使
Kernel 难以优化。

推理性能需要综合考虑 Attention/GEMM Kernel、Dtype、Tensor Layout、Kernel
Launch、CUDA Stream、Batch/Sequence 分布，以及 KV Cache 布局和访问方式。

------------------------------------------------------------------------

## 5.9 PyTorch 实验：手写 Attention 与 SDPA

### 5.9.1 环境检查

``` python
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
device = "cuda" if torch.cuda.is_available() else "cpu"
```

### 5.9.2 手写 Attention

``` python
import math
import torch

def manual_attention(q, k, v, causal=False):
    # q, k, v: [B, H, S, D]
    d = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1))
    scores = scores / math.sqrt(d)

    if causal:
        s = q.size(-2)
        mask = torch.triu(
            torch.ones(s, s, device=q.device, dtype=torch.bool),
            diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)
```

逐步理解：

-   `transpose(-2, -1)` 交换 K 的最后两个维度。
-   `matmul` 执行批量矩阵乘法。
-   除以 `sqrt(d)` 做缩放。
-   `masked_fill` 屏蔽未来 Token。
-   `softmax` 沿最后一维归一化。
-   最后一次矩阵乘法用概率对 V 加权。

### 5.9.3 使用 PyTorch SDPA

``` python
import torch.nn.functional as F

def sdpa_attention(q, k, v, causal=False):
    return F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=causal
    )
```

SDPA 是统一接口。实际后端会受 PyTorch 版本、设备、Dtype、Shape
和运行环境影响，可能选择 Flash 类 Kernel、Memory-Efficient Kernel
或数学实现。调用 SDPA 不保证一定使用某个指定后端。

### 5.9.4 数值比较

``` python
B, H, S, D = 2, 4, 128, 64
q = torch.randn(B, H, S, D, device=device)
k = torch.randn(B, H, S, D, device=device)
v = torch.randn(B, H, S, D, device=device)

out1 = manual_attention(q, k, v, causal=True)
out2 = sdpa_attention(q, k, v, causal=True)

print(out1.shape, out2.shape)
print("max abs diff:", (out1 - out2).abs().max().item())
assert torch.allclose(out1, out2, atol=1e-4, rtol=1e-4)
```

若使用 FP16/BF16，应根据精度特点调整容差。

### 5.9.5 简单计时

``` python
import time
import torch

def benchmark(fn, warmup=10, iterations=50):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return (time.perf_counter() - start) * 1000 / iterations

print("Manual ms:", benchmark(lambda: manual_attention(q, k, v, True)))
print("SDPA ms:", benchmark(lambda: sdpa_attention(q, k, v, True)))
```

实验注意：

-   Warmup 避免把初始化开销混入结果。
-   CUDA 操作通常异步提交，计时前后需要同步。
-   CPU 与 GPU 结果不能直接用来比较 Kernel 性能。
-   小输入可能主要反映 Launch 开销。
-   改变 S、Batch、Head 数和 Dtype，观察趋势。
-   建议多轮测试并报告中位数或分位数，而非只记录最快一次。
-   本实验不保证 SDPA 强制使用 FlashAttention 后端。

------------------------------------------------------------------------

## 5.10 容量估算实验

``` python
def attention_matrix_bytes(batch, heads, seq, element_bytes=2):
    return batch * heads * seq * seq * element_bytes

def kv_cache_bytes(layers, kv_heads, head_dim, seq, element_bytes=2):
    return 2 * layers * kv_heads * head_dim * seq * element_bytes

def gib(n):
    return n / (1024 ** 3)

print("Attention matrix GiB:",
      gib(attention_matrix_bytes(1, 32, 8192)))
print("KV Cache GiB:",
      gib(kv_cache_bytes(32, 8, 128, 8192)))
```

思考：

1.  为什么完整 Attention 矩阵可能很大？
2.  为什么 KV Cache 随上下文长度线性增长？
3.  KV Heads 从 8 降到 4，容量如何变化？
4.  FlashAttention 优化哪一类中间数据？
5.  FlashAttention 是否意味着不再需要 KV Cache？

------------------------------------------------------------------------

## 5.11 Linux 内核开发经验如何迁移

### 数据局部性

CPU 优化常关注 Cache Locality、Cache Line、False Sharing 和 NUMA
Locality。GPU Attention
同样关注数据局部性：让当前计算需要的数据尽量留在片上，使用 Tiling
复用数据，减少 HBM 访问和中间结果写回。

共同点是数据搬运有成本。不同点是 GPU 的线程组织、存储层次、同步和调度与
CPU 不同。不能把 CUDA Warp 等同 CPU 线程，也不能把 Shared Memory
等同普通进程共享内存。

### 带宽与性能定位

Linux 系统开发中常分析内存带宽、NUMA 访问、DMA、锁竞争和上下文切换。GPU
推理还要分析 HBM 带宽、L2 命中、Kernel 访存效率、PCIe/NVLink
传输、CPU-GPU 同步和 GPU 利用率。

建议采用分层定位流程：

``` text
端到端延迟
   |
   v
拆分 Prefill / Decode
   |
   v
定位 CPU 调度、GPU Kernel、数据传输
   |
   v
判断 Compute-bound / Memory-bound
   |
   v
检查 Shape、Stride、Dtype
   |
   v
检查 Launch、访存和 Occupancy
   |
   v
修改实现并重复基准测试
```

Linux 内核经验的价值在于复杂系统分层定位、资源管理、并发和性能测量；GPU
Kernel 的执行与内存模型仍需专门学习。

------------------------------------------------------------------------

## 5.12 Attention 与 vLLM

典型推理流程：

``` text
请求进入
   |
   v
Scheduler 选择待执行请求
   |
   v
模型前向
   |
   +---- Prefill
   |       |
   |       v
   |   计算 Prompt Attention
   |       |
   |       v
   |   生成并写入 KV Cache
   |
   +---- Decode
           |
           v
       读取历史 KV Cache
           |
           v
       计算新 Token Attention
           |
           v
       追加新 KV
```

在 vLLM 中，Attention 只是整个运行时的一部分，还需要请求调度、KV Cache
分块分配与回收、Block Table 映射、动态
Batch、不同上下文长度适配，以及不同 Attention Backend 的选择。

源码目录、类名和 Kernel 后端会随版本变化。阅读源码应固定 Git
Commit，以实际版本为准。

### 阅读 Attention 调用时的检查清单

1.  Q/K/V 的 Shape 是什么？
2.  Query Head 和 KV Head 数分别是多少？
3.  Tensor Layout 是什么？
4.  KV 来自连续张量还是分页/分块 Cache？
5.  当前是 Prefill 还是 Decode？
6.  是否启用 Causal Mask？
7.  使用哪种 Attention Backend？
8.  是否显式物化中间矩阵？
9.  Kernel 是否支持当前 Dtype、Head Dimension 和布局？
10. 瓶颈更可能来自计算、访存还是调度？

------------------------------------------------------------------------

## 5.13 本章总结

1.  Attention 核心计算是 QKᵀ、Softmax 和 PV。
2.  标准全序列 Attention 的主要矩阵计算量随序列长度平方增长。
3.  显式保存 `[B,H,S,S]` 中间矩阵可能造成巨大显存开销。
4.  Prefill 处理多个 Query Token，Decode 通常处理每请求一个新 Query
    Token，两者负载不同。
5.  FlashAttention 使用 Tiling 和 Online Softmax 减少 HBM
    与片上存储间的数据搬运。
6.  MHA、MQA、GQA 的 KV Head 数会影响 KV Cache 容量和访存需求。
7.  Kernel Launch、算子融合、数据布局和硬件资源使用都会影响性能。
8.  Linux 内核中的局部性、带宽分析和分层定位思维可以迁移，但 GPU
    执行模型需要单独掌握。

------------------------------------------------------------------------

## 5.14 课后练习

### 练习一：推导 Shape

给定 Batch=2、Sequence=1024、Hidden Size=4096、Query Heads=32、KV
Heads=8、Head Dimension=128。写出 X、Q、K、V 和单个 Query Head 的 Score
Shape。

### 练习二：计算 KV Cache

模型 40 层、KV Heads=8、Head Dimension=128、BF16。计算单 Token、4096
Token 和 32768 Token 的 KV Cache 大小，并分析 KV Heads 减半的影响。

### 练习三：Prefill 与 Decode

解释为什么 Prefill 通常有更大的矩阵计算，Decode 为什么可能受 KV
读取带宽影响，以及 Batch Size 对 Decode 利用率和延迟的双重影响。

### 练习四：FlashAttention

解释它是否改变数学定义、Tiling 解决什么问题、Online Softmax
为什么可行、避免写回完整 Score 矩阵有什么收益，以及它是否消除了 KV
Cache。

### 练习五：运行实验

测试 Sequence Length=128、512、2048，Batch
Size=1、2、4；在可用设备上比较 CPU/GPU、手写 Attention/SDPA
的误差和耗时。记录 PyTorch 版本、硬件、Dtype、Shape 和测量方法。

------------------------------------------------------------------------

## 5.15 本章验收标准

-   [ ] 能推导 Q/K/V 和 Score 的 Shape。
-   [ ] 能推导主要计算量 (O(S\^2D))。
-   [ ] 能估算 Attention 矩阵显存。
-   [ ] 能说明 Prefill 与 Decode 的负载差异。
-   [ ] 能解释 Memory-bound 和 Compute-bound。
-   [ ] 能讲清 Tiling 与 Online Softmax。
-   [ ] 能说明 MHA、MQA、GQA 对 KV Cache 的影响。
-   [ ] 能运行 SDPA 实验并检查误差。
-   [ ] 能从 Shape、Layout、Dtype 和 Kernel 分析 Attention 调用。

------------------------------------------------------------------------

## 5.16 下一章预告：KV Cache 原理

下一章进入 vLLM 推理系统的核心主题之一：KV Cache。将学习为什么 Decode
不应重复计算历史 K/V、KV Cache
的数据结构和容量、连续内存分配的局限、内存碎片、PagedAttention、Block 与
Block Table 的映射，以及 KV Cache Manager 与操作系统内存管理的联系。
