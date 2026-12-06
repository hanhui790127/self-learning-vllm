# 第 2 章：PagedAttention

## 2.1 本章目标

PagedAttention 是 vLLM 早期论文和系统设计中的重要技术。它借鉴分页式内存管理思想，将请求的 KV Cache 按固定大小的 Block 管理，避免为每个请求预留一段大而连续的显存。

本章学习：
- Attention 为什么需要 KV Cache；
- 连续 KV Cache 分配的局限；
- Logical Block、Physical Block 和 Block Table；
- Token 到 KV Block 的地址映射；
- PagedAttention 与操作系统分页的相似点和区别。

## 2.2 Attention 与 KV Cache

自回归生成时，当前 Token 的 Attention 需要访问此前 Token 的 Key 和 Value。如果每一步都重新计算历史 Token 的 K/V，会产生大量重复计算。

因此推理系统通常缓存历史 K/V：

```text
Prompt Tokens
     |
     v
Transformer Layers
     |
     +----> K Cache
     |
     +----> V Cache
                 |
                 v
             KV Cache
                 |
                 v
       Later Decode Steps Read
```

KV Cache 的大小随层数、KV Head 数、Head Dimension、数据类型和上下文长度增长。

对单请求做一个简化估算：

\[
M_{KV}=2 \times L \times S \times H_{kv}\times d_h\times b
\]

其中：
- \(L\)：Transformer 层数；
- \(S\)：缓存 Token 数；
- \(H_{kv}\)：KV Head 数；
- \(d_h\)：每个 Head 的维度；
- \(b\)：每个元素的字节数；
- 系数 2 表示 K 和 V。

实际布局还取决于模型并行、KV Cache dtype 和具体实现。

## 2.3 连续分配的问题

假设每个请求都分配一块连续 KV Cache：

```text
GPU Memory
+------------------+
| Request A        |
+------------------+
| Request B        |
+------------------+
| Request C        |
+------------------+
| Free Space       |
+------------------+
```

在线服务中的请求长度不同，且请求会不断加入和退出。连续分配容易产生：
- 内部空间浪费：预留容量没有被使用；
- 外部碎片：空闲空间分散；
- 扩容困难：请求增长时可能需要搬迁或重新分配；
- 难以高效共享相同前缀。

## 2.4 分页式 KV Block

PagedAttention 将 KV Cache 划分为固定大小的物理 Block。一个请求的逻辑 Token 序列映射到多个物理 Block，这些 Block 不要求在显存中连续。

```text
Request Token Sequence
  Logical Block 0
  Logical Block 1
  Logical Block 2
       |
       v
    Block Table
       |
       +---- Logical 0 -> Physical 7
       +---- Logical 1 -> Physical 2
       +---- Logical 2 -> Physical 9
```

这样，逻辑上连续的 Token 序列可以存放在物理上分散的 KV Block 中。

## 2.5 Token 到 Block 的映射

假设每个 KV Block 可以存放 \(B\) 个 Token，Token 的逻辑位置为 \(t\)。

逻辑 Block 编号：

\[
block_{logical}=\left\lfloor\frac{t}{B}\right\rfloor
\]

Block 内偏移：

\[
offset=t\bmod B
\]

再通过 Block Table 查找物理 Block：

\[
block_{physical}=BlockTable[block_{logical}]
\]

例如 Block Size 为 16，Token 位置为 35：

- Logical Block = 2；
- Offset = 3；
- 再通过 Block Table 找到实际物理 Block。

## 2.6 简化映射实验

```python
block_size = 16
block_table = [7, 2, 9, 4]

def locate_token(token_position):
    logical_block = token_position // block_size
    offset = token_position % block_size
    physical_block = block_table[logical_block]
    return physical_block, offset

for token in [0, 15, 16, 35, 48]:
    print(token, locate_token(token))
```

注意：该实验只模拟逻辑到物理 Block 的映射，不包含真实 KV Tensor 布局和 CUDA Attention Kernel。

## 2.7 PagedAttention 的价值

- 按需分配 KV Block；
- 降低预留未使用空间造成的浪费；
- 允许逻辑序列映射到非连续物理 Block；
- 支持请求动态增长；
- 为 Prefix Caching 等共享机制提供基础；
- 让 KV Cache 管理更适合动态请求负载。

PagedAttention 不意味着显存完全没有碎片，也不代表所有分配和访问成本都消失。Block Size、布局、Kernel 和负载都会影响实际效果。

## 2.8 与 Linux 虚拟内存的联系

| Linux 虚拟内存 | 推理运行时 KV 管理 |
|---|---|
| 虚拟页 | 逻辑 KV Block |
| 物理页框 | 物理 KV Block |
| 页表 | Block Table / 映射元数据 |
| 页框分配器 | KV Block Pool |
| 页回收 | KV Block 回收 |

关键区别：
1. PagedAttention 不是完整的 CPU 虚拟内存系统；
2. KV Block 通常按 Token 和模型布局定义，不等于系统页大小；
3. GPU Kernel 通常通过显式 Block Table 或专用元数据访问 KV；
4. 它不提供普通进程虚拟内存的缺页异常、进程隔离等完整语义。

## 2.9 源码阅读方向

建议追踪：
```text
vllm/v1/kv_cache_interface.py
vllm/v1/core/kv_cache_manager.py
vllm/v1/core/block_pool.py
vllm/v1/worker/gpu_model_runner.py
vllm/v1/attention/
```

重点确认：
- Block Size 在哪里确定；
- KV Cache Tensor 的 Shape 和 Dtype；
- Block Table 如何生成；
- Attention Kernel 如何读取 Block Table；
- 请求结束后 Block 如何回收。

## 2.10 本章总结

PagedAttention 的关键不是简单地把 KV Cache 切成小块，而是建立逻辑 Token 序列到物理 KV Block 的映射，使动态请求能够按需使用非连续显存资源。

## 2.11 课后练习

1. 为什么自回归 Decode 需要 KV Cache？
2. 连续分配在动态请求场景下有什么问题？
3. Logical Block 和 Physical Block 有什么区别？
4. Block Size 如何影响空间浪费和管理开销？
5. PagedAttention 与 Linux 分页机制有哪些相似点和区别？
6. 编写一个 Block Table 映射模拟器。

## 2.12 延伸阅读

- [PagedAttention Paper](https://arxiv.org/abs/2309.06180)
- [vLLM Documentation](https://docs.vllm.ai/)
