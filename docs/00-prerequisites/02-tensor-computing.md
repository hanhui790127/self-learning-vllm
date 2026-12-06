# 第 2 章：Tensor 张量计算基础

> 本章目标：理解深度学习中数据的基本载体 Tensor，掌握 Shape、Stride、内存布局、矩阵乘法和广播机制，为阅读 Transformer、Attention 和 vLLM 源码打下基础。

## 2.1 为什么要理解 Tensor

神经网络并不是直接对“句子”“图片”或“用户请求”进行数学运算，而是先把它们编码成数值。模型中的 Embedding、Linear、Attention、Normalization 等操作，最终都落在 Tensor 上。

理解 Tensor 不只是会调用 `torch.tensor()`。阅读推理引擎源码时，必须能回答：

- 一个张量有多少维，每一维代表什么？
- Tensor 的 Shape 为什么会在某个算子前后改变？
- Tensor 在内存中如何排列？
- `view()`、`reshape()`、`transpose()` 和 `contiguous()` 有什么区别？
- 一个操作会创建新内存，还是只改变元数据？
- 数据类型如何影响显存占用和计算精度？

## 2.2 Scalar、Vector、Matrix 与 Tensor

Tensor 是多维数组的统称。

| 类型 | 维度 | 示例 Shape |
|---|---:|---|
| Scalar | 0 | `[]` |
| Vector | 1 | `[4]` |
| Matrix | 2 | `[3, 4]` |
| 3D Tensor | 3 | `[2, 3, 4]` |
| 4D Tensor | 4 | `[B, C, H, W]` |

```python
import torch

scalar = torch.tensor(3.14)
vector = torch.tensor([1, 2, 3])
matrix = torch.tensor([[1, 2], [3, 4]])
tensor3d = torch.randn(2, 3, 4)

for name, x in [
    ("scalar", scalar),
    ("vector", vector),
    ("matrix", matrix),
    ("tensor3d", tensor3d),
]:
    print(name, "shape=", tuple(x.shape), "ndim=", x.ndim)
```

注意：维度数量并不自动说明语义。`[2, 3, 4]` 可能代表 Batch、Sequence、Hidden，也可能代表其他含义，必须结合模型代码判断。

## 2.3 Shape、Dimension 与 Dtype

- **Shape**：每个维度的长度。
- **ndim**：维度数量。
- **Dtype**：元素的数据类型。
- **numel**：元素总数。
- **element_size**：单个元素占用的字节数。

```python
x = torch.randn(2, 128, 4096, dtype=torch.float16)

print("shape:", x.shape)
print("ndim:", x.ndim)
print("numel:", x.numel())
print("dtype:", x.dtype)
print("element bytes:", x.element_size())
print("storage bytes:", x.numel() * x.element_size())
```

Tensor 的理论数据载荷大小：

\[
M = \left(\prod_{i=1}^{n} d_i\right)\times s
\]

其中 \(d_i\) 是第 \(i\) 个维度的长度，\(s\) 是每个元素的字节数。

常见数据类型的元素大小：

| Dtype | 常见元素大小 |
|---|---:|
| `float32` | 4 bytes |
| `float16` | 2 bytes |
| `bfloat16` | 2 bytes |
| `int64` | 8 bytes |
| `int32` | 4 bytes |
| `int8` | 1 byte |

实际显存占用还可能包含对齐、分配器缓存、元数据和临时张量等开销。

## 2.4 理解 Transformer 中的 Tensor Shape

设：

- \(B\)：Batch Size
- \(S\)：Sequence Length
- \(H\)：Hidden Size
- \(N\)：Attention Head 数
- \(D=H/N\)：每个 Head 的维度

输入 Transformer 的隐藏状态通常可以表示为：

\[
X \in \mathbb{R}^{B\times S\times H}
\]

经过线性层生成 Q、K、V 后，常见逻辑形状为：

\[
Q,K,V \in \mathbb{R}^{B\times S\times H}
\]

再拆分 Head：

\[
Q,K,V \in \mathbb{R}^{B\times N\times S\times D}
\]

不同实现可能采用 `[B, S, N, D]` 或合并 Batch/Head 等布局。阅读源码时，不要只凭变量名推断维度顺序，要查看 `shape`、`view`、`reshape`、`transpose` 和算子约定。

## 2.5 Tensor 的内存布局：Stride

Tensor 的 Shape 告诉你逻辑维度大小，Stride 告诉你沿每个维度移动一个元素时，底层存储地址需要跨过多少个元素。

对于一个二维连续 Tensor：

```python
x = torch.arange(12).reshape(3, 4)
print(x)
print("shape:", x.shape)
print("stride:", x.stride())
```

通常得到：

```text
shape: (3, 4)
stride: (4, 1)
```

其地址偏移可写为：

\[
offset(i,j)=i\times stride_0+j\times stride_1
\]

因此：

\[
offset(i,j)=4i+j
\]

这对应常见的 Row-major 布局：同一行的元素在内存中相邻。

## 2.6 Transpose、View 与 Contiguous

### 2.6.1 Transpose 通常改变元数据

```python
x = torch.arange(12).reshape(3, 4)
y = x.transpose(0, 1)

print("x:", x.shape, x.stride())
print("y:", y.shape, y.stride())
print("same data pointer:", x.data_ptr() == y.data_ptr())
```

`transpose()` 通常返回共享底层存储、但 Shape 和 Stride 不同的视图。它不一定立即复制数据。

### 2.6.2 View 的限制

```python
x = torch.arange(12).reshape(3, 4)
y = x.transpose(0, 1)

try:
    z = y.view(12)
except RuntimeError as e:
    print("view failed:", e)
```

`view()` 要求原有存储布局能够满足目标视图的步长约束。非连续 Tensor 不一定能直接 `view()` 成目标 Shape。

### 2.6.3 Reshape 与 Contiguous

```python
z = y.reshape(12)
print(z.shape)

y_contiguous = y.contiguous()
z2 = y_contiguous.view(12)
print(z2.shape)
```

`reshape()` 会尽可能返回视图；如果布局不允许，可能创建拷贝。`contiguous()` 在需要时创建符合连续内存布局的新 Tensor。

性能敏感代码中，隐式拷贝可能带来额外显存和带宽成本。

## 2.7 矩阵乘法

对于：

\[
A\in\mathbb{R}^{M\times K},\quad
B\in\mathbb{R}^{K\times N}
\]

矩阵乘法：

\[
C=AB,\quad C\in\mathbb{R}^{M\times N}
\]

计算元素：

\[
C_{ij}=\sum_{k=0}^{K-1}A_{ik}B_{kj}
\]

PyTorch 示例：

```python
A = torch.randn(2, 3)
B = torch.randn(3, 4)
C = A @ B

print(A.shape)  # [2, 3]
print(B.shape)  # [3, 4]
print(C.shape)  # [2, 4]
```

矩阵乘法的主要计算量通常与 \(MKN\) 成正比。实际性能还取决于数据类型、内存布局、硬件矩阵单元和 Kernel 实现。

## 2.8 Batch Matrix Multiplication

对于批量矩阵乘法：

\[
A:[B,M,K],\quad B:[B,K,N]
\]

输出：

\[
C:[B,M,N]
\]

```python
A = torch.randn(8, 16, 32)
B = torch.randn(8, 32, 64)
C = torch.bmm(A, B)

print(C.shape)  # [8, 16, 64]
```

Transformer 中的多个 Attention Head 常常可以通过批量矩阵乘法或等价的融合 Kernel 并行处理。

## 2.9 Broadcasting：广播机制

广播允许形状兼容的 Tensor 参与逐元素运算，而不必显式复制数据。

例如：

```python
x = torch.randn(2, 3)
bias = torch.randn(3)

y = x + bias
print(x.shape, bias.shape, y.shape)
```

`bias` 的逻辑形状 `[3]` 与 `[2, 3]` 对齐后，可以沿第一个维度广播。

从右向左比较维度时，每一维必须相等，或其中一个维度为 1；缺失的前导维度视作 1。

常见例子：

| A | B | 输出 |
|---|---|---|
| `[2, 3]` | `[3]` | `[2, 3]` |
| `[2, 1, 4]` | `[1, 3, 1]` | `[2, 3, 4]` |
| `[2, 3]` | `[4]` | 不兼容 |

广播在逻辑上扩展维度，并不意味着一定实际复制全部数据；具体实现由算子决定。

## 2.10 CPU Tensor 与 GPU Tensor

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

x = torch.randn(1024, 1024, device=device)
y = x @ x

print("device:", y.device)
print("shape:", y.shape)
```

CPU 与 GPU Tensor 通常位于不同的存储空间。跨设备操作可能需要数据传输，不能把 `.to("cuda")` 当作零成本操作。

在真实推理系统中，数据搬运、Pinned Memory、异步传输和 CUDA Stream 都会影响端到端性能。

## 2.11 一个完整的小实验：观察布局与拷贝

```python
import torch

x = torch.randn(4, 8)
t = x.transpose(0, 1)
r = t.reshape(-1)
c = t.contiguous()

print("x:", x.shape, x.stride(), x.is_contiguous())
print("t:", t.shape, t.stride(), t.is_contiguous())
print("r:", r.shape, r.stride(), r.is_contiguous())
print("c:", c.shape, c.stride(), c.is_contiguous())
```

建议进一步观察 `data_ptr()`，并对比不同操作前后的内存地址。但要注意：内存地址相同/不同只能说明特定运行时状态下的存储关系，不应据此推断所有 PyTorch 版本和所有算子都采用相同策略。

## 2.12 与 vLLM 的关系

理解 Tensor 是阅读 vLLM 的基础：

- Model Runner 需要准备符合模型要求的输入 Tensor。
- Attention Backend 需要处理特定布局的 Q/K/V。
- KV Cache 有明确的 Block、Head、Token 和 Head Dimension 组织方式。
- Kernel 对 Shape、Stride、Dtype 和内存对齐可能有严格要求。
- Tensor 并行会改变权重和中间 Tensor 的分片布局。
- 不必要的 Tensor 拷贝可能增加显存带宽压力和执行时间。

阅读源码时建议养成习惯：每遇到关键 Tensor，就记录 Shape、Dtype、Device、Stride 和是否 Contiguous。

## 2.13 与 Linux 内核知识的联系

| Tensor / GPU 概念 | Linux / 系统概念类比 |
|---|---|
| Shape 与 Stride | 逻辑数据结构与地址计算 |
| Contiguous | 连续内存区域与局部性 |
| Tensor 拷贝 | 内存复制与带宽消耗 |
| CPU/GPU 数据传输 | 设备 I/O 与 DMA |
| 显存容量 | 有限资源池与分配策略 |
| 多 Tensor 生命周期 | 对象生命周期与内存回收 |

这些是帮助建立直觉的类比，不代表 Tensor 存储和 Linux 虚拟内存机制完全相同。

## 2.14 本章总结

1. Tensor 是深度学习计算的基本数据载体。
2. Shape 描述逻辑维度，Stride 描述地址步进。
3. Dtype 决定元素表示方式，并直接影响数据载荷大小。
4. Transpose 常通过改变元数据表达视图。
5. `view()` 对内存布局有约束，`reshape()` 必要时可能复制。
6. `contiguous()` 可在需要时生成连续布局。
7. 矩阵乘法和 Batch Matrix Multiplication 是 Transformer 的核心计算形式。
8. Broadcasting 让不同形状的 Tensor 进行兼容的逐元素运算。
9. GPU 推理不仅要关注计算，也要关注数据传输和内存布局。

## 2.15 课后练习

1. 创建一个 `[2, 3, 4]` Tensor，打印 Shape、Stride、Dtype 和内存载荷大小。
2. 对 `[3, 4]` Tensor 执行 `transpose(0, 1)`，解释 Shape 和 Stride 如何变化。
3. 比较 `view()` 与 `reshape()` 在非连续 Tensor 上的行为。
4. 写出 `[B, S, H]` 变换为 `[B, N, S, D]` 的 Shape 变化过程，并说明 \(H=N\times D\)。
5. 用 `torch.bmm()` 实现一组 Batch 矩阵乘法。
6. 构造两个不兼容的 Shape，观察 Broadcasting 报错并解释原因。

## 2.16 本章验收标准

- [ ] 能解释 Tensor 的 Shape、ndim、Dtype、Stride。
- [ ] 能计算 Tensor 的理论数据载荷大小。
- [ ] 能解释 Row-major 布局和地址偏移。
- [ ] 能区分视图操作和可能发生的内存拷贝。
- [ ] 能正确推导矩阵乘法和 Batch 矩阵乘法输出 Shape。
- [ ] 能判断两个 Tensor 是否满足 Broadcasting 规则。
- [ ] 能解释 Tensor 布局为什么会影响 GPU Kernel 性能。
