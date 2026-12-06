# 第 4 章：Transformer 原理

> vLLM 入门前置知识------AI 大模型推理基础 \| 04 / 07\
> 难度：入门到进阶 \| 建议学习时间：3～4 天\
> 前置知识：Python 与 PyTorch、Tensor 张量计算、GPU 基础架构

------------------------------------------------------------------------

## 4.1 本章目标

完成本章后，你应该能够：

1.  解释 Token、Embedding、Position Encoding 在模型输入阶段的作用。
2.  理解 Transformer 的整体结构，以及 Encoder、Decoder 的区别。
3.  推导 Scaled Dot-Product Attention 的基本计算过程。
4.  理解 Self-Attention、Causal Mask 和 Multi-Head Attention。
5.  区分 MHA、MQA 和 GQA，理解它们与 KV Cache 容量的关系。
6.  理解 FFN、Residual Connection、LayerNorm 和 RMSNorm 的作用。
7.  解释 Decoder-only Transformer 如何根据已有 Token 预测下一个 Token。
8.  使用 PyTorch 实现一个简化版 Causal Self-Attention 和 Transformer
    Block。
9.  把 Transformer 的计算过程与后续 vLLM 的 Prefill、Decode、KV Cache
    联系起来。

本章重点是理解模型结构与张量计算，不要求训练大模型，也不要求实现高性能
CUDA Kernel。

## 4.2 从一句话到下一个 Token

假设用户输入：

``` text
今天天气怎么样？
```

模型不会直接把这句话作为普通字符串送进 GPU。典型过程如下：

``` text
用户文本
   |
   v
Tokenizer
   |
   v
Token IDs
   |
   v
Token Embedding
   |
   +--> 位置编码 / RoPE
   |
   v
Transformer Layer 1
   |
   v
Transformer Layer 2
   |
   v
       ...
   |
   v
Transformer Layer N
   |
   v
Hidden States
   |
   v
LM Head（映射到词表维度）
   |
   v
Logits
   |
   v
Sampling / Decoding
   |
   v
下一个 Token
```

这里有几个关键概念：

-   **Tokenizer**：把文本切分并映射成 Token ID。
-   **Token ID**：词表中的整数索引。
-   **Embedding**：把离散 Token ID 转换为连续向量。
-   **Transformer**：通过多层神经网络计算上下文表示。
-   **Logits**：模型对词表中各 Token 给出的未归一化分数。
-   **Sampling / Decoding**：根据 Logits 选择下一个 Token。

注意：模型的输出通常不是直接输出一个汉字或单词，而是先产生词表维度的
Logits，再由采样或解码策略选择 Token。选出的 Token
会追加到上下文中，继续下一轮生成。

## 4.3 Tokenizer 与 Token ID

### 4.3.1 为什么需要 Tokenizer

神经网络主要处理数值
Tensor，而人类输入的是文本。因此需要把文本转换成离散整数序列。

例如，某个 Tokenizer 可能将文本：

``` text
Hello world
```

转换成：

``` text
[15496, 995]
```

这只是示意，实际 Token ID 取决于具体模型和 Tokenizer。

Token 不一定等于一个完整单词。它可能是：

-   一个完整单词。
-   单词的一部分。
-   一个汉字或多个汉字片段。
-   标点符号。
-   空格或特殊控制标记。

### 4.3.2 Token ID 是索引，不是语义向量

Token ID 是整数索引。例如：

``` text
Token ID = 15496
```

它本身并不表达"Hello"的语义。模型会通过 Embedding 矩阵查找对应的向量。

如果词表大小为 (V)，隐藏维度为 (d\_{`\text{model}`{=tex}})，Embedding
矩阵可表示为：

\[ E `\in `{=tex}`\mathbb{R}`{=tex}\^{V
`\times `{=tex}d\_{`\text{model}`{=tex}}} \]

输入 Token ID 为 (t) 时，对应的向量是：

\[ x=E\[t\] \]

多个 Token 组成序列后：

\[ X `\in `{=tex}`\mathbb{R}`{=tex}\^{B `\times `{=tex}S
`\times `{=tex}d\_{`\text{model}`{=tex}}} \]

其中：

-   (B)：Batch Size。
-   (S)：序列长度。
-   (d\_{`\text{model}`{=tex}})：隐藏维度。

## 4.4 Embedding：把离散 ID 转换为向量

Embedding 可以理解为一个可训练的查表矩阵。

假设：

-   词表大小 (V=50000)。
-   隐藏维度 (d\_{`\text{model}`{=tex}}=4096)。

那么 Embedding 矩阵形状是：

\[ E `\in `{=tex}`\mathbb{R}`{=tex}\^{50000 `\times 4096`{=tex}} \]

如果输入序列包含 10 个 Token，查表之后得到：

\[ X `\in `{=tex}`\mathbb{R}`{=tex}\^{10 `\times 4096`{=tex}} \]

每个 Token 对应一个 4096 维向量。

### 4.4.1 PyTorch 示例

``` python
import torch
import torch.nn as nn

vocab_size = 1000
hidden_size = 128

embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=hidden_size
)

token_ids = torch.tensor([[10, 25, 80, 99]])

x = embedding(token_ids)

print("Token IDs:", token_ids.shape)
print("Embedding:", x.shape)
```

输出形状：

``` text
Token IDs: torch.Size([1, 4])
Embedding: torch.Size([1, 4, 128])
```

输入是整数索引，输出是浮点 Tensor。

### 4.4.2 Embedding 的参数规模

Embedding 参数数量：

\[
N\_{`\text{embedding}`{=tex}}=V`\times `{=tex}d\_{`\text{model}`{=tex}}
\]

例如：

\[ 50000`\times4096`{=tex}=204,800,000 \]

即约 2.048 亿个参数。因此词表规模和隐藏维度都会影响 Embedding
的参数量和显存占用。

## 4.5 Transformer 整体架构

### 4.5.1 Transformer 的基本组成

Transformer 最初由 Encoder 和 Decoder 两部分构成：

``` text
输入序列
   |
   v
Embedding + Position Encoding
   |
   v
Encoder
   |
   +-- Multi-Head Self-Attention
   +-- Feed Forward Network
   |
   v
Encoder 输出
   |
   v
Decoder
   |
   +-- Masked Self-Attention
   +-- Encoder-Decoder Attention
   +-- Feed Forward Network
   |
   v
输出序列
```

但当前很多主流生成式大语言模型采用 **Decoder-only
Transformer**，不需要原始 Encoder-Decoder 结构中的独立 Encoder 和
Cross-Attention 模块。

### 4.5.2 三种常见 Transformer 结构

  ----------------------------------------------------------------------------
  结构                    注意力特点              常见用途
  ----------------------- ----------------------- ----------------------------
  Encoder-only            双向 Self-Attention     文本理解、分类、表示学习

  Encoder-Decoder         Encoder                 序列到序列任务
                          双向注意力，Decoder     
                          因果注意力并可做        
                          Cross-Attention         

  Decoder-only            因果 Self-Attention     自回归文本生成、大语言模型
  ----------------------------------------------------------------------------

例如，BERT 属于 Encoder-only 架构；原始 Transformer 翻译模型属于
Encoder-Decoder 架构；GPT 系列常见模型属于 Decoder-only 架构。

不同模型的具体层结构、归一化、位置编码、注意力变体和激活函数可能不同，不能认为所有
LLM 都完全相同。

### 4.5.3 Decoder-only 的整体结构

典型 Decoder-only 模型可以抽象为：

``` text
Token IDs
    |
    v
Token Embedding
    |
    v
+-----------------------------+
| Transformer Block 1         |
|                             |
|  RMSNorm / LayerNorm        |
|  Causal Self-Attention      |
|  Residual Connection        |
|                             |
|  RMSNorm / LayerNorm        |
|  FFN / MLP                  |
|  Residual Connection        |
+-----------------------------+
    |
    v
+-----------------------------+
| Transformer Block 2         |
+-----------------------------+
    |
    v
             ...
    |
    v
+-----------------------------+
| Transformer Block N         |
+-----------------------------+
    |
    v
Final Norm
    |
    v
LM Head
    |
    v
Logits
```

这是常见的 Pre-Norm 结构示意。实际模型可能使用
RMSNorm、不同的残差布局、不同的 MLP 结构，也可能对 Embedding 与 LM Head
权重进行共享。

## 4.6 位置编码：模型如何知道 Token 的顺序

### 4.6.1 为什么需要位置信息

Self-Attention 本身主要根据 Token
内容之间的相互关系计算权重。如果没有位置机制，模型难以区分：

``` text
小猫追小狗
```

与：

``` text
小狗追小猫
```

Token 集合相同，但顺序不同，语义也不同。

因此 Transformer 需要某种位置信息机制。

### 4.6.2 绝对位置编码

原始 Transformer 使用正弦和余弦函数构造位置编码。

\[ PE(pos,2i)=
`\sin`{=tex}`\left`{=tex}(`\frac{pos}{10000^{2i/d}}`{=tex}`\right`{=tex})
\]

\[ PE(pos,2i+1)=
`\cos`{=tex}`\left`{=tex}(`\frac{pos}{10000^{2i/d}}`{=tex}`\right`{=tex})
\]

其中：

-   (pos)：Token 的位置。
-   (i)：维度索引。
-   (d)：隐藏维度。

然后将位置向量与 Token Embedding 相加：

\[ X\_{`\text{input}`{=tex}}=E\_{`\text{token}`{=tex}}+PE \]

这种方式为不同位置提供不同编码。

### 4.6.3 RoPE：旋转位置编码

很多现代 Decoder-only LLM 使用 RoPE（Rotary Position Embedding）。

RoPE 的核心思想是：对 Query 和 Key
的特征维度按位置进行旋转，使注意力计算能够体现相对位置信息。

把一对维度看作二维向量：

\[
```{=tex}
\begin{bmatrix}
x_1'\\
x_2'
\end{bmatrix}
```
=
```{=tex}
\begin{bmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{bmatrix}
\begin{bmatrix}
x_1\\
x_2
\end{bmatrix}
```
\]

其中旋转角度与位置有关，频率通常随维度变化。

更重要的是，RoPE 作用于 Attention 中的 Query 和
Key，使得它们的内积能够包含相对位置关系。简化理解：

``` text
Q ----> 按位置旋转 ----> Q'
K ----> 按位置旋转 ----> K'
                         |
                         v
                      Q' · K'
                         |
                         v
                 注意力分数包含位置信息
```

注意：

-   RoPE 通常应用于 Q 和 K，而不是简单地对所有输入 Embedding
    做同样的旋转。
-   不同模型可能使用不同的 RoPE 配置、缩放或长上下文扩展策略。
-   RoPE 的具体实现可能涉及频率向量、维度配对、缓存和 Kernel 优化。

这会在后续 Attention 和 KV Cache 章节继续展开。

## 4.7 Self-Attention：Transformer 的核心

### 4.7.1 Attention 要解决什么问题

假设输入句子：

``` text
小明把苹果放进篮子，因为它很大。
```

模型需要根据上下文理解"它"可能指向什么。Self-Attention 允许一个 Token
在计算表示时参考序列中的其他 Token。

每个 Token 会生成三组向量：

-   Query（Q）：当前 Token 想查询什么信息。
-   Key（K）：当前 Token 提供什么可匹配的信息。
-   Value（V）：当前 Token 提供什么内容。

### 4.7.2 Q、K、V 的线性变换

输入隐藏状态：

\[
X`\in`{=tex}`\mathbb{R}`{=tex}\^{B`\times `{=tex}S`\times `{=tex}d\_{`\text{model}`{=tex}}}
\]

通过三个可训练矩阵：

\[ Q=XW_Q \]

\[ K=XW_K \]

\[ V=XW_V \]

在最简单的单头情况下，Q、K、V 的最后一维可以是 (d_k)、(d_k)、(d_v)。

### 4.7.3 计算注意力分数

Query 与 Key 做点积：

\[ Scores=QK\^T \]

点积越大，表示两个向量在当前空间中的匹配程度越高。

为什么要除以 (`\sqrt{d_k}`{=tex})？

当维度较大时，点积数值可能变大，Softmax
容易进入梯度较小的区域。因此进行缩放：

\[ Scores=`\frac{QK^T}{\sqrt{d_k}}`{=tex} \]

### 4.7.4 Softmax 生成注意力权重

\[ AttentionWeights=
Softmax`\left`{=tex}(`\frac{QK^T}{\sqrt{d_k}}`{=tex}`\right`{=tex}) \]

Softmax 将一组分数转化为归一化权重。对某个 Query 来说，权重描述它从不同
Key 对应位置聚合信息的比例。

### 4.7.5 加权求和 Value

\[ Attention(Q,K,V)=
Softmax`\left`{=tex}(`\frac{QK^T}{\sqrt{d_k}}`{=tex}`\right`{=tex})V \]

这就是 Scaled Dot-Product Attention 的核心公式。

整体过程：

``` text
输入 X
  |
  +----> Q
  |
  +----> K
  |
  +----> V
         |
         v
      Q × K^T
         |
         v
      除以 √d_k
         |
         v
      加 Mask（如果需要）
         |
         v
       Softmax
         |
         v
       Attention 权重
         |
         v
       × V
         |
         v
      输出结果
```

## 4.8 Causal Mask：为什么不能看到未来 Token

### 4.8.1 自回归生成的约束

Decoder-only 语言模型通常按从左到右的方式生成 Token。

例如：

``` text
我 喜欢 学习
```

预测"喜欢"时，模型不能利用尚未生成的"学习"之后的信息；预测某个位置时，只能访问当前位置及之前的位置。

这称为因果约束（Causal Constraint）。

### 4.8.2 Causal Mask 的矩阵形式

对于长度为 4 的序列，允许访问的位置可以表示为：

``` text
位置        Key 0  Key 1  Key 2  Key 3
Query 0       允许   禁止   禁止   禁止
Query 1       允许   允许   禁止   禁止
Query 2       允许   允许   允许   禁止
Query 3       允许   允许   允许   允许
```

数学上：

\[ M\_{i,j}=
```{=tex}
\begin{cases}
0, & j\leq i\\
-\infty, & j>i
\end{cases}
```
\]

加入 Mask：

\[ Attention(Q,K,V)= Softmax`\left`{=tex}(
`\frac{QK^T}{\sqrt{d_k}}`{=tex}+M `\right`{=tex})V \]

被禁止的位置在 Softmax 后权重为
0（实际实现使用适当的数据类型和数值表示）。

### 4.8.3 为什么 Causal Mask 对 KV Cache 很重要

生成第 (t) 个 Token 时，模型只需要使用历史 Token 和当前 Token
的信息，不需要访问未来 Token。

这让 Decode 可以逐步追加新的 K/V，并复用之前已经计算好的历史 K/V。这是
KV Cache 能够成立的重要前提之一。

## 4.9 Multi-Head Attention

### 4.9.1 为什么需要多个 Head

单个 Attention Head 只在一个投影子空间中计算关联关系。

Multi-Head Attention 将隐藏状态投影到多个 Head，让不同 Head
可以学习不同的关系模式。

例如，不同 Head 可能关注：

-   邻近 Token。
-   句法关系。
-   指代关系。
-   长距离依赖。

这些只是直观示例，不意味着每个 Head 都具有固定且可解释的语义职责。

### 4.9.2 计算过程

假设隐藏维度为：

\[ d\_{`\text{model}`{=tex}}=512 \]

Head 数量：

\[ h=8 \]

每个 Head 的维度：

\[ d_k=`\frac{512}{8}`{=tex}=64 \]

每个 Head 分别计算：

\[ head_i=Attention(Q_i,K_i,V_i) \]

然后拼接：

\[ Concat(head_1,`\ldots`{=tex},head_h) \]

再经过输出投影：

\[ MultiHead(Q,K,V)=Concat(head_1,`\ldots`{=tex},head_h)W_O \]

### 4.9.3 张量形状

输入：

\[ X:\[B,S,d\_{`\text{model}`{=tex}}\] \]

投影后可以整理为：

\[ Q,K,V:\[B,h,S,d_k\] \]

Attention 输出：

\[ O:\[B,h,S,d_k\] \]

拼接 Head：

\[ O\_{`\text{concat}`{=tex}}:\[B,S,h`\times `{=tex}d_k\] \]

输出投影后：

\[ Y:\[B,S,d\_{`\text{model}`{=tex}}\] \]

这部分张量形状是后续阅读 Attention Kernel 的重要基础。

## 4.10 MHA、MQA 与 GQA

现代 LLM 不一定采用传统的 Multi-Head Attention。为了减少 KV Cache
占用和访存成本，很多模型采用 MQA 或 GQA。

### 4.10.1 MHA：Multi-Head Attention

传统 MHA 中，Query Heads、Key Heads 和 Value Heads 数量通常相同。

例如：

``` text
Q Heads: 8
K Heads: 8
V Heads: 8
```

每个 Query Head 对应一组 Key 和 Value Head。

### 4.10.2 MQA：Multi-Query Attention

MQA 中有多个 Query Head，但所有 Query Head 共享一组 Key 和 Value：

``` text
Q Heads: 8
K Heads: 1
V Heads: 1
```

这样可以显著减少 K/V 的存储量和读取量，但可能改变模型效果与计算特征。

### 4.10.3 GQA：Grouped-Query Attention

GQA 介于 MHA 和 MQA 之间。多个 Query Head 共享一组 K/V Head。

例如：

``` text
Q Heads: 8

K Heads: 2
V Heads: 2

每 4 个 Query Heads 共享一组 K/V
```

### 4.10.4 三者对比

  机制     Query Heads   KV Heads KV Cache 相对规模（其他条件相同）
  ------ ------------- ---------- -----------------------------------
  MHA                8          8 8
  GQA                8          2 2
  MQA                8          1 1

这里的相对规模按 KV Head 数量比较，实际模型还要考虑层数、序列长度、Head
Dimension、数据类型等。

**与 vLLM 的关系：** KV Cache 的内存需求与 KV Heads 数量直接相关。理解
GQA/MQA，才能理解不同模型的 KV Cache
容量为什么不同，以及推理引擎为什么必须读取模型的 Attention 配置。

## 4.11 Feed Forward Network（FFN / MLP）

Attention 负责在 Token 之间聚合信息；FFN 则对每个 Token
的隐藏表示进行非线性变换。

### 4.11.1 经典 FFN

经典 Transformer FFN：

\[ FFN(x)=`\max`{=tex}(0,xW_1+b_1)W_2+b_2 \]

第一层通常把隐藏维度扩展到更大的中间维度，经过激活函数后再投影回模型隐藏维度。

例如：

``` text
d_model = 4096
d_ff    = 11008
```

典型数据形状：

``` text
[B, S, 4096]
      |
      v
[B, S, 11008]
      |
      v
Activation
      |
      v
[B, S, 4096]
```

### 4.11.2 GELU 与 SwiGLU

不同模型使用不同激活函数和 MLP 变体。

常见激活函数包括：

-   ReLU。
-   GELU。
-   SiLU / Swish。

很多现代 LLM 使用 SwiGLU 一类门控 MLP。其简化形式可以写成：

\[ FFN(x)= `\left`{=tex}(SiLU(xW_1)`\odot `{=tex}xW_3`\right`{=tex})W_2
\]

其中 (`\odot`{=tex}) 表示逐元素乘法。

门控结构让网络可以通过一个分支调节另一个分支的信息。

注意：不同模型的矩阵命名、偏置、维度和权重布局可能不同，阅读源码时应以具体模型实现为准。

## 4.12 Residual Connection：残差连接

深层网络如果每一层都只做全新变换，训练和信息传递可能变得困难。

Residual Connection 让输入可以直接绕过子层，与子层输出相加：

\[ y=x+F(x) \]

示意：

``` text
        +--------------------+
        |                    |
        v                    |
      输入 x                 |
        |                    |
        v                    |
   Attention / FFN           |
        |                    |
        v                    |
      F(x)                   |
        |                    |
        +-------- (+) <------+
                 |
                 v
               输出
```

残差连接为信息和梯度提供了更直接的路径，有助于训练深层网络。

在实际 Transformer 中，Norm、Attention、FFN 和 Residual
的具体先后顺序取决于架构。

## 4.13 LayerNorm 与 RMSNorm

### 4.13.1 LayerNorm

LayerNorm 通常对一个 Token 的隐藏维度进行归一化。

给定向量 (x)，计算：

\[ `\mu`{=tex}=`\frac{1}{d}`{=tex}`\sum`{=tex}\_{i=1}\^{d}x_i \]

\[
`\sigma`{=tex}\^2=`\frac{1}{d}`{=tex}`\sum`{=tex}\_{i=1}^{d}(x_i-`\mu`{=tex})^2
\]

归一化：

\[ `\hat{x}`{=tex}\_i=`\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}`{=tex}
\]

再进行可学习的缩放和平移：

\[ y_i=`\gamma`{=tex}\_i`\hat{x}`{=tex}\_i+`\beta`{=tex}\_i \]

### 4.13.2 RMSNorm

RMSNorm 不减去均值，而是使用均方根进行缩放：

\[ RMS(x)=`\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}`{=tex} \]

\[ y_i=`\frac{x_i}{RMS(x)}`{=tex}`\gamma`{=tex}\_i \]

RMSNorm 结构相对简单，常见于现代 Decoder-only LLM。

### 4.13.3 对比

  项目           LayerNorm             RMSNorm
  -------------- --------------------- --------------------------
  是否减去均值   是                    否
  是否计算方差   是                    否，使用均方根
  可学习参数     通常有缩放和偏置      常见实现主要使用缩放参数
  常见用途       经典 Transformer 等   许多现代 LLM

不要仅凭模型名称推断归一化方式，具体要看模型配置和实现。

## 4.14 一个 Transformer Block 如何工作

将前面的模块组合起来，一个常见 Pre-Norm Decoder Block 可以简化表示为：

\[ x'=x+Attention(Norm_1(x)) \]

\[ y=x'+FFN(Norm_2(x')) \]

如果是因果语言模型，Attention 内部还需要 Causal Mask。

``` text
输入 x
  |
  v
Norm
  |
  v
Causal Self-Attention
  |
  v
与输入做 Residual Add
  |
  v
Norm
  |
  v
FFN / MLP
  |
  v
与前一结果做 Residual Add
  |
  v
输出 y
```

实际架构可能使用 RMSNorm、不同的残差顺序、GQA、RoPE、SwiGLU 或其他变体。

## 4.15 PyTorch 实验：实现简化版 Causal Self-Attention

本节使用 PyTorch
实现一个教学版本，帮助理解张量形状和计算步骤。它不是生产级实现，不包含
FlashAttention、KV Cache、高性能 Kernel 或复杂的数值优化。

### 实验一：Scaled Dot-Product Attention

``` python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, causal=False):
    """
    q: [B, H, S, D]
    k: [B, H, S, D]
    v: [B, H, S, D]
    """
    d_k = q.size(-1)

    # Q 与 K 转置后的最后两个维度做矩阵乘法
    scores = torch.matmul(q, k.transpose(-2, -1))

    # 缩放
    scores = scores / math.sqrt(d_k)

    if causal:
        seq_len = q.size(-2)

        # 上三角为未来位置，禁止访问
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool),
            diagonal=1
        )

        scores = scores.masked_fill(mask, float("-inf"))

    # 对 Key 维度做 Softmax
    weights = F.softmax(scores, dim=-1)

    # 权重乘 Value
    output = torch.matmul(weights, v)

    return output, weights


B, H, S, D = 2, 4, 8, 16

q = torch.randn(B, H, S, D)
k = torch.randn(B, H, S, D)
v = torch.randn(B, H, S, D)

output, weights = scaled_dot_product_attention(
    q, k, v, causal=True
)

print("Q:", q.shape)
print("Attention weights:", weights.shape)
print("Output:", output.shape)
```

预期形状：

``` text
Q: torch.Size([2, 4, 8, 16])
Attention weights: torch.Size([2, 4, 8, 8])
Output: torch.Size([2, 4, 8, 16])
```

逐步理解：

1.  `q`、`k`、`v` 分别代表 Query、Key、Value。
2.  `k.transpose(-2, -1)` 将 Key 最后两个维度交换。
3.  `matmul` 得到每个 Query 对所有 Key 的分数。
4.  除以 `sqrt(d_k)`，防止点积随维度增大而过大。
5.  `masked_fill` 将未来位置设为负无穷。
6.  `softmax` 将分数转换成注意力权重。
7.  权重与 V 相乘，得到上下文表示。

### 实验二：检查 Causal Mask

``` python
import torch

seq_len = 5

mask = torch.triu(
    torch.ones(seq_len, seq_len, dtype=torch.bool),
    diagonal=1
)

print(mask.int())
```

输出中的 1 表示禁止访问的未来位置，0 表示允许访问的位置。

### 实验三：实现简化版 Transformer Block

``` python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SimpleCausalSelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()

        assert hidden_size % num_heads == 0

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        # x: [B, S, hidden_size]
        B, S, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.view(B, S, 3, self.num_heads, self.head_dim)

        # [3, B, H, S, D]
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        mask = torch.triu(
            torch.ones(S, S, device=x.device, dtype=torch.bool),
            diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v)

        # [B, H, S, D] -> [B, S, H, D]
        out = out.transpose(1, 2).contiguous()

        # 合并 Head
        out = out.view(B, S, C)

        return self.out_proj(out)


class SimpleFFN(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, intermediate_size):
        super().__init__()

        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = SimpleCausalSelfAttention(hidden_size, num_heads)

        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = SimpleFFN(hidden_size, intermediate_size)

    def forward(self, x):
        # Pre-Norm + Attention + Residual
        x = x + self.attn(self.norm1(x))

        # Pre-Norm + FFN + Residual
        x = x + self.ffn(self.norm2(x))

        return x


if __name__ == "__main__":
    batch_size = 2
    seq_len = 16
    hidden_size = 128
    num_heads = 4
    intermediate_size = 512

    x = torch.randn(batch_size, seq_len, hidden_size)

    block = TransformerBlock(
        hidden_size=hidden_size,
        num_heads=num_heads,
        intermediate_size=intermediate_size
    )

    y = block(x)

    print("Input:", x.shape)
    print("Output:", y.shape)
```

预期输出：

``` text
Input: torch.Size([2, 16, 128])
Output: torch.Size([2, 16, 128])
```

### 实验代码的限制

这个教学实现有意保持简单：

-   使用普通 `nn.Linear` 分别计算 QKV 投影。
-   使用显式 Attention 矩阵和 Causal Mask。
-   没有实现 RoPE。
-   没有实现 GQA / MQA。
-   没有实现 KV Cache。
-   没有使用 FlashAttention 或其他融合 Kernel。
-   使用 LayerNorm 和 GELU，不代表所有现代 LLM 的结构。

真实推理引擎会使用更高效的 Attention
Kernel、内存布局和缓存管理。教学代码的目的是帮助你理解计算，不是用于生产部署。

## 4.16 从 Transformer 计算映射到 vLLM

现在把模型结构与推理引擎联系起来。

### 4.16.1 Prefill 阶段

用户输入 Prompt 后，模型需要处理整个输入序列：

``` text
Prompt Token IDs
      |
      v
Embedding
      |
      v
Transformer Layer 1
      |
      v
Transformer Layer 2
      |
      v
       ...
      |
      v
Transformer Layer N
      |
      +--> 计算每层的 K 和 V
      |
      v
Prompt 最后位置的 Logits
      |
      v
选择第一个生成 Token
```

Prefill 阶段会对 Prompt 中的多个 Token 执行模型计算，并产生后续 Decode
可复用的 KV Cache。

### 4.16.2 Decode 阶段

生成第一个新 Token 后，下一轮只需要处理新增 Token，并读取之前保存的历史
K/V：

``` text
历史 KV Cache
      |
      +----------------------+
      |                      |
新 Token                   每层 Attention
      |                      |
      v                      |
生成 Q / K / V               |
      |                      |
      +--> 新 K/V 写入 Cache |
      |                      |
      +--> Q 与历史 K 做 Attention
                             |
                             v
                          FFN
                             |
                             v
                          Logits
                             |
                             v
                       下一个 Token
```

如果没有 KV Cache，模型可能需要反复计算历史 Token 的 Key 和
Value，产生大量重复工作。

### 4.16.3 为什么 vLLM 需要理解模型结构

vLLM 需要知道：

-   模型有多少层。
-   Hidden Size 是多少。
-   Query Heads 和 KV Heads 数量是多少。
-   Head Dimension 是多少。
-   使用何种数据类型。
-   Attention 的布局与计算方式。
-   模型是否使用 RoPE、GQA 或其他变体。

这些信息决定 KV Cache 的形状和容量，也影响 Attention Kernel
的选择与执行方式。

## 4.17 本章总结

1.  Tokenizer 将文本转换为 Token ID；Embedding 将 Token ID 映射成向量。
2.  Transformer 通过多层 Attention 和 FFN 计算上下文表示。
3.  Decoder-only Transformer 是许多自回归 LLM 的常见架构。
4.  位置机制帮助模型理解 Token 顺序，RoPE 常用于旋转 Q 和 K。
5.  Self-Attention 的核心是 Q、K、V 的投影、点积、缩放、Softmax
    和加权求和。
6.  Causal Mask 保证当前位置不能访问未来 Token。
7.  Multi-Head Attention 让模型在多个子空间中学习注意力关系。
8.  MHA、MQA、GQA 的关键差别之一是 KV Heads 数量，这直接影响 KV Cache
    规模。
9.  FFN 对每个 Token 的表示做非线性变换。
10. Residual Connection 和 Norm 是 Transformer Block 的重要组成部分。
11. 最后隐藏状态经过 LM Head 产生 Logits，再由采样策略选择下一个 Token。
12. Prefill 处理 Prompt，Decode 逐步生成 Token 并复用 KV Cache。

## 4.18 课后练习

### 基础题

1.  Token ID 与 Embedding 有什么区别？
2.  为什么 Transformer 需要位置编码？
3.  Encoder-only、Encoder-Decoder 和 Decoder-only 有什么区别？
4.  Q、K、V 分别表示什么？
5.  Scaled Dot-Product Attention 的完整公式是什么？
6.  为什么需要除以 (`\sqrt{d_k}`{=tex})？
7.  Causal Mask 为什么要屏蔽未来位置？
8.  Multi-Head Attention 为什么要拆分多个 Head？
9.  FFN 与 Attention 的作用有什么不同？
10. Residual Connection 和 LayerNorm 分别解决什么问题？

### 进阶题

1.  如果隐藏维度为 4096、Query Heads 为 32，每个 Head 的维度是多少？
2.  如果模型层数、序列长度和数据类型不变，KV Heads 从 32 降到 8，KV
    Cache 理论容量会如何变化？
3.  为什么 Decode 阶段可以只计算新增 Token 的 Q/K/V？
4.  为什么没有 KV Cache 时，自回归生成会有大量重复计算？
5.  RoPE 为什么主要作用在 Q 和 K 上？
6.  为什么 GQA 可以减少 KV Cache 的存储和读取量？
7.  为什么 Attention 的教学实现会显式生成一个 (S`\times `{=tex}S)
    分数矩阵？这对长上下文有什么影响？

### 动手题

1.  修改 Embedding 的词表大小和隐藏维度，观察输出 Tensor 形状。
2.  修改 Attention 的 Batch、Head、Sequence Length 和 Head
    Dimension，记录 Q/K/V 与输出形状。
3.  打印 Causal Mask，确认未来位置被屏蔽。
4.  将 `num_heads` 从 4 改成 8，观察 Head Dimension 的变化。
5.  将 FFN 中的 GELU 改成 ReLU，比较代码结构。
6.  尝试把教学版 TransformerBlock 移到 CUDA（如果有
    GPU），检查输出设备和形状。

## 4.19 本章验收标准

-   [ ] 能解释 Tokenizer、Token ID 和 Embedding。
-   [ ] 能画出 Decoder-only Transformer 的整体结构。
-   [ ] 能解释 RoPE 的基本思想。
-   [ ] 能写出 Scaled Dot-Product Attention 公式。
-   [ ] 能解释 Causal Mask 的作用。
-   [ ] 能推导 Multi-Head Attention 的主要张量形状。
-   [ ] 能区分 MHA、MQA 和 GQA。
-   [ ] 能解释 FFN、Residual Connection 和 Norm。
-   [ ] 能解释 Logits 与 Token Sampling 的关系。
-   [ ] 能说明 Prefill 和 Decode 的计算差异。
-   [ ] 能运行简化版 Causal Self-Attention 和 Transformer Block。

完成这些内容后，就具备进入下一章 Attention 深入学习的基础。

## 4.20 下一章预告：Attention 深入分析

下一章会从"知道 Attention 是什么"进入"理解 Attention 为什么这样实现"：

-   Attention 的计算复杂度。
-   Prefill 阶段的 Attention 矩阵。
-   Decode 阶段的 Attention 计算。
-   KV Cache 的读写过程。
-   MHA、MQA、GQA 的内存访问差异。
-   FlashAttention 的核心思想。
-   Tiling、分块计算与 IO 优化。
-   Attention Kernel 的性能瓶颈。
-   Attention 与 vLLM 源码模块的联系。

本章回答"Transformer 由哪些模块组成"；下一章重点回答"Attention
如何高效计算"。

------------------------------------------------------------------------

## 延伸阅读

-   Attention Is All You Need：<https://arxiv.org/abs/1706.03762>
-   RoFormer: Enhanced Transformer with Rotary Position
    Embedding：<https://arxiv.org/abs/2104.09864>
-   GQA: Training Generalized Multi-Query Transformer Models from
    Multi-Head Checkpoints：<https://arxiv.org/abs/2305.13245>
-   PyTorch Transformer
    文档：<https://pytorch.org/docs/stable/nn.html#transformer-layers>
-   PyTorch Scaled Dot Product
    Attention：<https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>

> 注：本文给出的是便于学习的通用 Transformer 模型。实际 LLM
> 的归一化方式、位置编码、Attention
> 结构、MLP、权重共享和算子实现可能不同。分析具体模型时，应以模型配置、论文和源码为准。
