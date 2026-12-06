# 第 6 章：KV Cache 原理与 PagedAttention

> 本章目标：理解 LLM Decode 为什么需要 KV Cache、KV Cache 如何占用 GPU
> 显存，以及推理引擎如何通过分块管理缓解连续显存分配带来的浪费。重点建立从
> Transformer Attention 到 vLLM PagedAttention、KV Cache Manager
> 的完整认知。

## 6.1 学习目标

完成本章后，你应当能够：

1.  解释自回归生成为什么会重复使用历史 Token 的 Key 和 Value。
2.  推导 KV Cache 的 Shape、单 Token 容量和单请求容量。
3.  解释连续 KV Cache 管理在动态请求场景中的问题。
4.  理解 Paging、Block、Block Table 和逻辑 Token 位置之间的映射。
5.  说明 PagedAttention 如何访问非连续物理 KV Blocks。
6.  理解 KV Block 的分配、释放、复用和引用计数等管理问题。
7.  区分 KV Cache、Prefix Caching、Swap、Offload 和 KV Cache
    Quantization。
8.  将操作系统虚拟内存、页表、物理页和内存碎片知识迁移到推理运行时。
9.  通过 Python 模拟一个简化的 Block Allocator。

------------------------------------------------------------------------

## 6.2 为什么需要 KV Cache

LLM 通常采用自回归生成（Autoregressive
Generation）：模型每次根据已有上下文预测下一个 Token，然后把新 Token
加入上下文，继续下一轮计算。

假设输入 Prompt 是：

``` text
今天天气很好
```

模型生成过程可以抽象为：

``` text
Prompt
  |
  v
Prefill：处理整个 Prompt
  |
  v
得到下一个 Token 的概率分布
  |
  v
采样得到 Token A
  |
  v
Decode：根据 Prompt + Token A 预测 Token B
  |
  v
Decode：根据 Prompt + Token A + Token B 预测 Token C
  |
  v
...
```

每个 Transformer Layer 的 Attention 都需要使用历史 Token 对应的 Key 和
Value。

### 6.2.1 不使用 KV Cache 会发生什么

假设已经有长度为 S 的上下文，需要生成第 S+1 个 Token。

如果不缓存历史
K/V，那么新一轮计算时，模型需要重新对整个上下文执行前向计算，重新生成历史
Token 的 K/V。

生成下一个 Token 后，下一轮又会重复这项工作。

这会造成大量重复计算。

### 6.2.2 使用 KV Cache

在 Prefill 阶段，模型处理整个 Prompt，并为每层计算 K、V：

\[ K^{(l)}=X^{(l)}W_K\^{(l)} \]

\[ V^{(l)}=X^{(l)}W_V\^{(l)} \]

其中 (l) 表示 Transformer Layer。

这些 K/V 被保存到 KV Cache。

在后续 Decode 阶段，只需要计算新 Token 对应的 Query、Key 和 Value：

\[ q\_{new},k\_{new},v\_{new} \]

将新的 K/V 追加到 Cache，再使用新 Query 查询历史 K/V：

\[
o\_{new}=`\operatorname{Attention}`{=tex}(q\_{new},K\_{`\text{cache}`{=tex}},V\_{`\text{cache}`{=tex}})
\]

因此，历史 Token 的 K/V 不必每一步都重新计算。

**注意：KV Cache 缓存的是每层 Attention 的 Key 和
Value，不是模型最终输出，也不是整个 Transformer 中间状态的完整快照。**

------------------------------------------------------------------------

## 6.3 KV Cache 的数据结构与 Shape

设：

-   (L)：Transformer Layer 数。
-   (B)：请求 Batch Size。
-   (S)：上下文长度。
-   (H\_{kv})：KV Head 数量。
-   (d_h)：每个 Head 的维度。
-   (b)：每个 KV 元素占用的字节数。

逻辑上，每层 K/V 可以表示为：

\[
K,V`\in`{=tex}`\mathbb{R}`{=tex}\^{B`\times `{=tex}H\_{kv}`\times `{=tex}S`\times `{=tex}d_h}
\]

实际框架可能采用不同布局，例如：

-   `[B, S, H_kv, D]`
-   `[B, H_kv, S, D]`
-   将 K/V 合并存储
-   按 Block 组织的分页布局

不能假设所有模型和 Kernel 使用相同的物理布局。

### 6.3.1 为什么要缓存每一层的 K/V

Transformer 是多层结构。每层的隐藏状态不同，因此每层计算出的 K/V
也不同。

所以 KV Cache 不是只有一组 K/V，而是每个 Layer 都需要保存对应的 K/V。

对于一个请求，Cache 总体容量约为：

\[
M=2`\times `{=tex}L`\times `{=tex}H\_{kv}`\times `{=tex}S`\times `{=tex}d_h`\times `{=tex}b
\]

其中 2 表示 Key 和 Value。

### 6.3.2 单 Token KV Cache 容量

每增加一个 Token，所有 Layer 都要增加对应的 K/V：

\[
M\_{`\text{token}`{=tex}}=2`\times `{=tex}L`\times `{=tex}H\_{kv}`\times `{=tex}d_h`\times `{=tex}b
\]

例如：

-   Layer 数：32
-   KV Heads：8
-   Head Dimension：128
-   数据类型：FP16，每个元素 2 Bytes

则：

\[ M\_{`\text{token}`{=tex}}
=2`\times32`{=tex}`\times8`{=tex}`\times128`{=tex}`\times2`{=tex}
=131072`\text{ Bytes}`{=tex} \]

也就是：

\[ 128`\text{ KiB/Token}`{=tex} \]

若上下文长度为 8192：

\[ 128`\text{ KiB}`{=tex}`\times8192`{=tex}=1`\text{ GiB}`{=tex} \]

这只是一个请求的理论 KV 数据量，不包含 Block
元数据、对齐、临时空间、模型权重、激活和 CUDA 工作区等显存开销。

### 6.3.3 不同 KV Head 数的影响

假设其他参数不变：

    KV Heads   单 Token KV Cache   8192 Token
  ---------- ------------------- ------------
          32             512 KiB        4 GiB
           8             128 KiB        1 GiB
           4              64 KiB      512 MiB
           1              16 KiB      128 MiB

可以看出，KV Head 数量直接影响 Cache 容量。这也是 GQA、MQA 能够降低 KV
Cache 需求的重要原因。

------------------------------------------------------------------------

## 6.4 连续 KV Cache 管理的问题

最直观的实现方式，是给每个请求分配一段连续显存，随着生成 Token
增加不断扩展。

例如：

``` text
Request A: [KV KV KV KV KV]
Request B: [KV KV KV]
Request C: [KV KV KV KV]
```

如果提前知道每个请求最终需要多少
Token，理论上可以一次性分配足够空间。但实际在线推理中，通常无法准确知道请求最终生成长度。

### 6.4.1 请求长度动态变化

例如：

-   请求 A 可能生成 20 Token。
-   请求 B 可能生成 200 Token。
-   请求 C 可能生成 2000 Token。

生成长度受到模型输出、停止条件、用户限制等因素影响。

如果一开始为所有请求按最大长度预留空间，会浪费大量显存。

如果只按当前长度分配，后续扩容又可能需要寻找更大的连续空间、复制旧数据或重新分配。

### 6.4.2 外部碎片

假设显存中可用于 KV Cache 的区域如下：

``` text
+---------+---------+---------+---------+---------+
| Req A   | Free    | Req B   | Free    | Req C   |
+---------+---------+---------+---------+---------+
```

虽然总空闲空间可能足够，但空闲区域分散，未必存在足够大的连续区间。

这就是连续内存分配可能遇到的外部碎片问题。

### 6.4.3 内部浪费

如果按最大长度预留空间：

``` text
Request A:
+-------------------------------+
| Used KV | Unused Reserved     |
+-------------------------------+
```

请求实际只生成了很少 Token，但预留的空间不能及时用于其他请求。

这可以视为预留容量造成的内部浪费。

### 6.4.4 动态扩容的代价

当连续区域不够时，可能需要：

1.  申请更大的连续区域。
2.  将已有 KV 数据复制到新区域。
3.  更新请求持有的 Cache 地址。
4.  释放旧区域。

这会引入额外显存分配、复制和同步成本。对于高并发在线推理，这类开销会影响吞吐和尾延迟。

------------------------------------------------------------------------

## 6.5 PagedAttention：把 KV Cache 划分为 Block

vLLM 的 PagedAttention 思路借鉴了分页内存管理：不要求一个请求的全部 KV
Cache 在物理显存中连续存放，而是把 KV Cache 切分为固定 Token 容量的
Block。

假设每个 Block 可以存放 4 个 Token：

``` text
逻辑 Token 序列：

Token:  0  1  2  3 | 4  5  6  7 | 8  9 ...
Block:       0     |      1     |    2
```

物理显存中的 Block 可以分散：

``` text
GPU KV Block Pool:

Physical Block 0: Request A 的 Token 0~3
Physical Block 1: Request B 的 Token 0~3
Physical Block 2: Request A 的 Token 4~7
Physical Block 3: Free
Physical Block 4: Request A 的 Token 8~11
Physical Block 5: Request B 的 Token 4~7
```

Request A 的逻辑 Block 顺序是：

``` text
Logical Block 0 -> Physical Block 0
Logical Block 1 -> Physical Block 2
Logical Block 2 -> Physical Block 4
```

这些物理 Block 不需要相邻。

### 6.5.1 Block 的基本概念

-   **Logical Block**：请求视角下的逻辑块，表示 Token
    序列中的一段连续范围。
-   **Physical Block**：KV Cache Pool 中实际分配的物理块。
-   **Block Size**：一个 Block 能存储多少 Token。
-   **Block Table**：记录逻辑 Block 到物理 Block 的映射关系。

Block Table 是逻辑连续与物理分散之间的关键。

### 6.5.2 逻辑位置如何映射到物理 Block

设：

-   Block Size 为 (K)。
-   Token 的逻辑位置为 (t)。

则：

\[
`\text{logical block index}`{=tex}=`\left`{=tex}`\lfloor`{=tex}`\frac{t}{K}`{=tex}`\right`{=tex}`\rfloor`{=tex}
\]

\[ `\text{offset within block}`{=tex}=t`\bmod `{=tex}K \]

通过请求的 Block Table 查到物理 Block：

\[ p=`\text{BlockTable}`{=tex}\[ `\lfloor `{=tex}t/K`\rfloor`{=tex}\] \]

于是逻辑 Token 位置 t 对应：

\[
(`\text{physical block}`{=tex}=p, `\text{offset}`{=tex}=t`\bmod `{=tex}K)
\]

例如 Block Size=4：

    Token 位置   Logical Block   Block 内 Offset
  ------------ --------------- -----------------
             0               0                 0
             1               0                 1
             2               0                 2
             3               0                 3
             4               1                 0
             5               1                 1
             8               2                 0

如果 Block Table 是 `[7, 2, 9]`，那么：

-   Token 0～3 位于 Physical Block 7。
-   Token 4～7 位于 Physical Block 2。
-   Token 8～11 位于 Physical Block 9。

### 6.5.3 为什么可以减少碎片

请求只需要按 Block Size
为单位申请物理块，而不需要申请一段覆盖整个上下文的连续空间。

请求增长时：

-   当前 Block 未满，可以继续使用。
-   当前 Block 已满，再申请一个新的物理 Block。
-   新 Block 可以来自 Pool 中任意可用位置。

因此，系统不需要为每个请求预留最大上下文长度的连续区域，也不必为了扩容搬迁整个请求的
KV 数据。

PagedAttention 并不意味着完全没有浪费。最后一个 Block
可能未填满，会有少量内部碎片；Block 元数据和管理本身也有开销。

------------------------------------------------------------------------

## 6.6 Block Size 如何影响内存利用率

假设 Block Size=16 Token，一个请求最终长度为 35 Token：

\[
N\_{`\text{blocks}`{=tex}}=`\left`{=tex}`\lceil`{=tex}`\frac{35}{16}`{=tex}`\right`{=tex}`\rceil=3`{=tex}
\]

分配容量为：

\[ 3`\times16`{=tex}=48`\text{ Token}`{=tex} \]

未使用位置：

\[ 48-35=13`\text{ Token}`{=tex} \]

如果 Block Size=4：

\[ N\_{`\text{blocks}`{=tex}}=`\lceil35`{=tex}/4`\rceil=9`{=tex} \]

分配容量为 36 Token，只浪费 1 个 Token 的位置。

但 Block 越小，也会增加：

-   Block Table 项数量。
-   分配和释放管理次数。
-   Kernel 处理 Block 映射的工作。
-   元数据和调度管理成本。

Block Size 是内存利用率、管理开销和 Kernel
执行效率之间的折中。实际系统中的可选值和约束由实现版本、模型形状和
Kernel 后端决定。

------------------------------------------------------------------------

## 6.7 KV Cache 的分配、释放与生命周期

推理引擎需要维护 KV Block Pool。一个简化的请求生命周期：

``` text
请求到达
   |
   v
计算所需的初始 KV Blocks
   |
   v
从空闲池分配 Blocks
   |
   v
Prefill：写入 Prompt 的 K/V
   |
   v
Decode：按需追加新 Token 的 K/V
   |
   +---- 当前 Block 未满
   |        |
   |        v
   |     继续写入
   |
   +---- 当前 Block 已满
            |
            v
       申请新 Block
            |
            v
       更新 Block Table
   |
   v
请求完成或取消
   |
   v
释放请求持有的 Blocks
   |
   v
Blocks 回到可用池或进入缓存复用管理
```

### 6.7.1 空闲 Block Pool

最简单的管理方式是维护一个 Free List：

``` text
Free Blocks:
[3, 5, 8, 11, 14, ...]
```

分配时取出一个或多个 Block；释放时将 Block 放回空闲池。

真实实现会根据并发、设备执行顺序、缓存复用和并行策略采用更复杂的数据结构与同步机制。

### 6.7.2 Block Table

每个请求都需要某种映射元数据，记录其逻辑 Block 对应哪个物理 Block。

例如：

``` text
Request A:
Logical 0 -> Physical 7
Logical 1 -> Physical 2
Logical 2 -> Physical 9

Request B:
Logical 0 -> Physical 4
Logical 1 -> Physical 1
```

Kernel 在读取历史 KV 时，需要根据逻辑位置和 Block Table
找到物理存储位置。

### 6.7.3 请求结束时释放

请求结束后，它不再需要独占持有对应 KV Blocks。系统可以回收这些
Block，供其他请求使用。

但如果某个 Block
被多个请求共享，就不能简单地在其中一个请求结束时立即释放。系统需要引用计数或等价的所有权管理机制。

------------------------------------------------------------------------

## 6.8 Prefix Caching：相同前缀的 KV 复用

很多应用的 Prompt 具有公共前缀。

例如：

``` text
请求 A:
系统提示词 + 用户问题 A

请求 B:
系统提示词 + 用户问题 B

请求 C:
系统提示词 + 用户问题 C
```

如果系统提示词完全相同，那么对应前缀的计算结果可能被复用。

Prefix Caching 的基本目标是：对匹配的 Token 前缀复用已有 KV
Cache，避免重复执行这段前缀的 Prefill。

### 6.8.1 Prefix Cache 的基本机制

可以将已计算的前缀 Block 组织成可查找的缓存结构：

``` text
Token Prefix
     |
     v
Prefix Hash / Lookup
     |
     v
找到匹配的 KV Blocks
     |
     v
新请求引用这些 Blocks
     |
     v
只计算尚未缓存的后续 Prompt
```

实际系统必须保证前缀匹配语义正确。模型、LoRA、位置编码配置、Token
ID、相关模型参数和其他影响 K/V
的条件都可能影响缓存是否可复用。不能仅仅因为两段文本看起来相同，就认定其
KV 可以安全共享。

### 6.8.2 为什么需要引用计数

假设请求 A 和请求 B 共用一段前缀 Block：

``` text
Request A ----+
              +---- Shared Physical Block
Request B ----+
```

如果 A 完成，不能直接释放 Shared Block，因为 B 仍然在使用。

可使用引用计数：

``` text
Block 17: ref_count = 2

A 结束：
ref_count = 1

B 结束：
ref_count = 0
Block 17 可以回收
```

真实实现还需要考虑并发更新、缓存淘汰和执行中的 GPU 操作。

### 6.8.3 Prefix Caching 与普通 KV Cache 的区别

  项目       普通 KV Cache              Prefix Caching
  ---------- -------------------------- ----------------------------
  主要目标   避免 Decode 重算历史 K/V   避免相同前缀重复 Prefill
  复用范围   同一请求的历史 Token       多个请求之间的相同前缀
  生命周期   通常随请求推进             可能跨请求保留
  管理重点   分配、追加、释放           匹配、共享、引用计数、淘汰

Prefix Caching 并不是另一种 Attention 算法，而是 KV Cache
的跨请求复用策略。

------------------------------------------------------------------------

## 6.9 KV Cache 的回收与淘汰

GPU 显存有限。请求不断到达、完成和取消，KV Cache
管理器需要确保有足够空间接纳新请求。

可能涉及：

-   请求结束后释放 KV Blocks。
-   取消请求时回收资源。
-   Prefix Cache 保留与淘汰。
-   共享 Block 的引用计数。
-   内存压力下的缓存回收。
-   多 GPU 或并行执行下的资源一致性。

### 6.9.1 释放与淘汰不是一回事

**释放（Free）**：某个请求不再持有 Block，且没有其他引用，Block
可以回到可分配状态。

**淘汰（Eviction）**：缓存系统主动移除仍被缓存保留的条目，以腾出空间。淘汰策略可能考虑最近使用时间、访问频率、缓存价值等因素。

一个 Block
只有在没有有效引用、没有未完成设备操作依赖它时，才可以安全地重新分配。

### 6.9.2 为什么不能只看 CPU 侧引用

GPU Kernel 通常是异步执行的。CPU 侧发出 Kernel 后，GPU 可能仍在读取某些
KV Blocks。

因此，CPU 认为某个请求结束，并不必然意味着 GPU
已经完成对其内存的访问。实际运行时需要正确处理 Stream
顺序、事件或其他同步与生命周期机制，避免过早复用仍在使用的显存。

这是系统级资源管理与 GPU 异步执行交叉的关键问题。

------------------------------------------------------------------------

## 6.10 KV Cache 与 Swap、Offload、Quantization

这些技术都可能降低 GPU 显存压力，但机制不同。

### KV Cache Offload

将部分 KV Cache 放到 CPU 内存或其他存储层级，需要时再传回
GPU。它可以扩大可管理的上下文或请求规模，但会引入 PCIe/NVLink
传输、同步和调度开销。

### KV Cache Swap

在资源压力下，将某些请求的 KV 数据暂时移出 GPU，之后再恢复。Swap
的具体策略和支持能力取决于推理引擎版本与实现。

### KV Cache Quantization

使用更低位宽表示
K/V，降低容量和带宽需求，但需要考虑量化尺度、精度损失、Kernel
支持和额外计算。

### 对比

  方法             主要节省                     主要代价
  ---------------- ---------------------------- -----------------------
  Paged KV         减少连续分配约束和预留浪费   Block 映射与管理开销
  Prefix Caching   减少重复 Prefill 计算        匹配、共享和缓存管理
  Offload/Swap     减少 GPU 常驻 KV             数据传输与恢复延迟
  Quantization     降低 KV 存储和读取字节数     精度与量化/反量化开销

它们可以在系统设计中组合使用，但不能相互替代。

------------------------------------------------------------------------

## 6.11 Python 实验：模拟 Paged KV Block Allocator

下面实现一个教学用简化模型。它只模拟 Block 的分配、映射和释放，不是真实
GPU KV Cache，也不包含多线程并发、Prefix Cache、CUDA Stream 和 Kernel
访问。

### 6.11.1 Block Pool

``` python
class BlockPool:
    def __init__(self, num_blocks):
        self.free_blocks = list(range(num_blocks))
        self.allocated = set()

    def allocate(self):
        if not self.free_blocks:
            raise RuntimeError("KV Block Pool exhausted")

        block_id = self.free_blocks.pop()
        self.allocated.add(block_id)
        return block_id

    def free(self, block_id):
        if block_id not in self.allocated:
            raise ValueError(f"Block {block_id} is not allocated")

        self.allocated.remove(block_id)
        self.free_blocks.append(block_id)

    def status(self):
        return {
            "free": len(self.free_blocks),
            "allocated": len(self.allocated),
        }
```

### 6.11.2 请求级 Block Table

``` python
class RequestKV:
    def __init__(self, request_id, block_size, pool):
        self.request_id = request_id
        self.block_size = block_size
        self.pool = pool
        self.block_table = []
        self.num_tokens = 0

    def append_token(self):
        offset = self.num_tokens % self.block_size

        # 当前逻辑 Block 已满，需要分配新的物理 Block
        if offset == 0:
            physical_block = self.pool.allocate()
            self.block_table.append(physical_block)

        self.num_tokens += 1

    def locate_token(self, token_position):
        if token_position < 0 or token_position >= self.num_tokens:
            raise IndexError("Token position out of range")

        logical_block = token_position // self.block_size
        offset = token_position % self.block_size
        physical_block = self.block_table[logical_block]

        return physical_block, offset

    def release(self):
        for physical_block in self.block_table:
            self.pool.free(physical_block)

        self.block_table.clear()
        self.num_tokens = 0
```

### 6.11.3 运行实验

``` python
pool = BlockPool(num_blocks=10)

req_a = RequestKV("A", block_size=4, pool=pool)
req_b = RequestKV("B", block_size=4, pool=pool)

for _ in range(10):
    req_a.append_token()

for _ in range(6):
    req_b.append_token()

print("A table:", req_a.block_table)
print("B table:", req_b.block_table)
print("Pool:", pool.status())

for pos in [0, 3, 4, 8, 9]:
    print("A token", pos, "->", req_a.locate_token(pos))

req_a.release()
print("After releasing A:", pool.status())

req_b.release()
print("After releasing B:", pool.status())
```

观察：

-   每个请求的逻辑 Block 顺序由自己的 Block Table 决定。
-   两个请求的物理 Block 可以交错分布。
-   Token 位置通过整除和取模转换为逻辑 Block 与 Offset。
-   请求释放后，Block 回到 Pool。
-   实际系统还需要处理共享 Block、并发、异步 GPU 访问和错误恢复。

### 6.11.4 练习：观察 Block Size

把 Block Size 改成 2、4、8、16，分别测试请求长度为 3、9、17、35 的情况。

记录：

-   分配的 Block 数量。
-   总容量。
-   未使用 Token Slot 数量。
-   Block Table 长度。

计算内部浪费比例：

\[ R\_{`\text{waste}`{=tex}}=
`\frac{\text{allocated slots}-\text{used slots}}`{=tex}
{`\text{allocated slots}`{=tex}} \]

思考：Block Size
变小时，内部浪费通常如何变化？管理元数据和映射工作又会如何变化？

------------------------------------------------------------------------

## 6.12 从 Linux 内存管理理解 PagedAttention

这是本章与 Linux 内核知识迁移最重要的部分。

### 6.12.1 虚拟地址与物理页的思想

操作系统虚拟内存通常将进程看到的虚拟地址空间划分为
Page，再通过页表映射到物理页框。

逻辑地址空间可以连续，而实际物理页框不必连续：

``` text
进程虚拟页：
Virtual Page 0 -> Physical Frame 12
Virtual Page 1 -> Physical Frame 3
Virtual Page 2 -> Physical Frame 27
```

PagedAttention 的 Block Table 在概念上具有相似性：

``` text
请求逻辑 KV Block：
Logical Block 0 -> Physical KV Block 12
Logical Block 1 -> Physical KV Block 3
Logical Block 2 -> Physical KV Block 27
```

二者都把逻辑连续空间与物理分散存储解耦。

### 6.12.2 相似点

  操作系统虚拟内存   推理引擎 KV 管理
  ------------------ --------------------------
  虚拟页             逻辑 KV Block
  物理页框           物理 KV Block
  页表               Block Table 或映射元数据
  页框分配器         KV Block Pool
  页回收             KV Block 回收
  共享映射           Prefix KV Block 共享

这种类比有助于理解为什么不需要为每个请求分配一大段连续物理显存。

### 6.12.3 关键区别

PagedAttention 不是完整的 CPU 虚拟内存系统，也不能直接等同于 Linux
页表机制：

1.  GPU Kernel 通常通过显式 Block Table 或专用元数据访问 KV
    Block，不是让 GPU MMU 自动完成普通进程虚拟内存分页。
2.  KV Block 的单位通常按 Token 和模型布局定义，不等于 CPU 系统页大小。
3.  KV Block Pool 管理的是推理运行时的数据缓存，不是通用进程地址空间。
4.  PagedAttention 的目标是高效访问 Attention 的 K/V
    数据，而不是提供进程隔离、缺页异常和完整虚拟内存语义。
5.  GPU 上的物理布局和 Kernel 访问约束由具体实现决定。

### 6.12.4 Linux 内核开发者可以深入研究什么

你可以把已有经验用于研究：

-   固定大小对象池与 Free List。
-   内存碎片与分配粒度。
-   引用计数与共享资源生命周期。
-   并发分配与回收。
-   延迟释放和异步执行安全性。
-   NUMA/设备拓扑感知的资源分配思想。
-   内存压力下的缓存淘汰策略。

其中最有价值的研究切入点，不是简单地把 Linux Buddy Allocator 搬到
GPU，而是分析 KV Block
分配、复用、映射和回收如何影响推理吞吐、尾延迟和显存利用率。

------------------------------------------------------------------------

## 6.13 阅读 vLLM 源码时的检查清单

不同 vLLM 版本的模块路径、类名和实现细节会变化。建议先固定一个 Git
Commit，再从运行时调用链追踪，而不是只按目录名猜测功能。

阅读时重点确认：

1.  KV Cache 的物理 Shape 和 Dtype 是什么？
2.  Block Size 在哪里确定？
3.  GPU 可用于 KV Cache 的显存预算如何计算？
4.  KV Block Pool 如何初始化？
5.  空闲 Block 如何分配和回收？
6.  每个请求的 Block Table 如何维护？
7.  Prefill 时如何将 K/V 写入 Block？
8.  Decode 时 Kernel 如何根据 Block Table 读取 K/V？
9.  请求结束、取消或异常时如何释放 Block？
10. Prefix Caching 如何识别可复用前缀？
11. 共享 Block 如何管理引用关系？
12. 多 GPU、Pipeline Parallel 或 Tensor Parallel 下 KV 数据如何分布？

建议按以下顺序阅读：

``` text
Engine / Executor 启动
       |
       v
KV Cache 配置与显存预算
       |
       v
KV Cache Tensor / Block Pool 初始化
       |
       v
Scheduler 为请求管理 Block
       |
       v
Model Runner 准备 Attention 输入
       |
       v
Attention Backend / Kernel 读取和写入 KV
       |
       v
请求完成后的 Block 回收
```

阅读源码时，特别注意区分：

-   Python 层的请求和 Block 管理逻辑。
-   C++/CUDA 层的底层算子与数据访问。
-   Scheduler 的调度决策。
-   KV Cache Manager 的资源生命周期管理。

不要把这些职责全部归结为一个名为 Cache Manager 的类。

------------------------------------------------------------------------

## 6.14 本章总结

1.  KV Cache 保存每层历史 Token 的 Key 和 Value，避免 Decode
    阶段重复计算历史 K/V。
2.  KV Cache 容量与层数、KV Head 数、Head
    Dimension、上下文长度和数据类型有关。
3.  连续分配在动态请求长度下可能造成预留浪费、外部碎片和扩容搬迁成本。
4.  PagedAttention 将请求的逻辑 KV 序列划分为固定大小 Block。
5.  Block Table 将逻辑 Block 映射到物理 KV Block，使物理存储不必连续。
6.  Block Pool 管理空闲 Block 的分配和回收。
7.  Prefix Caching 可以让不同请求复用相同前缀的
    KV，但需要正确匹配和生命周期管理。
8.  共享 Block 需要引用关系管理；GPU
    异步执行还要求避免过早复用仍在使用的数据。
9.  Offload、Swap、Quantization 和 Paged KV 是不同的显存优化手段。
10. PagedAttention
    与操作系统分页有概念上的相似性，但不是完整的虚拟内存系统。

------------------------------------------------------------------------

## 6.15 课后练习

### 练习一：KV Cache 容量计算

模型参数：

-   Layer = 40
-   KV Heads = 8
-   Head Dimension = 128
-   Dtype = BF16
-   Context Length = 16384

计算：

1.  每 Token 的 KV Cache 字节数。
2.  单请求总 KV Cache 容量。
3.  如果 KV Heads 改为 4，容量变化多少？
4.  如果数据类型从 BF16 改为
    FP8，理论容量如何变化？实际实现还要考虑哪些额外因素？

### 练习二：Block 映射

Block Size=16，某请求的 Block Table 为：

``` text
[12, 5, 31, 8]
```

计算 Token 位置 0、15、16、29、48、63 对应的物理 Block 和 Block 内
Offset。

### 练习三：碎片分析

一个请求长度为 35 Token。分别使用 Block Size=4、8、16，计算：

-   分配 Block 数。
-   总 Slot 数。
-   未使用 Slot 数。
-   内部浪费比例。

### 练习四：Prefix Caching

两个请求共享相同前缀，但后续内容不同。设计一个简单的 Block
引用计数流程，说明：

-   新请求如何引用共享 Block。
-   一个请求结束时为什么不能直接释放共享 Block。
-   最后一个引用释放后如何回收。
-   哪些模型配置变化可能导致前缀 KV 不再可复用？

### 练习五：源码阅读

固定一个 vLLM Git Commit，沿 KV Cache 初始化、Block 分配、Attention
访问和请求结束回收四条路径追踪源码。记录关键类、函数、数据结构和调用关系，并为每个结论标注源码文件与行号。

------------------------------------------------------------------------

## 6.16 本章验收标准

-   [ ] 能解释 KV Cache 为什么存在。
-   [ ] 能推导单 Token 和单请求 KV Cache 容量。
-   [ ] 能说明连续分配在动态请求中的问题。
-   [ ] 能解释 Logical Block、Physical Block 和 Block Table。
-   [ ] 能把 Token 位置映射到物理 Block 和 Offset。
-   [ ] 能运行简化 Block Allocator 实验。
-   [ ] 能解释 Block Size 对浪费和管理开销的影响。
-   [ ] 能说明 Prefix Caching 和引用计数。
-   [ ] 能区分 Paged KV、Offload、Swap 和 Quantization。
-   [ ] 能讲清 PagedAttention 与 Linux 虚拟内存的相似点和区别。

------------------------------------------------------------------------

## 6.17 下一章预告：Prefill、Decode 与推理调度

下一章将把 Attention 和 KV Cache 放回完整推理流程，重点学习：

-   Prefill 与 Decode 的端到端执行过程。
-   Continuous Batching 的基本思想。
-   为什么静态 Batch 会浪费 GPU 资源。
-   Scheduler 如何选择待执行请求。
-   Chunked Prefill 的动机与权衡。
-   TTFT、TPOT、Throughput 和尾延迟等指标。
-   请求到达、排队、执行和完成的时间线。
-   推理引擎如何在吞吐、延迟和显存利用率之间做权衡。
