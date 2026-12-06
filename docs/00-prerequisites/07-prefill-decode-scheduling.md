# 第 7 章：Prefill、Decode 与推理调度

> 本章目标：把 Transformer、Attention 和 KV Cache 放回完整的 LLM
> 推理运行时，理解请求如何进入系统、如何被批处理、如何在 Prefill 与
> Decode 阶段执行，以及推理引擎如何在吞吐、延迟和显存利用率之间做权衡。

## 7.1 学习目标

完成本章后，你应当能够：

1.  描述一次 LLM 请求从进入服务到生成结束的完整生命周期。
2.  区分 Prefill、Decode、Iteration 和 Batch。
3.  解释静态 Batch 的局限，以及 Continuous Batching 的基本思想。
4.  理解 Scheduler 在推理引擎中的职责和约束。
5.  解释 Chunked Prefill 为什么有用，以及它带来的权衡。
6.  定义 TTFT、TPOT、Throughput、Latency 和尾延迟等指标。
7.  理解请求排队、KV Cache 容量与 GPU 执行之间的关系。
8.  通过 Python 模拟一个简化的 Continuous Batching Scheduler。
9.  结合 Linux 内核调度和资源管理经验，分析 AI 推理运行时。

------------------------------------------------------------------------

## 7.2 一次 LLM 请求的完整生命周期

从服务视角看，一次请求通常经历：

``` text
Client
  |
  v
API Server 接收请求
  |
  v
Tokenizer / 输入预处理
  |
  v
请求进入等待队列
  |
  v
Scheduler 选择待执行请求
  |
  v
KV Cache 资源准备
  |
  v
Prefill：处理 Prompt
  |
  v
Decode：逐步生成 Token
  |
  v
停止条件检查
  |
  v
释放或回收请求资源
  |
  v
返回最终结果
```

真实系统中还可能有模型路由、权限检查、限流、优先级队列、结构化输出约束、LoRA
适配器选择、Speculative Decoding 和多 GPU 执行等环节。

本章先聚焦推理运行时最核心的三件事：

-   何时让哪些请求进入 GPU 执行。
-   如何组织 Prefill 和 Decode 的执行。
-   如何在 KV Cache 和计算资源有限时维持系统稳定。

------------------------------------------------------------------------

## 7.3 Prefill 与 Decode：两种不同的工作负载

### 7.3.1 Prefill

Prefill 处理请求输入的 Prompt。

假设 Prompt 长度为 (S)，模型需要对 Prompt Token
执行前向计算。每层生成对应的 K/V，并写入 KV Cache。

从 Attention 角度看，Prefill 通常处理多个 Query Token：

\[ Q:\[B,H,S,d_h\] \]

\[ K,V:\[B,H,S,d_h\] \]

因果 Attention 的计算规模与序列长度平方相关。Prefill
通常具有较大的矩阵运算，适合利用 GPU 并行计算能力。

### 7.3.2 Decode

Prefill 完成后，模型根据当前上下文预测下一个
Token。之后每一步通常只为每个活跃请求处理一个新 Token。

单步 Decode 的 Query 形状近似为：

\[ Q:\[B,H,1,d_h\] \]

历史 K/V 从 KV Cache 中读取。每生成一个 Token，通常需要追加新的
K/V，并继续下一轮计算。

### 7.3.3 为什么要区分两个阶段

  --------------------------------------------------------------------------------
  特征                    Prefill                          Decode
  ----------------------- -------------------------------- -----------------------
  输入                    Prompt 中多个 Token              每请求通常一个新 Token

  Attention               多 Query 对序列 K/V              单 Query 对历史 K/V

  主要计算形态            较大的矩阵计算                   小 Query、长 KV

  典型瓶颈                计算吞吐、长序列处理、临时显存   KV 读取带宽、Kernel
                                                           开销、批处理效率

  用户体验影响            主要影响首 Token 等待            主要影响后续 Token
                                                           生成速度
  --------------------------------------------------------------------------------

这只是常见趋势，并非绝对规律。模型结构、硬件、Batch、上下文长度、Kernel
和并行配置都会改变瓶颈。

------------------------------------------------------------------------

## 7.4 推理服务中的时间指标

性能优化必须先明确指标，否则容易出现"吞吐提高了，但用户感觉更慢"的情况。

### 7.4.1 Request Latency

请求总延迟：

\[
T\_{`\text{request}`{=tex}}=t\_{`\text{finish}`{=tex}}-t\_{`\text{arrival}`{=tex}}
\]

它包含排队、输入处理、Prefill、Decode 和输出传输等时间。

### 7.4.2 TTFT：Time To First Token

从请求到达到服务端返回第一个输出 Token 的时间：

\[ TTFT=t\_{`\text{first token}`{=tex}}-t\_{`\text{arrival}`{=tex}} \]

TTFT 通常受到排队、Prompt 长度、Prefill 执行和首 Token 采样等因素影响。

### 7.4.3 TPOT：Time Per Output Token

TPOT 常用于衡量生成阶段每个输出 Token
的平均耗时。具体统计定义在不同基准工具中可能略有差异。

一个常见近似定义：

\[ TPOT=`\frac{t_{\text{finish}}-t_{\text{first token}}}`{=tex}
{N\_{`\text{output}`{=tex}}-1} \]

当输出 Token 数小于等于 1 时，这个公式不适用，需要在指标实现中单独处理。

### 7.4.4 ITL：Inter-Token Latency

ITL 表示相邻输出 Token 之间的时间间隔。相比平均 TPOT，ITL
分布可以更直观地体现生成是否稳定、是否出现明显卡顿。

### 7.4.5 Throughput

吞吐量可以按不同口径统计：

-   Request Throughput：每秒完成请求数。
-   Output Token Throughput：每秒生成 Token 数。
-   Total Token Throughput：每秒处理的输入与输出 Token 总数。

报告性能时必须说明统计口径，不能只写"吞吐量提升 30%"。

### 7.4.6 P50、P95、P99

平均延迟无法描述所有用户的体验。

-   P50：一半请求的延迟不超过该值。
-   P95：95% 请求的延迟不超过该值。
-   P99：99% 请求的延迟不超过该值。

高并发系统中，尾延迟可能受到排队、长 Prompt、长
Decode、资源竞争和请求长度分布影响。

------------------------------------------------------------------------

## 7.5 Static Batching：静态批处理

最简单的 GPU 批处理方式，是收集固定数量的请求组成 Batch，一起执行。

例如 Batch Size=4：

``` text
Batch:
+---------+---------+---------+---------+
| Req A   | Req B   | Req C   | Req D   |
+---------+---------+---------+---------+
```

Batch 可以提高 GPU 并行度，减少逐请求执行带来的资源利用率问题。

但自回归生成中，每个请求的 Prompt 和输出长度通常不同。

### 7.5.1 Padding 浪费

假设同一个 Batch 的 Prompt 长度分别为：

-   A：128 Token
-   B：256 Token
-   C：512 Token
-   D：2048 Token

如果使用固定长度的张量，较短请求可能需要 Padding 到 2048 Token。

``` text
A: [有效 Token................][Padding........]
B: [有效 Token................][Padding........]
C: [有效 Token................][Padding........]
D: [有效 Token................................]
```

Padding
位置可能带来无效计算或额外内存开销，具体取决于实现是否能够跳过这些位置。

### 7.5.2 Decode 阶段的 Batch 不齐步

即使 Prompt 长度相同，输出长度也可能不同。

例如：

``` text
Step 1: A B C D
Step 2: A B C D
Step 3: A B C
Step 4: A C
Step 5: C
```

如果必须等整个 Batch 中最慢的请求完成，已经结束的请求就会占着 Batch
位置，降低资源利用率。

这类问题常被称为 Batch 内部的等待或负载不均衡。

------------------------------------------------------------------------

## 7.6 Continuous Batching：连续批处理

Continuous Batching 的核心思想是：Batch
不必在所有请求全部完成后才整体结束。调度器可以在迭代边界动态移除已完成请求，并加入新请求。

示意：

``` text
Iteration 1: A B C D
Iteration 2: A B C D
Iteration 3: A B C E
Iteration 4: A C E F
Iteration 5: C E F G
```

其中：

-   B 在某一步完成并退出。
-   E 在后续迭代进入。
-   D 完成后，F 可以加入。
-   Batch 成员随迭代动态变化。

### 7.6.1 为什么有收益

Continuous Batching 可以：

-   减少等待长请求完成后才能接纳新请求的情况。
-   让空出的执行位置被新请求利用。
-   改善动态请求长度下的 GPU 利用率。
-   提高单位时间处理的 Token 数或请求数。

但它不是"无限制地把请求塞进 GPU"。每轮迭代仍然受 KV Cache 容量、GPU
计算能力、显存带宽和延迟目标约束。

### 7.6.2 Iteration-Level Scheduling

在传统静态批处理里，调度粒度可能接近整个请求或完整生成任务。

在 Iteration-Level Scheduling
中，调度器可以在每次模型执行迭代前重新决定本轮参与执行的请求集合。

对 Decode 来说，一次迭代通常意味着每个活跃请求向前生成一个
Token；但实际调度也可能同时包含 Prefill Token 或 Chunked Prefill 工作。

### 7.6.3 Continuous Batching 不等于 Continuous Execution

它不是说 GPU Kernel 永远不停止，也不是所有请求在任意指令位置都可以插入。

通常是在合适的迭代或调度边界更新 Batch，再准备下一轮模型执行。正在执行的
GPU Kernel 仍按其执行语义运行。

------------------------------------------------------------------------

## 7.7 Scheduler：推理引擎的资源协调者

Scheduler 的核心职责，是在系统资源约束下选择下一轮执行的请求和 Token
工作量。

常见输入信息包括：

-   等待队列中的请求。
-   当前活跃请求。
-   每个请求的 Prompt 和已生成 Token 数。
-   请求是否完成或被取消。
-   KV Cache 可用 Block 数量。
-   每个请求预计需要的 KV 容量。
-   最大 Batch Token 数等执行约束。
-   请求优先级、超时或服务等级要求。

输出可能包括：

-   本轮执行哪些请求。
-   每个请求执行多少 Prompt Token 或 Decode Token。
-   哪些请求需要分配 KV Blocks。
-   哪些请求完成后释放资源。
-   需要准备的输入张量和 Block 映射元数据。

### 7.7.1 Scheduler 的典型决策

``` text
新请求到达
   |
   v
加入等待队列
   |
   v
Scheduler 检查当前运行状态
   |
   +---- 有可执行 Decode 请求？
   |         |
   |         v
   |      选择 Decode 工作
   |
   +---- 有待 Prefill 请求？
             |
             v
        检查 Token/显存预算
             |
             v
        选择全部或部分 Prompt
   |
   v
准备 KV Block 和模型输入
   |
   v
提交本轮 GPU 执行
   |
   v
更新请求状态和资源信息
```

具体调度策略因引擎和版本而异。不能把这张示意图当作某个 vLLM
版本的精确源码调用顺序。

### 7.7.2 Scheduler 不只是 FIFO 队列

FIFO 是一种简单排队策略，但生产推理系统还要考虑：

-   请求长度差异。
-   KV Cache 是否足够。
-   Prefill 与 Decode 的竞争。
-   最大等待时间。
-   优先级和公平性。
-   长请求是否阻塞短请求。
-   服务端的吞吐和延迟目标。

简单 FIFO 可能导致 Head-of-Line
Blocking：队首的长任务占据资源，后面的短任务即使很快就能完成，也要等待。

但复杂调度也有代价，例如频繁重排、状态维护和公平性问题。

------------------------------------------------------------------------

## 7.8 Chunked Prefill：把长 Prompt 分块处理

假设一个请求的 Prompt 长度为 8192 Token，而系统本轮允许处理的 Prefill
Token 预算较小。

如果必须一次性执行完整 Prompt，可能占用大量计算资源，并让已有 Decode
请求等待较长时间。

Chunked Prefill 将 Prompt 切成多个 Chunk：

``` text
Prompt: 8192 Tokens

Chunk 0: Tokens 0~1023
Chunk 1: Tokens 1024~2047
Chunk 2: Tokens 2048~3071
...
Chunk 7: Tokens 7168~8191
```

调度器可以把部分 Prompt 工作安排到不同迭代中执行。

### 7.8.1 为什么要分块

主要动机是控制单轮 Prefill 工作量，减少长 Prompt 对 Decode
迭代的长时间占用。

它可以帮助：

-   限制单轮处理的 Prompt Token 数。
-   让 Prefill 和 Decode 工作更灵活地交错。
-   改善某些负载下的尾延迟。
-   避免单个超长 Prompt 一次性占用过多执行预算。

### 7.8.2 Chunked Prefill 的权衡

分块并非没有代价：

-   需要维护 Prompt 处理进度。
-   需要正确管理跨 Chunk 的 Attention 和 KV Cache。
-   可能增加调度和输入准备开销。
-   分块过小可能增加 Kernel Launch 或调度开销。
-   Prefill 被切分后，单请求完成 Prefill 的时间可能变长。
-   需要结合 Decode 延迟目标和系统吞吐选择 Chunk 大小。

### 7.8.3 因果 Attention 与 Chunk

Chunked Prefill 不能把每个 Chunk 当作彼此独立的 Prompt。

后续 Chunk 的 Token 仍然需要访问之前 Chunk 已经计算出的历史
K/V。系统必须保证逻辑位置、Causal Mask、位置编码和 KV Cache
写入位置正确。

------------------------------------------------------------------------

## 7.9 Prefill 与 Decode 的资源竞争

Prefill 和 Decode 的计算特征不同，因此混合调度存在权衡。

### 7.9.1 Prefill 可能影响 Decode

长 Prompt Prefill 可能占据较多 GPU 计算资源，使 Decode
请求等待，增加相邻输出 Token 的间隔。

### 7.9.2 Decode 也会影响 Prefill

大量活跃 Decode 请求会持续读取 KV
Cache、执行小规模计算，并占用显存带宽和执行资源。新到达的 Prefill
可能需要等待可用执行预算。

### 7.9.3 调度目标存在冲突

  ---------------------------------------------------------------------------------
  目标                    可能偏好的策略           潜在代价
  ----------------------- ------------------------ --------------------------------
  高吞吐                  尽量提高 Batch 和 GPU    单请求等待可能增加
                          利用率                   

  低 TTFT                 优先处理新请求的 Prefill 活跃 Decode 可能变慢

  低 TPOT/ITL             控制 Prefill 对 Decode   新请求可能排队更久
                          的干扰                   

  公平性                  限制单请求长期占用资源   总吞吐可能下降

  高显存利用率            尽量分配可用 KV Blocks   资源余量变小，突发请求更难接纳
  ---------------------------------------------------------------------------------

不存在对所有负载都最优的单一策略。调度需要结合业务目标和请求分布评估。

------------------------------------------------------------------------

## 7.10 KV Cache 容量如何约束调度

GPU 显存不仅要容纳模型权重，还要容纳 KV
Cache、激活、临时张量和运行时工作区。

一个粗略的显存预算：

\[ M\_{`\text{GPU}`{=tex}}= M\_{`\text{weights}`{=tex}}+
M\_{`\text{KV}`{=tex}}+ M\_{`\text{activations}`{=tex}}+
M\_{`\text{workspace}`{=tex}}+ M\_{`\text{runtime}`{=tex}} \]

具体项目之间可能有复用或生命周期重叠，不能把这个公式当作精确分配账本。

当 KV Cache Blocks 不足时，调度器可能无法接纳新的 Prefill
请求，或无法继续扩展已有请求的上下文。

因此 Scheduler 必须关注 KV Cache 资源，而不仅仅是 Batch Size。

### 7.10.1 请求接纳

请求到达时，系统需要评估：

-   Prompt 需要多少 KV Blocks。
-   Decode 预计还会增长多少。
-   当前空闲 Block 是否足够。
-   是否允许超额接纳并在后续等待。
-   是否有可回收的缓存 Block。
-   是否存在优先级或超时约束。

如果只看当前 Prompt 长度而忽略后续 Decode 增长，系统可能在运行中遇到 KV
Cache 压力。

### 7.10.2 最大并发请求数不是固定常数

最大并发数会受到以下因素影响：

-   模型权重大小。
-   GPU 显存容量。
-   KV Head 数和数据类型。
-   上下文长度分布。
-   输出长度分布。
-   Block Size 和可用 KV Block 数。
-   Batch Token 限制。
-   Prefill/Decode 混合比例。

因此，"某 GPU
能跑多少并发"必须附带模型、上下文、输出长度、数据类型和服务目标等条件。

------------------------------------------------------------------------

## 7.11 Python 实验：简化 Continuous Batching Scheduler

下面用 Python
模拟一个非常简化的迭代级调度器。它只演示请求加入、每轮执行一个 Decode
Token、完成请求退出和新请求进入，不模拟真实 GPU 计算，也不实现 KV Block
分配。

### 7.11.1 定义请求

``` python
from dataclasses import dataclass

@dataclass
class Request:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    generated_tokens: int = 0

    @property
    def finished(self):
        return self.generated_tokens >= self.output_tokens
```

### 7.11.2 简化调度器

``` python
class ContinuousBatchingSimulator:
    def __init__(self, max_active_requests):
        self.max_active_requests = max_active_requests
        self.waiting = []
        self.active = []
        self.iteration = 0

    def submit(self, request):
        self.waiting.append(request)

    def admit_requests(self):
        while (
            self.waiting
            and len(self.active) < self.max_active_requests
        ):
            req = self.waiting.pop(0)
            self.active.append(req)

    def step(self):
        self.iteration += 1
        self.admit_requests()

        executed = []
        for req in list(self.active):
            req.generated_tokens += 1
            executed.append(req.request_id)

        self.active = [
            req for req in self.active if not req.finished
        ]

        # 本轮结束后再次接纳请求，供下一轮执行
        self.admit_requests()

        return executed

    def has_work(self):
        return bool(self.waiting or self.active)
```

### 7.11.3 运行模拟

``` python
sim = ContinuousBatchingSimulator(max_active_requests=3)

sim.submit(Request("A", prompt_tokens=128, output_tokens=3))
sim.submit(Request("B", prompt_tokens=512, output_tokens=5))
sim.submit(Request("C", prompt_tokens=64, output_tokens=2))
sim.submit(Request("D", prompt_tokens=256, output_tokens=4))
sim.submit(Request("E", prompt_tokens=128, output_tokens=3))

while sim.has_work():
    executed = sim.step()
    print(
        f"Iteration {sim.iteration}: "
        f"executed={executed}, "
        f"active={[r.request_id for r in sim.active]}, "
        f"waiting={[r.request_id for r in sim.waiting]}"
    )
```

观察：

-   活跃请求达到上限后，新请求进入等待队列。
-   某个请求完成后，会退出活跃集合。
-   后续请求可以进入空出的执行位置。
-   每一轮的 Batch 成员可能变化。

### 7.11.4 模型的局限

这个模拟器刻意简化了很多真实问题：

-   没有执行 Prefill。
-   没有区分 Prompt Token 和 Decode Token 的计算成本。
-   没有 KV Cache Block 分配。
-   没有 GPU 计算时间模型。
-   没有请求优先级、公平性和取消。
-   没有 Chunked Prefill。
-   没有 CUDA 异步执行和多 GPU。

它用于理解调度思想，不代表 vLLM 的实际 Scheduler 算法。

------------------------------------------------------------------------

## 7.12 实验：计算服务指标

给定一次请求：

-   到达时间：0 ms
-   首 Token 返回：850 ms
-   请求完成：2050 ms
-   输出 Token 数：25

则：

\[ TTFT=850-0=850`\text{ ms}`{=tex} \]

若采用前述 TPOT 近似定义：

\[ TPOT=`\frac{2050-850}{25-1}`{=tex}=50`\text{ ms}`{=tex} \]

平均输出 Token 速率近似为：

\[ R=`\frac{1000}{50}`{=tex}=20`\text{ Tokens/s}`{=tex} \]

注意，这只是一个请求的近似计算。真实基准需要明确是否把首 Token、最后
Token、网络传输和排队时间纳入统计。

练习：假设 100 个请求的 TTFT 分别不同，请计算 P50、P95 和 P99。可以使用
Python：

``` python
import numpy as np

ttft_ms = np.array([
    120, 130, 150, 160, 180,
    200, 220, 250, 300, 900
])

for p in [50, 95, 99]:
    print(f"P{p}:", np.percentile(ttft_ms, p), "ms")
```

小样本的分位数估计不稳定。真实性能测试应使用足够多的请求，并记录负载生成方式和测量区间。

------------------------------------------------------------------------

## 7.13 从 Linux 内核调度迁移到 LLM Scheduler

Linux 内核开发经验可以帮助你理解推理调度，但二者调度对象和执行粒度不同。

### 7.13.1 可建立的概念联系

  Linux 系统概念           LLM 推理运行时中的相近问题
  ------------------------ ---------------------------------------
  Runnable Task            等待执行的请求或 Token 工作
  Run Queue                等待请求队列
  CPU Time Slice           单轮迭代或 Token 工作预算（概念类比）
  Task Completion          请求完成或达到停止条件
  Memory Pressure          KV Cache Block 不足
  Page/Object Allocation   KV Block 分配
  Fairness                 请求间服务公平性
  Priority Scheduling      请求优先级或服务等级
  NUMA Locality            设备拓扑与数据放置的局部性问题

### 7.13.2 关键区别

1.  Linux CPU Scheduler 调度的是 CPU Task/Thread；LLM Scheduler
    通常决定本轮执行哪些请求及其 Token 工作。
2.  GPU Kernel 执行不是普通 CPU 线程时间片调度的简单延伸。
3.  一次请求可能跨越多轮 GPU 执行，且在轮次之间持有 KV Cache 等资源。
4.  推理调度同时受计算预算和 KV Cache 容量约束。
5.  请求的"执行成本"并不相同：Prompt
    长度、上下文长度、输出长度和模型结构都会影响成本。
6.  GPU 操作异步执行，资源释放需要考虑设备端尚未完成的访问。

### 7.13.3 值得研究的系统问题

对于有内核和系统经验的工程师，以下方向值得进一步研究：

-   Scheduler 与 KV Block Allocator 的协同。
-   Prefill/Decode 资源隔离或动态配额。
-   长短请求混合时的公平性。
-   基于 TTFT/TPOT 目标的调度策略。
-   KV Cache 压力下的请求接纳控制。
-   Chunked Prefill 的 Chunk Size 自适应。
-   异步 GPU 执行下的安全资源回收。
-   多 GPU 拓扑和通信成本感知的调度。

这些方向需要通过可重复的负载测试证明收益，而不能只凭调度逻辑看起来更复杂就认为更好。

------------------------------------------------------------------------

## 7.14 如何设计一次可信的推理性能实验

性能测试容易受到模型、数据集、请求分布、并发和硬件状态影响。建议固定实验条件。

### 7.14.1 记录环境

至少记录：

-   GPU 型号和数量。
-   GPU 显存容量。
-   CPU、内存和 NUMA 配置。
-   驱动、CUDA、框架和推理引擎版本。
-   模型名称、模型配置和权重精度。
-   Tensor Parallel 等并行配置。
-   KV Cache Dtype 和 Block Size。
-   最大上下文长度和调度相关配置。

### 7.14.2 控制工作负载

至少区分：

-   短 Prompt / 短输出。
-   长 Prompt / 短输出。
-   短 Prompt / 长输出。
-   长 Prompt / 长输出。
-   不同并发水平。
-   不同请求到达速率。

不要只用一个固定 Prompt 测出一个数字，就推断系统整体性能。

### 7.14.3 记录指标

建议至少记录：

  指标                   用途
  ---------------------- -------------------
  TTFT P50/P95/P99       首 Token 等待体验
  TPOT P50/P95/P99       生成速度
  Request Throughput     请求完成能力
  Output Tokens/s        生成吞吐
  GPU Utilization        GPU 使用情况
  GPU Memory Usage       显存占用
  KV Cache Usage         KV Block 使用情况
  Queue Time             排队时间
  Request Failure Rate   过载和稳定性

### 7.14.4 公平比较

比较两个配置时，尽量保持：

-   相同模型与权重精度。
-   相同硬件和软件环境。
-   相同请求集或可复现的请求分布。
-   相同并发和到达速率。
-   相同测量时长与 Warmup 方式。
-   多轮运行并报告分布。

如果一个配置使用更大的显存预算或不同的请求分布，必须明确说明。

------------------------------------------------------------------------

## 7.15 本章总结

1.  LLM 请求通常经历接收、排队、资源准备、Prefill、Decode 和释放等阶段。
2.  Prefill 处理 Prompt 中多个 Token，Decode 通常逐步生成 Token。
3.  TTFT 衡量首 Token 等待，TPOT/ITL 描述生成阶段速度，Throughput
    描述单位时间处理能力。
4.  静态 Batch 会受到 Padding、输出长度差异和 Batch 内等待影响。
5.  Continuous Batching
    在迭代边界动态加入和移除请求，提高动态负载下的资源利用率。
6.  Scheduler 需要同时考虑请求队列、执行预算和 KV Cache 容量。
7.  Chunked Prefill 将长 Prompt 分块，帮助控制单轮 Prefill
    工作量，但会引入调度和状态管理开销。
8.  Prefill 与 Decode 会争用 GPU 计算和内存带宽，调度需要在
    TTFT、TPOT、吞吐和公平性之间权衡。
9.  最大并发数不是固定常数，取决于模型、上下文、输出长度、KV Cache
    和服务目标。
10. Linux
    调度和内存管理经验可以迁移到推理运行时分析，但调度对象、执行粒度和异步语义并不相同。

------------------------------------------------------------------------

## 7.16 课后练习

### 练习一：请求生命周期

画出一次 LLM 请求从 API 到完成的时序图，标出 Scheduler、Prefill、KV
Cache、Decode 和资源释放的位置。

### 练习二：指标计算

一个请求在 600 ms 返回首 Token，1800 ms 完成，共输出 25 Token。计算
TTFT、TPOT 和近似输出 Token 速率，并说明公式适用条件。

### 练习三：静态 Batch 与 Continuous Batching

给定 4 个请求，输出长度分别为 2、4、8、12 Token。画出静态 Batch 和
Continuous Batching 的执行时间线，比较空闲位置和请求完成时机。

### 练习四：Chunked Prefill

一个 Prompt 长度为 8192 Token，分别使用 Chunk
Size=512、1024、2048。分析每种配置的 Chunk 数量、调度次数趋势，以及对
Decode 延迟和 Prefill 完成时间可能产生的影响。

### 练习五：Scheduler 设计

设计一个简化 Scheduler，输入包括等待请求、活跃请求、KV Block
空闲数和本轮 Token
Budget。写出接纳请求和选择本轮工作量的伪代码，并说明如何避免长请求长期阻塞短请求。

### 练习六：性能实验方案

设计一个对比实验，比较两种调度配置。写清模型、硬件、请求长度分布、并发、到达速率、TTFT/TPOT
分位数、吞吐和显存指标。

------------------------------------------------------------------------

## 7.17 本章验收标准

-   [ ] 能画出完整请求生命周期。
-   [ ] 能区分 Prefill、Decode 和调度迭代。
-   [ ] 能解释静态 Batch 的 Padding 与长度不齐问题。
-   [ ] 能解释 Continuous Batching 的动态加入和移除。
-   [ ] 能说明 Scheduler 的输入、决策和输出。
-   [ ] 能解释 Chunked Prefill 的动机与代价。
-   [ ] 能计算 TTFT 和 TPOT。
-   [ ] 能区分 Request Throughput 和 Token Throughput。
-   [ ] 能解释 KV Cache 容量对请求接纳的约束。
-   [ ] 能运行简化调度器模拟并说明其局限。
-   [ ] 能设计可复现的推理性能测试。

------------------------------------------------------------------------

## 7.18 七章学习路线回顾

至此，vLLM 入门前置知识的七章内容已经形成一条完整主线：

  --------------------------------------------------------------------------
  章节                    核心问题                   对推理引擎的意义
  ----------------------- -------------------------- -----------------------
  01 Python 与 PyTorch    如何表达和执行模型计算？   阅读模型与运行时代码

  02 Tensor 张量计算      数据如何组织和计算？       理解
                                                     Shape、Stride、Layout

  03 GPU 基础架构         GPU                        理解 Kernel 与性能瓶颈
                          如何执行计算和访问内存？   

  04 Transformer 原理     LLM 模型如何工作？         理解模型前向结构

  05 Attention 深入分析   Attention 如何高效执行？   理解 Attention Kernel

  06 KV Cache 与          如何保存和管理历史 K/V？   理解显存资源管理
  PagedAttention                                     

  07 Prefill、Decode      如何组织请求和 GPU 执行？  理解推理运行时
  与调度                                             
  --------------------------------------------------------------------------

## 7.19 下一阶段：从基础知识进入 vLLM 源码

完成这七章后，建议不要继续无限扩展基础知识，而是开始阅读真实推理引擎源码，并通过实验验证理解。

推荐路线：

1.  固定 vLLM 的 Git Commit 和运行环境。
2.  从 OpenAI-compatible API 或离线推理入口追踪请求。
3.  阅读 Engine、Scheduler 和 Model Runner 的调用关系。
4.  追踪 KV Cache 配置、显存预算和 Block 初始化。
5.  追踪 Prefill 与 Decode 的输入准备过程。
6.  追踪 Attention Backend 和 KV Cache Kernel。
7.  运行基准测试，记录 TTFT、TPOT、吞吐和显存使用。
8.  选择一个具体问题进行小规模代码修改和性能验证。

**建议的第一个源码研究问题：**

> 一个请求从进入 vLLM 到第一次执行 Prefill，经过了哪些模块？Scheduler
> 如何决定本轮执行它？KV Cache Block
> 在什么时候分配？模型执行完成后，哪些状态被更新？

把这条调用链画清楚，你就从"知道 vLLM 的概念"进入"能够分析 vLLM
运行时"的阶段。
