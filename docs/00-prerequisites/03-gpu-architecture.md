# 第 3 章：GPU 基础架构

> vLLM 入门前置知识------AI 大模型推理基础 \| 03 / 07\
> 难度：入门到进阶 \| 建议学习时间：2～3 天\
> 前置知识：Python 与 PyTorch、Tensor 张量计算

## 3.1 本章目标

完成本章后，你应该能够：

1.  解释 CPU 与 GPU 的设计目标差异。
2.  理解 SM、CUDA Core、Tensor Core 的基本职责。
3.  说清 CUDA Thread、Warp、Block、Grid 的组织关系。
4.  理解 Register、Shared Memory、Cache、Global Memory 的层次。
5.  解释显存容量、带宽和延迟对 LLM 推理的影响。
6.  理解 CPU-GPU 数据传输、DMA、PCIe、NVLink、CUDA Stream 和同步。
7.  初步判断计算受限（compute-bound）与内存受限（memory-bound）。
8.  使用 `nvidia-smi` 和 PyTorch 检查设备、执行计算并观察显存。

本章不要求编写 CUDA Kernel，但要建立足以阅读 CUDA
代码和推理引擎执行路径的硬件模型。

## 3.2 为什么学习 vLLM 必须理解 GPU

一次 LLM 推理并不是 Python 函数直接在显卡上运行。大致路径如下：

``` text
用户 Prompt
    |
    v
Python API / 服务层
    |
    v
模型执行框架（PyTorch 等）
    |
    v
CPU 侧运行时与 CUDA Runtime / Driver
    |
    v
Kernel Launch
    |
    v
GPU 调度执行
    |
    +--> SM / CUDA Core / Tensor Core
    |
    +--> Register / Shared Memory / Cache
    |
    +--> GPU Global Memory（显存）
    |
    v
输出 Tensor / Logits
```

框架会把高层张量操作映射为底层算子和 Kernel，再由运行时提交给 GPU
执行。推理性能因此受到多种因素影响：

-   计算能力：每秒能完成多少运算。
-   显存容量：能否容纳模型权重、KV Cache 和工作区。
-   显存带宽：数据读写速度。
-   Kernel 启动开销：大量小算子可能产生额外开销。
-   CPU-GPU 传输：主机内存与显存之间搬运数据的成本。
-   并行效率：线程数量、资源占用、访存模式和分支发散。

## 3.3 CPU 与 GPU：不同的设计目标

### 3.3.1 CPU

CPU 面向通用计算和复杂控制流，典型特点是：

-   核心数量相对较少，但单核能力强。
-   有多级缓存。
-   具有分支预测、乱序执行等复杂机制。
-   擅长串行依赖、复杂逻辑、系统调用和任务调度。

例如 Linux
内核中的锁管理、链表操作、调度决策和设备管理，都包含复杂控制逻辑，适合
CPU 执行。

### 3.3.2 GPU

GPU 更强调大规模并行吞吐量：

-   有大量并行执行资源。
-   通过大量可运行线程隐藏访存延迟。
-   擅长规则、可并行的数据计算。
-   对矩阵乘法、卷积和向量运算有很高吞吐能力。

矩阵乘法：

\[
C\_{M`\times `{=tex}N}=A\_{M`\times `{=tex}K}`\times `{=tex}B\_{K`\times `{=tex}N}
\]

其中每个输出元素：

\[ C\_{i,j}=`\sum`{=tex}*{k=0}\^{K-1} A*{i,k}B\_{k,j} \]

多个输出元素可以并行计算，因此矩阵乘法非常适合 GPU。

  维度       CPU                        GPU
  ---------- -------------------------- ----------------------
  设计重心   低延迟、复杂控制           高吞吐、大规模并行
  执行资源   较少而复杂的核心           大量并行执行资源
  擅长任务   分支、系统逻辑、串行依赖   矩阵、向量、批量计算
  延迟隐藏   缓存、乱序执行等           大量线程并发
  常见角色   API、调度、数据准备        模型算子、张量计算

这不是绝对边界。现代 CPU 也支持 SIMD 和多核并行，现代 GPU
也能执行复杂控制流。核心区别是设计重心：CPU
偏向尽快完成单个复杂任务，GPU 偏向并行完成大量数据任务。

## 3.4 GPU 的基本硬件结构

以 NVIDIA GPU 为例，可以使用下面的概念图理解：

``` text
NVIDIA GPU
|
+-- SM 0
|   +-- Warp 调度与执行控制
|   +-- CUDA Core
|   +-- Tensor Core（依型号支持）
|   +-- Register File
|   +-- Shared Memory / L1 Cache
|
+-- SM 1
|   +-- 类似的执行与存储资源
|
+-- ...
|
+-- L2 Cache
+-- Global Memory（显存）
```

这只是概念模型。SM 内部资源、缓存组织、执行单元数量和指令能力都会随 GPU
架构及型号变化。

### 3.4.1 SM（Streaming Multiprocessor）

SM 是 NVIDIA GPU 中重要的执行资源组织单元。线程块被分配到 SM 上执行。SM
内部包含执行单元、寄存器、共享内存以及线程调度相关硬件。

### 3.4.2 CUDA Core

CUDA Core 是 NVIDIA 对 GPU
通用算术执行单元的一种产品术语，参与执行线程中的算术和逻辑指令。不能简单把
CUDA Core 数量等同于 CPU 核心数量，也不能只看核心数量判断模型性能。

### 3.4.3 Tensor Core

Tensor Core
是面向矩阵乘加等运算的专用硬件单元。它针对特定数据类型和矩阵形状提供高吞吐量。不同架构支持的数据类型、精度模式和指令能力并不相同。

LLM 的线性层和 Attention 矩阵运算可能使用 Tensor Core。能否使用取决于
GPU 架构、数据类型、矩阵形状、Kernel 实现和软件栈。

## 3.5 CUDA 编程模型：Thread、Warp、Block、Grid

### 3.5.1 Thread

Thread 是 CUDA 编程模型中的基本执行实体。一个 Kernel
可以启动大量线程，每个线程处理一部分数据。例如：

\[ C_i=A_i+B_i \]

可以让不同线程分别处理不同的索引 `i`。

### 3.5.2 Block

多个 Thread 组成一个 Block。Block 内线程可以使用 Shared Memory
协作，并通过同步原语协调执行。一个 Block 会被调度到某个 SM
上执行，不会拆分到多个 SM 上同时执行。

### 3.5.3 Grid

一次 Kernel 启动包含的所有 Block 组成 Grid。Grid、Block 和 Thread
都可以按一维、二维或三维方式组织。

``` text
Grid
+-- Block 0: Thread 0, Thread 1, ... 
+-- Block 1: Thread 0, Thread 1, ...
+-- Block 2: Thread 0, Thread 1, ...
+-- ...
```

### 3.5.4 Warp

在 NVIDIA CUDA 编程模型中，一个 Warp 通常由 32 个线程组成。同一 Warp
中的线程通常以 SIMT（Single Instruction, Multiple
Threads）方式执行：执行相同指令，但处理不同数据。

``` text
Warp（32 个线程）
Thread 0  -> A[0] + B[0]
Thread 1  -> A[1] + B[1]
Thread 2  -> A[2] + B[2]
...
Thread 31 -> A[31] + B[31]
```

### 3.5.5 分支发散（Branch Divergence）

假设一个 Warp 内：

``` cpp
if (thread_id % 2 == 0) {
    // 路径 A
} else {
    // 路径 B
}
```

部分线程进入 A，部分线程进入
B。硬件可能需要分别处理不同分支路径，并屏蔽当前不参与执行的线程，这种现象称为分支发散，可能降低执行效率。

并非所有 `if` 都会造成明显损失；是否发散取决于同一 Warp
内线程的条件是否不同，也取决于编译器优化和具体架构。

### 3.5.6 CUDA 线程与 Linux 线程不是一回事

  CUDA 概念   作用                           与 Linux 的关系
  ----------- ------------------------------ -----------------------
  Thread      GPU Kernel 逻辑执行线程        不是独立 Linux 线程
  Warp        一组协同执行的 GPU 线程        没有直接等价物
  Block       可协作的一组 GPU 线程          不是 Linux 进程或线程
  Grid        一次 Kernel 启动的全部 Block   不是进程地址空间

一个 CPU 进程或线程可以提交大量 GPU 工作。GPU Thread 由 GPU
硬件和运行时按 GPU 编程模型管理，不意味着操作系统创建了同样数量的 Linux
线程。

## 3.6 GPU 存储层次

  -------------------------------------------------------------------------------
  存储                    典型用途                 主要特点
  ----------------------- ------------------------ ------------------------------
  Register                线程局部变量、中间结果   很快，资源有限

  Shared Memory           Block                    片上存储，通常由程序显式使用
                          内线程协作和数据复用     

  L1 Cache                缓存部分访存数据         组织方式依架构而异

  L2 Cache                多个 SM 可访问的缓存层次 容量、带宽依型号而异

  Global Memory           权重、Tensor、KV Cache   容量大，访问延迟相对较高
  -------------------------------------------------------------------------------

### 3.6.1 Register

Register
保存线程执行时的局部数据，例如索引、临时变量和累加值。寄存器资源有限。如果每个线程使用过多寄存器，可能减少一个
SM 上同时驻留的 Warp 或 Block 数量。

这会影响 Occupancy（占用率）。但 Occupancy
越高不一定性能越好；关键是是否有足够并行工作隐藏延迟，以及计算和访存是否高效。

### 3.6.2 Shared Memory

Shared Memory 是 SM 上供同一个 Block 内线程协作使用的片上存储资源。

矩阵乘法可以把输入矩阵的一小块（tile）加载到 Shared
Memory，让多个线程重复使用，减少对 Global Memory 的重复访问。

``` text
Global Memory
    |
    | 加载矩阵 tile
    v
Shared Memory
    |
    +--> 多个线程读取并计算
    |
    v
输出结果
```

Shared Memory 的价值在于数据复用。它容量有限，组织不当还可能发生 Bank
Conflict。

### 3.6.3 Global Memory

Global Memory 通常对应 GPU 的主要显存空间，用于存储模型权重、输入输出
Tensor、Attention 中间数据、KV Cache 和运行时工作区。

对大模型推理而言，显存容量经常决定模型能否装入
GPU，以及系统能支持多大的并发量和上下文长度。

### 3.6.4 与 Linux 内存层次的联系

  ----------------------------------------------------------------------------
  GPU 概念                Linux / CPU             注意
                          系统中的近似参照        
  ----------------------- ----------------------- ----------------------------
  Register                CPU 寄存器              组织和管理方式不同

  Shared Memory           CPU Cache               不能直接等同 CPU Cache
                          的部分数据复用用途      

  L1/L2 Cache             CPU 多级 Cache          一致性和管理机制不同

  GPU Global Memory       系统 DRAM               物理设备和访问路径可能不同

  Host Pinned Memory      固定页主机内存          常用于传输，不是显存
  ----------------------------------------------------------------------------

独立 GPU 通常有自己的显存和内存控制器。CPU 访问 GPU
显存需要经过特定互连和驱动机制，不能把显存简单理解为 CPU 内存的一部分。

## 3.7 显存容量、带宽与延迟

### 3.7.1 显存容量：模型能否装下

假设模型有 7B 参数，每个参数按 2 Bytes 存储：

\[
7`\times10`{=tex}^9`\times2`{=tex}=14`\times10`{=tex}^9`\text{ Bytes}`{=tex}
\]

约为 14 GB（十进制），约 13.0 GiB。

这只是权重理论大小，还没有计算 KV Cache、激活值、CUDA
Context、临时工作区、分配器预留空间和碎片。因此权重大小不等于推理实际显存占用。

### 3.7.2 KV Cache 容量估算

常见的 KV Cache 容量估算公式：

\[ M\_{`\text{KV}`{=tex}} = 2 `\times `{=tex}L `\times `{=tex}B
`\times `{=tex}S `\times `{=tex}H\_{`\text{KV}`{=tex}} `\times `{=tex}D
`\times `{=tex}P \]

其中：

-   (2)：Key 和 Value 两份数据。
-   (L)：Transformer 层数。
-   (B)：并发序列数。
-   (S)：每条序列缓存的 Token 数。
-   (H\_{`\text{KV}`{=tex}})：KV Heads 数量。
-   (D)：每个 Head 的维度。
-   (P)：每个元素占用的字节数。

例如，(L=32)、(B=8)、(S=4096)、(H\_{`\text{KV}`{=tex}}=8)、(D=128)、(P=2)：

\[ M\_{`\text{KV}`{=tex}} =
2`\times32`{=tex}`\times8`{=tex}`\times4096`{=tex}`\times8`{=tex}`\times128`{=tex}`\times2`{=tex}
\]

约为 4 GiB。实际占用还受模型结构、缓存布局、Block
分配、对齐和运行时实现影响。

这说明 KV Cache 是推理系统的重要资源。vLLM 需要管理 KV Cache
Block，以控制并发容量和内存利用率。

### 3.7.3 显存带宽

显存带宽表示 GPU 与显存之间单位时间可传输的数据量。简化估算：

\[ T\_{`\text{memory}`{=tex}}`\approx`{=tex}
`\frac{\text{需要搬运的数据量}}{\text{有效内存带宽}}`{=tex} \]

例如读取 20 GB 数据，假设有效带宽为 1 TB/s：

\[
T`\approx`{=tex}`\frac{20\text{ GB}}{1000\text{ GB/s}}`{=tex}=0.02`\text{ s}`{=tex}
\]

约 20 ms。实际有效带宽受缓存、访问模式、读写比例和并发影响。

### 3.7.4 延迟与带宽不同

-   延迟（Latency）：一次访问或操作等待多久。
-   带宽（Bandwidth）：单位时间能够传输多少数据。

道路类比：延迟类似一辆车从起点到终点所需时间；带宽类似道路单位时间可以通过多少辆车。并发可以提高整体带宽利用率，但不会消除单次访问延迟。

## 3.8 Compute-bound、Memory-bound 与 Roofline

### 3.8.1 两类瓶颈

**Compute-bound（计算受限）**：主要受计算单元吞吐能力限制。增加计算吞吐量可能明显提升性能。

**Memory-bound（内存受限）**：主要受数据读写速度限制。即使计算单元还有空闲，也可能因为等待数据而无法充分利用。

### 3.8.2 算术强度

\[ AI=`\frac{\text{浮点运算次数（FLOPs）}}`{=tex}
{`\text{内存传输字节数（Bytes）}`{=tex}} \]

Roofline 模型给出一个简化上界：

\[ `\text{可达到的性能}`{=tex}
`\leq `{=tex}`\min`{=tex}(P\_{`\text{peak}`{=tex}}, BW`\times `{=tex}AI)
\]

其中 (P\_{`\text{peak}`{=tex}}) 是理论峰值计算性能，(BW)
是内存带宽，(AI) 是算术强度。

当 (BW`\times `{=tex}AI)
较低时，任务更可能受内存带宽限制；当其超过峰值计算能力时，任务更可能受计算能力限制。

### 3.8.3 Prefill 与 Decode

-   Prefill：一次处理 Prompt 中大量
    Token，通常包含较大的矩阵运算，计算并行度较高。
-   Decode：每轮为序列生成新 Token，频繁读取模型权重和历史 KV Cache。

许多典型配置中，Prefill 更容易表现为计算密集型，Decode 更容易受到权重和
KV Cache 访存影响。但这不是绝对规律，Batch
Size、上下文长度、模型结构、量化和 Kernel 实现都会改变瓶颈。

## 3.9 CPU-GPU 数据传输

### 3.9.1 独立 GPU 的内存路径

``` text
CPU
 |
 | 系统内存（DRAM）
 |
 +------ PCIe / NVLink 等互连 ------+
                                    |
                                    v
                               GPU 显存
                                    |
                                    v
                               GPU Kernel
```

CPU 和 GPU 通常有不同的内存系统。数据从 CPU 内存复制到 GPU
显存，需要通过互连传输。

### 3.9.2 PCIe 与 NVLink

-   **PCIe**：常见的主机与设备互连技术，带宽取决于代际、通道数和平台实现。
-   **NVLink**：NVIDIA 的高速互连技术，可在支持的平台上用于 GPU-GPU
    或特定系统互连。拓扑和带宽依产品而异。

不是所有 NVIDIA GPU 都支持 NVLink，也不是所有 GPU 之间都能直接通过
NVLink 通信。

### 3.9.3 DMA

DMA（Direct Memory Access）允许设备或相关硬件机制在 CPU
不逐字节搬运数据的情况下完成传输。

Linux 内核开发中的 DMA Mapping、IOMMU、Scatter-Gather、Cache Coherency
和设备驱动 DMA API，都有助于理解 GPU 数据传输底层机制。具体实现仍依
GPU、驱动和平台而异。

### 3.9.4 Pinned Memory

Pinned Memory
是页锁定主机内存，常用于高效主机与设备传输，并配合异步拷贝。它不是免费的：

-   占用不能按普通方式换出的主机物理内存。
-   过量使用可能影响系统内存管理。
-   是否真正与计算重叠，取决于硬件、Stream、API 和依赖关系。

### 3.9.5 Unified Memory

Unified Memory 提供统一的内存编程体验，但不意味着数据永远同时驻留于 CPU
DRAM 和 GPU 显存，也不意味着两端访问成本相同。页面可能在 CPU 与 GPU
之间迁移，行为取决于硬件、驱动、操作系统和访问模式。

## 3.10 Kernel Launch、CUDA Stream 与异步执行

### 3.10.1 Kernel Launch

CPU 侧提交 Kernel 启动请求，CUDA Runtime / Driver 负责相关工作，GPU
随后执行 Kernel。

``` text
CPU 线程
   |
   | Kernel Launch
   v
CUDA Runtime / Driver
   |
   v
GPU 工作队列
   |
   v
GPU 调度与执行
```

Kernel Launch 存在开销。大量非常小的算子逐个启动
Kernel，可能使启动开销和中间数据读写占据明显比例。这是 Kernel
Fusion（算子融合）的价值之一。

### 3.10.2 CUDA Stream

CUDA Stream 是一条 GPU 工作执行队列。同一 Stream
中的操作按规定顺序执行。多个 Stream
可以在依赖允许且硬件资源足够时，让拷贝和计算等工作重叠。

### 3.10.3 异步执行与同步

CPU 提交 GPU 工作后，不一定立即等待 GPU
完成。需要在正确的同步点确保结果已经可用。

常见方式包括：

-   `torch.cuda.synchronize()`
-   CUDA Event
-   Stream 间事件依赖
-   某些会隐式同步的操作

调试时同步有助于定位问题；性能测量时同步会改变执行行为，不能在每个操作后随意插入同步。

### 3.10.4 正确测量 GPU 时间

以下写法可能主要测到 CPU 提交工作的时间：

``` python
start = time.time()
y = x @ w
end = time.time()
print(end - start)
```

简单可靠的同步测量示例：

``` python
import time
import torch

x = torch.randn(4096, 4096, device="cuda")
w = torch.randn(4096, 4096, device="cuda")

torch.cuda.synchronize()
start = time.perf_counter()

y = x @ w

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print(f"elapsed: {elapsed * 1000:.3f} ms")
```

正式 Benchmark
还应预热、多轮测量、报告分位数，并尽量控制频率、温度和其他进程干扰。

## 3.11 PyTorch 动手实验

> 没有 NVIDIA GPU 或 CUDA 环境时，先完成环境检查和概念学习。GPU
> 实验可以以后在有 GPU 的机器上补做。

### 实验一：检查 GPU 环境

Linux 终端：

``` bash
nvidia-smi
```

查看 GPU 型号、驱动版本、显存使用情况、利用率和进程。

再执行：

``` bash
python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('torch cuda:', torch.version.cuda)"
```

注意：`nvidia-smi` 中的 CUDA Version 通常表示驱动支持的 CUDA
版本信息，不等同于 Python 环境中安装的 CUDA Toolkit 版本。

如果 `torch.cuda.is_available()` 为 False，可能是机器没有 NVIDIA
GPU、驱动不可用、安装了 CPU 版 PyTorch、软件版本不匹配，或容器未暴露 GPU
设备。

### 实验二：查看 GPU 属性

``` python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())

    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}: {p.name}")
        print("Memory:", p.total_memory / 1024**3, "GiB")
        print("Compute capability:", p.major, p.minor)
        print("SM count:", p.multi_processor_count)
else:
    print("No CUDA GPU is available.")
```

观察设备名称、显存容量、Compute Capability 和 SM 数量。属性接口可能随
PyTorch 版本变化。

### 实验三：CPU Tensor 迁移到 GPU

``` python
import torch

x_cpu = torch.randn(1024, 1024)
print("CPU device:", x_cpu.device)

if torch.cuda.is_available():
    x_gpu = x_cpu.to("cuda")
    print("GPU device:", x_gpu.device)

    y_gpu = x_gpu * 2.0 + 1.0
    y_cpu = y_gpu.to("cpu")

    print("Result device:", y_cpu.device)
```

观察 `.to("cuda")` 和 `.to("cpu")` 的设备变化。普通算子不能随意混用 CPU
Tensor 和 CUDA Tensor。

### 实验四：矩阵乘法计时

``` python
import torch

if not torch.cuda.is_available():
    print("CUDA unavailable; skip.")
else:
    n = 4096
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")

    for _ in range(5):       # 预热
        c = a @ b

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(20):
        c = a @ b
    end.record()

    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)

    print("Total:", elapsed_ms, "ms")
    print("Average:", elapsed_ms / 20, "ms")
```

思考：为什么预热？为什么同步？为什么使用 CUDA Event？矩阵变小后，Kernel
Launch 开销的相对占比会怎样变化？

### 实验五：观察显存分配

``` python
import torch

if torch.cuda.is_available():
    torch.cuda.empty_cache()

    print("Before:")
    print("allocated:", torch.cuda.memory_allocated() / 1024**2, "MiB")
    print("reserved:", torch.cuda.memory_reserved() / 1024**2, "MiB")

    x = torch.randn(4096, 4096, device="cuda")

    print("After allocation:")
    print("allocated:", torch.cuda.memory_allocated() / 1024**2, "MiB")
    print("reserved:", torch.cuda.memory_reserved() / 1024**2, "MiB")

    del x

    print("After delete:")
    print("allocated:", torch.cuda.memory_allocated() / 1024**2, "MiB")
    print("reserved:", torch.cuda.memory_reserved() / 1024**2, "MiB")
```

-   `memory_allocated()`：当前由 PyTorch Tensor 等对象实际占用的显存。
-   `memory_reserved()`：PyTorch 缓存分配器向 CUDA 申请并保留的显存。

删除 Tensor 后，allocated 可能下降，而 reserved
不一定同步下降。这通常是缓存分配器复用内存的表现，不一定意味着显存泄漏。

## 3.12 从 Linux 内核开发迁移到 GPU 系统

### 3.12.1 进程与线程调度

Linux 中，进程拥有地址空间和资源，线程由 CPU 调度器调度到 CPU 核心。GPU
中，CPU 进程或线程提交 GPU 工作，运行时和驱动负责相关管理，GPU 硬件调度
Block、Warp 等执行实体。

迁移重点是理解"提交者---运行时---硬件执行单元"的分层，而不是把 CUDA
Thread 当成 Linux Task。

### 3.12.2 NUMA 与 GPU 拓扑

NUMA 系统中，不同 CPU Socket 或 NUMA Node 访问内存的成本可能不同。多 GPU
服务器中，GPU 与 CPU、PCIe Root Complex 和 NUMA Node
的拓扑关系会影响数据传输和多 GPU 通信。

可查看：

``` bash
numactl --hardware
lscpu
nvidia-smi topo -m
```

最后一条命令是否可用及其输出取决于平台和驱动。

### 3.12.3 DMA 与设备驱动

Linux 驱动中的 DMA Mapping、IOMMU 和设备内存映射，是理解 GPU
数据传输的良好基础。GPU Runtime 和 Driver
在底层也依赖驱动及硬件机制完成内存注册、映射和传输。

### 3.12.4 Linux 内存管理与 vLLM KV Cache 管理

Linux 内核管理系统物理页、虚拟内存映射、回收和交换等资源。vLLM 的 KV
Cache 管理则在推理运行时层面管理 GPU 上的 KV Cache
Block，关注可用容量、Block
分配释放、请求生命周期、上下文长度、碎片和调度。

两者都涉及资源分配、回收和生命周期管理，但管理对象、抽象层次和具体机制不同。KV
Cache Manager 不是简单的"GPU 版 Linux 页分配器"。

### 3.12.5 知识映射

  Linux 已有知识     GPU / 推理系统学习方向
  ------------------ --------------------------------------------------
  CPU 调度器         GPU 工作提交、Block / Warp 调度
  进程与线程         Host Thread 与 CUDA Thread 的边界
  NUMA               CPU-GPU 拓扑和多 GPU 通信
  DMA API            GPU 数据传输、Pinned Memory
  页表与内存映射     GPU 地址空间、统一内存、设备映射
  Cache 与内存层次   Register、Shared Memory、L1/L2、显存
  性能分析工具       Nsight Systems、Nsight Compute、PyTorch Profiler
  内存分配器         CUDA 分配器、vLLM KV Cache Block 管理

## 3.13 性能分析工具初识

  工具                            用途
  ------------------------------- ------------------------------------
  `nvidia-smi`                    GPU 状态、显存、进程、利用率
  `nvidia-smi topo -m`            GPU、CPU 和互连拓扑
  Nsight Systems                  CPU/GPU 时间线、Kernel、拷贝和同步
  Nsight Compute                  单个 CUDA Kernel 的深入性能分析
  PyTorch Profiler                PyTorch 算子和 CPU/GPU 活动
  `torch.cuda.Event`              测量 GPU 时间区间
  `torch.cuda.memory_summary()`   查看 PyTorch CUDA 内存分配概况

当前阶段先学会查看设备、测量简单算子和观察显存分配即可。

## 3.14 本章总结

1.  CPU 更强调通用控制和低延迟，GPU 更强调并行吞吐量。
2.  SM 是 NVIDIA GPU 的重要执行资源组织单元；CUDA Core 和 Tensor Core
    承担不同类型的计算。
3.  CUDA 编程模型包含 Thread、Warp、Block 和 Grid。
4.  NVIDIA CUDA 中 Warp 通常包含 32 个线程。
5.  Register、Shared Memory、Cache 和 Global Memory 构成 GPU 存储层次。
6.  显存容量影响模型和 KV Cache 能否容纳；显存带宽影响数据搬运效率。
7.  PCIe、NVLink、DMA 和 Pinned Memory 与 CPU-GPU 数据传输有关。
8.  CUDA Kernel 通常由 CPU 侧提交，GPU
    异步执行；测量时必须正确处理同步。
9.  Prefill 和 Decode
    的性能特征不同，瓶颈取决于模型、Batch、上下文和硬件。
10. Linux 的调度、NUMA、DMA 和内存管理经验有助于理解 GPU
    系统，但不同层次的资源不能直接画等号。

## 3.15 课后练习

### 基础题

1.  CPU 和 GPU 的主要设计目标有什么区别？
2.  SM、CUDA Core 和 Tensor Core 分别是什么？
3.  Thread、Warp、Block 和 Grid 的关系是什么？
4.  为什么 Warp 内不同分支可能降低效率？
5.  Register、Shared Memory 和 Global Memory 有什么区别？
6.  显存容量和带宽有什么区别？
7.  PCIe、NVLink 和 DMA 分别解决什么问题？
8.  为什么 GPU 时间不能简单用 CPU 函数调用前后的时间差测量？

### 进阶题

1.  模型权重需要 30 GB 显存，GPU 总显存为 40
    GB，是否意味着它一定能稳定运行？为什么？
2.  为什么增加 Batch Size 可能提高吞吐量，却也可能增加单个请求等待时间？
3.  为什么 Decode 可能受到显存带宽限制？
4.  为什么删除 Tensor 后，`nvidia-smi` 显示的显存占用可能没有立即下降？
5.  为什么 Occupancy 越高不一定性能越好？
6.  Linux NUMA 拓扑会如何影响多 GPU 服务器的数据传输？

### 动手题

1.  执行 `nvidia-smi`，记录 GPU 型号、驱动版本和显存容量。
2.  使用 PyTorch 输出 GPU 型号、Compute Capability 和 SM 数量。
3.  将 CPU Tensor 迁移到 GPU，执行矩阵乘法，再复制回 CPU。
4.  对比不同矩阵尺寸的计算时间。
5.  观察 allocated 和 reserved 在 Tensor 创建、删除前后的变化。
6.  如果有多 GPU，执行 `nvidia-smi topo -m` 并解释连接关系。

## 3.16 本章验收标准

完成后，应能够解释：

-   [ ] CPU 与 GPU 的设计目标差异。
-   [ ] SM、CUDA Core、Tensor Core 的基本职责。
-   [ ] Thread、Warp、Block、Grid 的关系。
-   [ ] GPU 为什么需要大量线程。
-   [ ] Register、Shared Memory、Global Memory 的区别。
-   [ ] 显存容量与带宽分别影响什么。
-   [ ] Compute-bound 与 Memory-bound 的含义。
-   [ ] Prefill 与 Decode 的典型性能特征。
-   [ ] CPU 如何提交 GPU Kernel。
-   [ ] CUDA Stream 和异步执行的概念。
-   [ ] GPU 计时为什么需要同步。
-   [ ] Linux DMA、NUMA 和内存管理知识如何迁移到 GPU 系统。

能够解释这些问题，并完成至少三个 PyTorch 实验，就可以进入下一章。

## 3.17 下一章预告：Transformer 原理

下一章学习 LLM 的核心计算结构：

-   Token Embedding。
-   Positional Encoding 与 RoPE 的基本思想。
-   Self-Attention。
-   Multi-Head Attention。
-   Feed Forward Network。
-   Residual Connection。
-   Layer Normalization。
-   Transformer Decoder。
-   从输入 Token 到输出 Logits 的完整计算流程。

本章回答"GPU 如何执行计算"；下一章回答"LLM 到底在 GPU 上计算什么"。

## 延伸阅读

-   NVIDIA CUDA C++ Programming
    Guide：<https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
-   NVIDIA CUDA Best Practices
    Guide：<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
-   PyTorch CUDA
    Semantics：<https://pytorch.org/docs/stable/notes/cuda.html>
-   PyTorch CUDA API：<https://pytorch.org/docs/stable/cuda.html>
-   NVIDIA Nsight Systems：<https://developer.nvidia.com/nsight-systems>
-   NVIDIA Nsight Compute：<https://developer.nvidia.com/nsight-compute>

> 注：GPU 硬件结构、资源数量、缓存组织、互连带宽和 CUDA
> 特性会随架构及型号变化。本文介绍的是通用概念模型，不代替具体 GPU
> 型号的官方规格和编程指南。
