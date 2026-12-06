# 第 7 章：CUDA Graph

## 7.1 本章目标

本章理解 CUDA Graph 的基本原理，以及 vLLM 为什么需要它。

完成本章后，应该能够：
- 理解 GPU Kernel Launch 开销；
- 区分 Eager Execution 和 CUDA Graph；
- 理解 Graph Capture 与 Graph Replay；
- 解释静态输入缓冲区的作用；
- 理解动态 Batch 对 CUDA Graph 的影响；
- 理解 CUDA Graph 与 Model Runner 的关系；
- 使用 PyTorch CUDA Graph 完成简单实验。

## 7.2 为什么需要 CUDA Graph

一次模型前向计算通常包含大量 GPU Kernel。传统 Eager Execution 中，CPU 需要逐步向 GPU 提交 Kernel Launch。对于大量重复且结构相似的 GPU 操作，反复提交相同执行序列会带来主机端开销。

特别是在 Decode 阶段，每轮每个请求处理的 Token 数量较少，单次 GPU 计算可能较短，Kernel Launch 开销占比可能上升。

## 7.3 Eager Execution

```text
CPU
 |
 +---- Launch Kernel A
 +---- Launch Kernel B
 +---- Launch Kernel C
 +---- Launch Kernel D
 |
 v
GPU executes submitted work
```

GPU 操作通常是异步的，并不意味着每次 Launch 后 CPU 都必须等待 GPU 完成。

## 7.4 CUDA Graph

CUDA Graph 将一组 GPU 操作记录成一个 Graph，在满足条件时重复 Replay。

```text
Capture:
  Kernel A -> Kernel B -> Kernel C -> Kernel D
                    |
                    v
                CUDA Graph

Replay:
  Launch Graph
       |
       v
  Execute A -> B -> C -> D
```

CUDA Graph 主要减少重复提交多个 Kernel 的 CPU 侧开销，不会自动优化每个 Kernel 的算法，也不会直接减少模型 FLOPs。

## 7.5 Graph Capture 与 Replay

主要过程：
1. 准备 GPU、输入 Tensor、输出 Tensor 和中间缓冲区；
2. Warmup，使 Kernel 和执行环境完成初始化；
3. Capture，记录可捕获的 GPU 工作；
4. Graph Instantiation；
5. 更新允许更新的输入缓冲区；
6. Replay 已捕获的 Graph。

```text
Initialize Buffers
        |
        v
      Warmup
        |
        v
    Graph Capture
        |
        v
   Graph Instantiation
        |
        v
    Graph Replay
        |
        v
     GPU Result
```

## 7.6 为什么需要固定输入缓冲区

捕获的计算图中，Kernel 可能使用特定输入 Tensor 的地址。如果每次 Replay 都创建全新的 Tensor，地址可能变化，无法直接复用原 Graph。

常见做法是预先分配输入缓冲区，将新输入复制进去，再 Replay：

```text
New Input
    |
    v
Copy to Static Input Buffer
    |
    v
Replay CUDA Graph
    |
    v
Static Output Buffer
```

实际系统还需要处理不同 Batch Shape、设备同步和缓冲区生命周期。

## 7.7 CUDA Graph 与动态 Batch

Continuous Batching 会导致 Batch 大小不断变化：

```text
Step 1: Batch Size = 4
Step 2: Batch Size = 6
Step 3: Batch Size = 3
Step 4: Batch Size = 8
```

CUDA Graph 通常需要针对特定执行结构和形状准备可重放的 Graph。动态 Batch 希望形状灵活变化，而 CUDA Graph 希望重用已经捕获的执行结构。

常见解决思路：
- 为不同 Batch Size 捕获不同 Graph；
- 使用 Padding；
- 使用固定大小缓冲区；
- 为不同执行模式准备不同 Graph；
- 对不适合 Graph 的路径使用 Eager Execution。

实际策略与模型、Attention Backend、Batch Shape 和配置有关。

## 7.8 CUDA Graph 与 Model Runner

```text
Scheduler Output
       |
       v
Model Runner
       |
       v
Prepare Input Buffers
       |
       v
Select Execution Mode
       |
       +---- Eager
       +---- CUDA Graph Replay
       |
       v
Model Forward
       |
       v
Output
```

Model Runner 需要确保输入缓冲区、Batch 形状、Attention Metadata、KV Cache 地址和输出缓冲区均与执行路径兼容。

## 7.9 PyTorch CUDA Graph 示例

需要 CUDA GPU 和支持 CUDA Graph 的 PyTorch 环境。

```python
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required")

static_x = torch.randn(1024, 1024, device="cuda")
static_y = torch.empty_like(static_x)

def workload(x, y):
    y.copy_(x * 2.0 + 1.0)

# Warmup
stream = torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())

with torch.cuda.stream(stream):
    for _ in range(3):
        workload(static_x, static_y)

torch.cuda.current_stream().wait_stream(stream)

# Capture
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    workload(static_x, static_y)

# Replay with new input
new_x = torch.randn_like(static_x)
static_x.copy_(new_x)
graph.replay()

print(static_y[:5, :5])
```

注意：Capture 阶段使用的 Tensor 地址需要稳定；新输入复制到静态缓冲区；并非所有 PyTorch 操作都适合 Graph Capture。

## 7.10 性能实验

```python
import torch

def measure(fn, repeat=100):
    for _ in range(10):
        fn()

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()

    return start.elapsed_time(end) / repeat
```

Eager 和 Graph 必须执行相同计算。需要区分 CPU Launch 时间与 GPU 执行时间，并重复测量。

## 7.11 CUDA Graph 的限制

常见复杂性包括：
- 动态内存分配；
- 动态控制流；
- 输入输出地址变化；
- 不兼容的第三方操作；
- 不同 Batch Shape；
- RNG 状态管理；
- 多 Stream 依赖；
- Capture 期间的同步和资源管理。

## 7.12 与操作系统和运行时的联系

CUDA Graph 与批量系统调用、命令缓冲和任务图思想有一定相似性，但不是同一种机制。它通过记录和重放 GPU 工作，减少重复提交的主机端开销。

## 7.13 相关源码入口

```text
vllm/v1/worker/gpu_model_runner.py
vllm/config/
vllm/v1/worker/
```

重点追踪 CUDA Graph 初始化、Warmup、Capture、Graph Shape 管理、输入缓冲区更新、Replay 和 Eager 回退路径。

## 7.14 本章总结

CUDA Graph 通过记录和重放 GPU 工作，减少重复 Kernel Launch 的主机端开销。在 vLLM 中，它与 Model Runner、动态 Batch、Attention Metadata 和输入缓冲区管理紧密相关。

## 7.15 课后练习

1. 为什么 Decode 阶段可能更容易受到 Kernel Launch 开销影响？
2. CUDA Graph Capture 和 Replay 有什么区别？
3. 为什么需要静态输入缓冲区？
4. 为什么动态 Batch 会增加 CUDA Graph 管理复杂度？
5. CUDA Graph 是否会直接减少模型 FLOPs？
6. 如何设计 Eager 与 CUDA Graph 的公平性能对比实验？
7. 找到 vLLM Model Runner 中 Graph Capture 和 Replay 的代码路径。

## 7.16 延伸阅读

- [NVIDIA CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [PyTorch CUDA Graphs](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
