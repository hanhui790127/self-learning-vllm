# 第 8 章：多 GPU 推理

## 8.1 本章目标

当模型权重和 KV Cache 无法放入单张 GPU，或者单卡推理吞吐量无法满足业务需求时，需要使用多 GPU 推理。

本章重点理解：
- 为什么需要多 GPU；
- Tensor Parallelism；
- Pipeline Parallelism；
- Data Parallelism；
- Expert Parallelism；
- NCCL 与 GPU 通信；
- 多 GPU 进程结构；
- 多 GPU 推理中的性能瓶颈。

## 8.2 为什么需要多 GPU

假设一个模型参数量为 70B，使用 BF16 存储，模型权重理论大小约为：

\[
70\times10^9\times2=140\times10^9\ bytes
\]

约为 140 GB（十进制）。这还没有计算 KV Cache、激活、临时工作空间、CUDA Runtime 和通信缓冲区。

多 GPU 的目标不只有容量扩展，还包括提高模型计算能力和推理吞吐量。

## 8.3 多 GPU 并行方式

| 并行方式 | 主要思想 |
|---|---|
| Tensor Parallelism | 将单层 Tensor 计算拆分到多个 GPU |
| Pipeline Parallelism | 将不同模型层分配给不同 GPU |
| Data Parallelism | 多个 GPU 副本处理不同请求 |
| Expert Parallelism | 将 MoE Experts 分布到不同 GPU |

这些并行方式可以组合使用，但会增加通信和调度复杂度。

## 8.4 Tensor Parallelism

Tensor Parallelism（TP）把一个模型层的权重或计算拆分到多个 GPU。

按列切分：

\[
W=[W_0,W_1]
\]

则：

\[
Y=[XW_0,XW_1]
\]

不同 GPU 计算输出的不同部分。

按行切分：

\[
W=\begin{bmatrix}W_0\\W_1\end{bmatrix}
\]

则：

\[
Y=X_0W_0+X_1W_1
\]

这种情况下通常需要跨 GPU 进行结果归约。具体切分方式取决于模型层结构和并行实现。

## 8.5 Tensor Parallelism 的通信

常见通信操作：
- All-Reduce；
- All-Gather；
- Reduce-Scatter；
- Broadcast。

```text
GPU 0 Partial Result
          |
GPU 1 Partial Result
          |
          v
     NCCL All-Reduce
          |
          v
     Combined Result
```

通信会带来额外延迟和带宽消耗。如果模型计算量较小、GPU 之间通信较慢，TP 不一定能提高性能。

## 8.6 Pipeline Parallelism

Pipeline Parallelism（PP）把不同 Transformer 层分配给不同 GPU。

```text
GPU 0: Layers 0 - 7
       |
       v
GPU 1: Layers 8 - 15
       |
       v
GPU 2: Layers 16 - 23
       |
       v
GPU 3: Layers 24 - 31
```

优点：
- 不同模型层可以分布到不同 GPU；
- 适合模型层数较多的场景；
- 减少单个 GPU 需要保存的模型层数量。

代价：
- Stage 之间需要传输激活；
- Pipeline 可能出现 Bubble；
- Stage 负载不均衡会降低整体性能。

## 8.7 Pipeline Bubble

假设四个 Pipeline Stage，只有一个 Microbatch：

```text
Time ----->

Stage 0: [Compute]
Stage 1:           [Compute]
Stage 2:                     [Compute]
Stage 3:                               [Compute]
```

各 Stage 不能始终保持忙碌，这段等待时间称为 Pipeline Bubble。增加 Microbatch 可以改善利用率，但会增加调度、缓存和通信复杂度。

LLM 自回归 Decode 的执行模式与传统训练 Pipeline 不完全相同，不能直接套用训练性能结论。

## 8.8 Data Parallelism

Data Parallelism（DP）运行多个模型副本，由不同副本处理不同请求。

```text
                Request Router
                       |
          +------------+------------+
          |            |            |
          v            v            v
       GPU Group 0  GPU Group 1  GPU Group 2
       Model Copy   Model Copy   Model Copy
          |            |            |
       Requests     Requests     Requests
```

DP 主要用于扩展服务容量和请求吞吐量。与 TP 不同，DP 的多个副本分别处理请求，而 TP 的多个 GPU 共同执行一个模型副本。

## 8.9 Expert Parallelism

MoE 模型由多个 Expert 组成。每个 Token 会经过 Router 选择部分 Expert 执行。

```text
                 Router
                   |
        +----------+----------+
        |          |          |
        v          v          v
     Expert 0   Expert 1   Expert 2
     GPU 0      GPU 1      GPU 2
        |          |          |
        +----------+----------+
                   |
                   v
              Combine Output
```

MoE 模型需要处理 Token 在不同 Expert 之间的路由和通信，常见通信需求包括 All-to-All。性能会受到 Expert 分布、Token 路由均衡性、通信带宽和实现方式影响。

## 8.10 TP、PP、DP、EP 对比

| 方式 | 切分对象 | 主要目标 | 主要代价 |
|---|---|---|---|
| TP | 层内 Tensor | 单模型计算与容量扩展 | 集合通信 |
| PP | 模型层 | 模型层分布 | Stage 间通信和 Bubble |
| DP | 模型副本 | 服务吞吐扩展 | 模型副本显存 |
| EP | MoE Expert | Expert 分布式执行 | Token 路由和 All-to-All |

## 8.11 vLLM V1 多 GPU 进程结构

对于一个 Engine Core，典型 GPU Worker 数量与 TP、PP 配置有关。若有多个 Data Parallel Rank，总体 GPU Worker 数量通常可按下式理解：

\[
N_{workers,total}=DP\times TP\times PP
\]

例如 TP=2、PP=1、DP=2，则总体 GPU Worker 数量为 4。实际 API Server 数量、DP Coordinator 和进程拓扑取决于具体配置。

```text
                 API Layer
                     |
          +----------+----------+
          |                     |
          v                     v
      Engine Core 0         Engine Core 1
          |                     |
       Scheduler             Scheduler
          |                     |
       Executor              Executor
          |                     |
      +---+---+             +---+---+
      |       |             |       |
      v       v             v       v
    GPU 0   GPU 1         GPU 2   GPU 3
```

## 8.12 NCCL

NCCL 是 NVIDIA 提供的 GPU 集合通信库，提供 All-Reduce、All-Gather、Reduce-Scatter、Broadcast 和 All-to-All 等通信能力。

多 GPU 推理中的 TP、PP、EP 等执行方式可能使用这些通信操作。

## 8.13 GPU 拓扑与通信性能

多 GPU 服务器可能使用 PCIe、NVLink、NVSwitch，并包含多个 CPU Socket 和 NUMA Node。GPU 之间通信路径不同，带宽和延迟也不同。

```bash
nvidia-smi topo -m
nvidia-smi
```

性能分析需要关注：
- GPU 之间的互联带宽；
- PCIe 拓扑；
- NUMA 位置；
- CPU 与 GPU 亲和性；
- NCCL 通信时间；
- Kernel 计算时间。

## 8.14 启动多 GPU vLLM 示例

假设机器有 2 张兼容 GPU：

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 2
```

假设机器有 4 张 GPU，希望运行 2 个 Data Parallel 副本，每个副本使用 2 张 GPU：

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 2 \
  --data-parallel-size 2
```

以上为配置示例。实际参数支持情况、模型适配和分布式启动方式应以所安装 vLLM 版本的文档为准。

## 8.15 多 GPU 性能瓶颈

常见瓶颈：
- 计算瓶颈：GPU Kernel 计算时间较长；
- 通信瓶颈：GPU 间数据交换耗时较高；
- 负载不均衡：不同 GPU 的计算任务不一致；
- Pipeline Bubble：Pipeline Stage 之间出现等待；
- CPU 调度瓶颈：CPU 不能及时准备和分发任务；
- KV Cache 容量瓶颈：请求无法获得足够 KV Cache Block。

## 8.16 多 GPU 性能分析方法

可用一个简化模型组织分析：

\[
T_{step}=T_{compute}+T_{communication}+T_{synchronization}+T_{other}
\]

实际不同操作可能重叠执行，因此不能在所有情况下简单相加。

建议采集 GPU Utilization、GPU Memory Usage、NCCL 时间、All-Reduce 时间、All-to-All 时间、Kernel 执行时间、CPU 线程使用率、TTFT、TPOT 和 Token Throughput。

工具：
```bash
nvidia-smi
nvidia-smi topo -m
```

还可以使用 NVIDIA Nsight Systems、Nsight Compute 和 PyTorch Profiler 分析执行与通信。

## 8.17 与 Linux NUMA 的联系

多 GPU 服务器中的 CPU Socket、NUMA Node 和 PCIe 拓扑会影响 GPU 访问和通信。

```text
NUMA Node 0
   +---- CPU 0
   +---- GPU 0
   +---- GPU 1

NUMA Node 1
   +---- CPU 1
   +---- GPU 2
   +---- GPU 3
```

Linux 系统开发经验可以用于分析 CPU Affinity、NUMA Memory Policy、PCIe 拓扑、进程绑定、线程调度和 CPU-GPU 数据传输。是否需要调整亲和性，必须通过性能测量验证。

## 8.18 相关源码入口

```text
vllm/v1/executor/
vllm/v1/worker/
vllm/v1/engine/coordinator.py
vllm/distributed/
vllm/model_executor/
```

重点追踪 TP 配置传递、Worker Rank 分配、GPU 设备绑定、模型权重分片、NCCL 初始化、跨 GPU 通信、DP 请求分配和 EP Token 路由。

## 8.19 动手实验

### 实验一：查看 GPU 数量

```bash
nvidia-smi -L
```

### 实验二：查看 GPU 拓扑

```bash
nvidia-smi topo -m
```

### 实验三：单 GPU 与 TP=2 对比

单 GPU：
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 1
```

双 GPU：
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 2
```

记录 Model Load Time、GPU Memory、TTFT P50、TPOT P50、Output Tokens/s 和 GPU Utilization。保证两组实验使用相同模型、请求分布、采样参数和测量方法。

## 8.20 本章总结

多 GPU 推理通过不同并行方式扩展模型容量和服务能力：
- TP：拆分单层计算；
- PP：拆分模型层；
- DP：运行多个模型副本；
- EP：拆分 MoE Expert；
- NCCL：执行 GPU 间集合通信；
- GPU Topology：影响通信性能；
- NUMA：影响 CPU、内存和 GPU 的数据访问路径。

多 GPU 优化不是简单增加 GPU 数量，而是计算、通信、调度和资源管理的综合优化。

## 8.21 课后练习

1. TP 和 DP 的根本区别是什么？
2. 为什么 TP 需要 GPU 间通信？
3. Pipeline Bubble 是什么？
4. MoE 为什么需要 Expert Parallelism？
5. NCCL 提供哪些常见集合通信操作？
6. 如何使用 `nvidia-smi topo -m` 分析 GPU 拓扑？
7. 为什么多 GPU 推理可能比单 GPU 更慢？
8. 设计一个 TP=1 与 TP=2 的性能对比实验。

## 8.22 延伸阅读

- [vLLM Distributed Serving](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)
- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [NVIDIA NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems)
