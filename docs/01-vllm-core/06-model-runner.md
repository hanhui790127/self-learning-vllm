# 第 6 章：Model Runner

## 6.1 本章目标

Model Runner 是 vLLM GPU Worker 内部的重要执行组件。本章重点理解它如何将 Scheduler 的执行计划转换为模型输入和执行元数据，并驱动模型完成前向计算。

## 6.2 Model Runner 在架构中的位置

```text
Engine Core
    |
    v
Executor
    |
    v
GPU Worker Process
    |
    +---- Device Setup
    +---- Model Loading
    +---- KV Cache Setup
              |
              v
         Model Runner
              |
      +-------+-------+
      |       |       |
      v       v       v
   Input   Metadata  Graph
   Tensors Builder  Replay
      |       |       |
      +-------+-------+
              |
              v
         Model Forward
              |
              v
       Attention / FFN
              |
              v
          Sampling
              |
              v
       Execution Output
```

Model Runner 不是模型本身，而是负责准备和驱动模型执行的运行时组件。

## 6.3 Worker 与 Model Runner 的职责区别

| 组件 | 主要职责 |
|---|---|
| GPU Worker | GPU 设备、进程和执行环境管理 |
| Model Runner | 输入准备、模型前向、执行元数据、运行时执行 |
| Model | 模型网络结构和权重 |
| Attention Backend | Attention 的具体执行实现 |
| CUDA Kernel | GPU 底层计算 |

Worker 提供执行环境，Model Runner 组织执行过程，Model 定义网络计算，Kernel 完成底层计算。

## 6.4 设备初始化

Worker 初始化时需要完成设备选择、设备上下文设置、数据类型检查、分布式环境初始化、GPU 显存评估以及模型加载前的资源准备。

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("Current device:", torch.cuda.current_device())
    print("GPU name:", torch.cuda.get_device_name(0))
    print("Memory:", torch.cuda.mem_get_info())
```

## 6.5 模型加载

概念流程：

```text
Model Configuration
        |
        v
Model Architecture
        |
        v
Create Model Layers
        |
        v
Load Weights
        |
        v
Initialize Runtime State
        |
        v
Ready for Inference
```

对于多 GPU 模型，权重可能在模型初始化阶段就按照并行策略分片，而不是先在每张 GPU 上完整加载再拆分。

## 6.6 输入 Tensor 准备

Scheduler 输出的是本轮执行计划。Model Runner 需要把这些逻辑信息转化为模型可以执行的 Tensor 和元数据。

典型输入包括：
- Input Token IDs；
- Position IDs；
- Sequence Length；
- Attention Metadata；
- Block Table；
- Sampling Metadata；
- 模型特定参数。

```text
Scheduler Output
      |
      v
Model Runner
      |
      +----> Input IDs
      +----> Positions
      +----> Sequence Metadata
      +----> Block Tables
      +----> Attention Metadata
      |
      v
Model Forward
```

## 6.7 Attention Metadata

Attention Kernel 不仅需要 Q、K、V Tensor，还需要知道如何读取 KV Cache。

常见信息包括：
- 当前请求的序列长度；
- Query 的起始位置；
- Block Table；
- KV Cache Block Size；
- 本轮执行的 Token 数；
- Attention Mask 或其他注意力相关信息。

具体字段随 Attention Backend、模型结构和执行模式而变化。

## 6.8 Forward Pass

```text
Input IDs
    |
    v
Embedding
    |
    v
Transformer Layer 0
    |
    v
Transformer Layer 1
    |
   ...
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

每一层通常包含 Attention、Residual Connection、Normalization 和 Feed Forward Network 或 MoE。Attention 层需要使用本轮输入和历史 KV Cache。

## 6.9 Sampling

模型前向计算得到 Logits 后，需要根据采样配置生成 Token。常见策略包括 Greedy、Temperature、Top-k、Top-p、Repetition Penalty 和 Min-p。

```text
Model Forward
      |
      v
Logits
      |
      v
Sampling Processor
      |
      v
Token Sampling
      |
      v
Next Token
```

Sampling 不等于 Model Forward：前者从 Logits 中选择 Token，后者负责计算模型输出。

## 6.10 Prefill 与 Decode 的执行区别

Prefill 处理 Prompt 中尚未计算的 Token，并建立 KV Cache。输入通常包含多个 Token。

Decode 通常处理各请求新增的 Token，并使用历史 KV Cache。输入工作量可能较小，但需要读取历史缓存。

```text
Prefill:
Many Input Tokens
       |
       v
Model Forward
       |
       v
KV Cache Write

Decode:
New Token
    |
    v
Model Forward
    |
    +---- Read History KV
    +---- Write New KV
    |
    v
Next Token
```

## 6.11 Model Runner 与 CUDA Graph

Model Runner 可能为特定输入形状和执行模式准备 CUDA Graph：

```text
Prepare Inputs
      |
      v
Select Execution Path
      |
      +---- Eager Execution
      |
      +---- CUDA Graph Replay
      |
      v
Model Forward
```

CUDA Graph 的捕获和重放需要满足特定条件，例如固定的执行结构、兼容的内存地址和输入缓冲区管理。

## 6.12 相关源码入口

```text
vllm/v1/worker/gpu_worker.py
vllm/v1/worker/gpu_model_runner.py
vllm/v1/executor/
vllm/model_executor/
vllm/v1/attention/
```

阅读顺序：Worker 初始化、Model Runner 创建、模型加载、KV Cache 初始化、输入准备、Attention Metadata 构建、Forward Pass、Sampling、执行结果返回。

## 6.13 动手实验：观察 PyTorch Forward

```python
import torch
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.embedding = nn.Embedding(1000, hidden_size)
        self.linear = nn.Linear(hidden_size, 1000)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        return self.linear(x)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SimpleModel().to(device).eval()
input_ids = torch.tensor([[1, 2, 3, 4]], device=device)

with torch.inference_mode():
    logits = model(input_ids)

print("Input:", input_ids.shape)
print("Logits:", logits.shape)
```

输出形状：

```text
Input: [1, 4]
Logits: [1, 4, 1000]
```

这是教学用模型，不是 vLLM Model Runner 的源码实现。

## 6.14 性能分析

CPU 侧关注输入准备、Tensor 构造、Metadata 构造、Python 调度开销和 CPU-GPU 同步。

GPU 侧关注 Model Forward、Attention Kernel、GEMM、KV Cache 访问、Kernel Launch 和 CUDA Graph Replay。

分析时需要区分 CPU 准备时间和 GPU 执行时间。

## 6.15 本章总结

Model Runner 将 Scheduler 的执行计划转换为模型输入和执行元数据，调用模型完成前向计算，并配合 Attention Backend、Sampling 和 CUDA Graph 完成推理步骤。

## 6.16 课后练习

1. Worker 与 Model Runner 有什么区别？
2. 为什么 Scheduler Output 不能直接作为模型输入？
3. Attention Metadata 为什么重要？
4. Prefill 和 Decode 的输入有什么区别？
5. Model Forward 和 Sampling 有什么区别？
6. Model Runner 为什么需要管理 CUDA Graph？
7. 找到当前 vLLM 版本中的 GPU Model Runner，画出主要调用关系。

## 6.17 延伸阅读

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM GPU Worker Source](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_worker.py)
- [vLLM Model Runner Source](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_model_runner.py)
