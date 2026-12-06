# 第 5 章：Continuous Batching

## 5.1 本章目标

本章理解 Continuous Batching（连续批处理）的原理，以及它为什么是高吞吐量 LLM 服务的重要技术。

完成本章后，应该能够：
- 区分 Static Batching 和 Continuous Batching；
- 理解请求长度不一致造成的 GPU 利用率问题；
- 理解请求动态加入和退出 Batch；
- 说明 Continuous Batching 与 Scheduler 的关系；
- 解释 Chunked Prefill 如何改善调度；
- 通过简单实验观察动态 Batch 的行为。

## 5.2 Static Batching

传统 Static Batching 通常将多个输入组成一个 Batch，然后共同执行模型计算。

```text
Batch
  |
  +---- Request A
  +---- Request B
  +---- Request C
  +---- Request D
```

假设请求 A、B、C、D 分别生成 20、50、100、200 个 Token。如果执行过程要求整个 Batch 同步完成，短请求可能需要等待长请求。

## 5.3 Continuous Batching

Continuous Batching 的核心思想是：请求可以在推理过程中动态进入和退出执行 Batch，而不必等待整个静态 Batch 中所有请求完成。

```text
Time 1: [A, B, C]
Time 2: [A, B, C, D]
Time 3: [B, C, D, E]
Time 4: [C, D, E, F]
```

当 A 完成后，系统可以让新的请求进入后续执行步骤，而不是等待原始 Batch 中所有请求结束。

## 5.4 为什么 LLM 特别需要 Continuous Batching

LLM 推理有两个主要阶段：

### Prefill
- 输入 Token 数可能很多；
- 计算并行度较高；
- 一次处理多个输入 Token；
- 生成 KV Cache。

### Decode
- 每轮通常为每个活跃请求生成一个或少量 Token；
- 需要读取历史 KV Cache；
- 请求的生成长度不同；
- 请求完成时间不同。

推理 Batch 中会不断出现新请求、Prefill 请求、Decode 请求、已完成请求以及被取消或抢占的请求。

## 5.5 Static Batching 与 Continuous Batching 对比

| 对比项 | Static Batching | Continuous Batching |
|---|---|---|
| Batch 成员 | 相对固定 | 动态变化 |
| 请求退出 | 通常等待批次边界 | 可在后续步骤移除 |
| 新请求加入 | 通常等待新 Batch | 可以动态接纳 |
| 长短请求差异 | 容易产生等待 | 更容易适应 |
| 调度复杂度 | 相对简单 | 更复杂 |
| KV Cache 管理 | 可以较简单 | 需要动态资源管理 |

Continuous Batching 并不意味着每一个请求在 GPU 上都拥有完全独立的执行流。它是运行时对多个请求的模型执行工作进行动态组织。

## 5.6 Continuous Batching 与 Scheduler

Scheduler 负责决定：
- 哪些请求进入本轮执行；
- 每个请求执行多少 Token；
- 是否接纳新请求；
- 是否需要抢占；
- 是否有足够的 KV Cache。

```text
Incoming Requests
        |
        v
    Scheduler
        |
        +---- Existing Running Requests
        +---- New Waiting Requests
        |
        v
  Dynamic Batch
        |
        v
    GPU Worker
        |
        v
  Model Execution
        |
        v
 Update Request State
        |
        v
    Scheduler
```

Continuous Batching 是动态调度和执行所形成的系统行为。

## 5.7 Decode 请求与新请求混合执行

假设系统中有三个 Decode 请求和一个新 Prefill 请求。如果本轮调度允许，系统可以在同一轮执行中组织不同请求的计算工作。

但 Prefill 与 Decode 的计算特征不同：
- Prefill 可能包含大量 Token；
- Decode 每个请求通常只需要处理新生成的 Token；
- Prefill 可能消耗大量计算资源；
- Decode 对延迟和 KV Cache 访问较敏感。

因此需要控制 Prefill 工作量，避免长 Prompt 长时间挤占 Decode 请求的执行机会。

## 5.8 Chunked Prefill

Chunked Prefill 将长 Prompt 的计算拆成多个 Chunk。

例如 Prompt 长度为 8192 Token，Chunk Size 为 1024：

```text
Chunk 0: 0    - 1023
Chunk 1: 1024 - 2047
Chunk 2: 2048 - 3071
...
Chunk 7: 7168 - 8191
```

主要价值：
1. 降低单个长 Prompt 对单轮调度预算的占用；
2. 改善长 Prefill 对 Decode 请求的影响；
3. 让 Scheduler 更灵活地组织执行工作。

Chunked Prefill 并不保证所有负载下都能提高性能。Chunk Size、模型、硬件和请求分布都会影响结果。

## 5.9 Continuous Batching 的系统代价

动态 Batch 增加了系统复杂度，需要处理：
- 请求加入和退出；
- Batch Shape 动态变化；
- 输入 Tensor 更新；
- Attention Metadata 更新；
- KV Cache Block 分配；
- 请求状态同步；
- CUDA Graph Shape 适配；
- GPU 执行与 CPU 调度协调。

## 5.10 与传统服务器线程池的比较

| 线程池 | Continuous Batching |
|---|---|
| 调度 CPU 任务 | 组织模型推理请求 |
| 任务通常独立执行 | 多请求共享模型计算 |
| 主要考虑线程和 CPU 资源 | 还要考虑 Token、KV Cache 和 GPU |
| 任务完成后线程可执行新任务 | 请求完成后 Batch 组成动态变化 |
| 通常不需要 Attention Metadata | 需要更新模型执行元数据 |

## 5.11 动手实验：模拟动态 Batch

```python
waiting = ["D", "E", "F"]
running = ["A", "B", "C"]
finished = {"A"}

running = [
    request for request in running
    if request not in finished
]

while waiting and len(running) < 4:
    running.append(waiting.pop(0))

print("Running:", running)
print("Waiting:", waiting)
```

可能输出：

```text
Running: ['B', 'C', 'D', 'E']
Waiting: ['F']
```

这是一个简化的请求级模拟器，没有考虑 Token Budget、KV Cache 容量和真实 GPU 执行。

## 5.12 性能实验设计

建议对比 Static Batching 和 Continuous Batching。测试请求集合：

| 请求类型 | Prompt Tokens | Output Tokens |
|---|---:|---:|
| Short | 128 | 64 |
| Medium | 512 | 128 |
| Long | 2048 | 256 |
| Very Long | 4096 | 512 |

测量 Request Throughput、Output Token Throughput、TTFT P50/P95、TPOT P50/P95、GPU Utilization、KV Cache Usage 和 Preemption Count。

实验时固定模型版本、GPU 型号、vLLM Git Commit、数据类型、并发请求数、Prompt 和 Output 分布及 Sampling 参数。

## 5.13 本章总结

Continuous Batching 是面向在线 LLM 推理的动态 Batch 组织方式。它允许请求在推理过程中动态加入和退出，使 GPU 能够持续处理可执行的请求工作。

它与 Scheduler、KV Cache Manager、Model Runner 和 Attention Backend 密切相关。

## 5.14 课后练习

1. Static Batching 为什么可能产生等待？
2. Continuous Batching 为什么适合自回归生成？
3. Continuous Batching 与 Scheduler 是什么关系？
4. 为什么长 Prompt 可能影响 Decode 延迟？
5. Chunked Prefill 有什么作用？
6. 为什么动态 Batch 会增加 CUDA Graph 的执行复杂度？
7. 设计一个可以测量 Continuous Batching 效果的实验。

## 5.15 延伸阅读

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM Optimization Documentation](https://docs.vllm.ai/en/latest/configuration/optimization/)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
