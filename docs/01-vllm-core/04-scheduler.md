# 第 4 章：Scheduler

## 4.1 本章目标

Scheduler 决定推理引擎每一轮执行哪些请求、处理多少 Token，以及如何在计算预算和 KV Cache 容量之间进行权衡。

本章学习：
- 请求状态和生命周期；
- Waiting 与 Running 请求；
- Token Budget；
- Prefill 与 Decode 调度；
- Chunked Prefill；
- KV Cache 压力与抢占；
- 调度性能指标和实验方法。

## 4.2 Scheduler 的位置

```text
Incoming Requests
       |
       v
Waiting Queue
       |
       v
   Scheduler <---- Running Requests
       |
       +---- Token Budget
       |
       +---- KV Cache availability
       |
       v
Scheduled Model Inputs
       |
       v
Executor / GPU Worker
       |
       v
Model Runner
       |
       v
Execution Results
       |
       v
Update Request States
       |
       +----> Next Scheduling Iteration
```

Scheduler 输出的是本轮执行计划，不直接执行 GPU Kernel。

## 4.3 请求生命周期

一个简化请求生命周期：

```text
NEW
 |
 v
WAITING
 |
 v
RUNNING
 |
 +----> RUNNING (more Decode steps)
 |
 +----> FINISHED
 |
 +----> CANCELLED
 |
 +----> PREEMPTED / WAITING (policy dependent)
```

真实状态机由具体版本实现定义，可能包含更多状态和中间条件。

## 4.4 Waiting 与 Running

- Waiting：请求已经进入系统，但尚未被安排执行；
- Running：请求正在参与推理迭代，可能处于 Prefill 或 Decode 阶段；
- Finished：请求达到停止条件；
- Preempted：请求暂时让出执行资源，后续可能恢复。

Scheduler 需要在新请求接纳和已有请求继续执行之间做选择。

## 4.5 Token Budget

一次调度迭代通常有 Token 工作量预算。Scheduler 根据预算选择请求及其本轮 Token 数量。

简化例子：

```text
Token Budget = 16

Request A: Decode 1 token
Request B: Decode 1 token
Request C: Prefill 8 tokens
Request D: Prefill 6 tokens

Total = 1 + 1 + 8 + 6 = 16
```

这只是说明预算概念的示例。真实 Scheduler 的预算、优先级和计算方式随版本和配置变化。

## 4.6 Prefill 与 Decode 的调度差异

Prefill：
- 一个请求可能有大量尚未处理的 Prompt Token；
- 计算量可能较大；
- 影响 TTFT；
- 需要分配足够 KV Cache 空间。

Decode：
- 每个活跃请求通常每轮新增一个 Token；
- 需要读取历史 KV Cache；
- 影响 TPOT；
- 请求持续时间受输出长度影响。

调度器需要避免长 Prefill 工作持续挤压 Decode 请求，同时也不能让新请求无限等待。

## 4.7 Chunked Prefill

Chunked Prefill 将长 Prompt 拆成多个 Chunk 执行。

例如 Prompt 长度为 8192 Token，Chunk Size 为 1024：

```text
Chunk 0: 0    - 1023
Chunk 1: 1024 - 2047
Chunk 2: 2048 - 3071
...
Chunk 7: 7168 - 8191
```

价值：
- 限制单轮长 Prefill 的工作量；
- 给 Decode 工作留下调度机会；
- 改善不同请求之间的资源分配灵活性。

代价：
- 调度和状态管理更复杂；
- Chunk Size 影响 Kernel 效率；
- 可能增加调度轮次和元数据开销。

## 4.8 KV Cache 容量约束

调度决策不仅受 Token Budget 限制，还受 KV Cache 可用 Block 数量限制。

```text
Scheduler
   |
   +---- Check Token Budget
   |
   +---- Check KV Cache Blocks
   |
   +---- Check Request State
   |
   v
Select Work for This Iteration
```

如果缓存空间不足，系统可能让请求等待，或按策略抢占运行中的请求。具体行为由版本和配置决定。

## 4.9 抢占（Preemption）

抢占是资源压力下暂时让出执行资源的一种策略。

需要考虑：
- 哪个请求适合被抢占；
- 已占用的 KV Block 如何处理；
- 恢复时是否需要重新计算；
- 对 TTFT、TPOT 和尾延迟的影响；
- 是否会导致请求饥饿。

抢占不是免费的。频繁抢占可能降低吞吐量并增加延迟。

## 4.10 简化调度模拟

```python
waiting = [
    {"id": "A", "tokens": 8},
    {"id": "B", "tokens": 5},
    {"id": "C", "tokens": 6},
]

budget = 12
scheduled = []

for request in waiting:
    if request["tokens"] <= budget:
        scheduled.append(request)
        budget -= request["tokens"]

print("Scheduled:", [r["id"] for r in scheduled])
print("Remaining budget:", budget)
```

这是简单的 First-Fit 教学模拟，不代表 vLLM 的真实调度算法。真实实现还需考虑运行中请求、Decode Token、KV Cache、优先级和抢占等因素。

## 4.11 Scheduler 与 Linux CPU Scheduler 的区别

| Linux CPU Scheduler | LLM Scheduler |
|---|---|
| 调度 CPU Task/Thread | 调度推理请求和 Token 工作 |
| 关注 CPU 时间和公平性 | 关注 Token Budget、KV Cache 和延迟 |
| 管理 CPU 执行资源 | 组织 GPU 模型执行 |
| 任务通常是线程或进程 | 一个请求可能跨越多轮执行 |
| 不管理模型 KV Cache | 需要与 KV Cache Manager 协同 |

两者都涉及队列、优先级和资源约束，但调度对象与成本模型不同。

## 4.12 性能指标

- TTFT：首 Token 延迟；
- TPOT：输出 Token 间隔；
- Request Throughput：请求吞吐；
- Output Token Throughput：输出 Token 吞吐；
- Queueing Time：排队时间；
- P50/P95/P99：延迟分位数；
- Preemption Count：抢占次数；
- KV Cache Usage：缓存使用率。

应同时观察吞吐和延迟，避免吞吐提升却让尾延迟显著恶化。

## 4.13 源码阅读入口

```text
vllm/v1/core/sched/scheduler.py
vllm/v1/core/kv_cache_manager.py
vllm/v1/engine/
```

阅读顺序：
1. 请求进入队列；
2. 调度入口；
3. Waiting 和 Running 管理；
4. Token Budget 计算；
5. KV Cache 分配调用；
6. 调度输出构造；
7. 执行结果回传；
8. 请求状态更新和完成处理。

## 4.14 本章总结

Scheduler 是推理运行时的决策中心之一。它在请求队列、Token 工作量、KV Cache 容量和服务延迟目标之间进行权衡。

**Scheduler 决定做什么，Model Runner 组织怎么执行，GPU Kernel 完成具体计算。**

## 4.15 课后练习

1. Scheduler 为什么不能只根据等待队列长度调度？
2. Token Budget 有什么作用？
3. Prefill 和 Decode 的调度特征有什么不同？
4. Chunked Prefill 解决什么问题？
5. KV Cache 不足如何影响请求调度？
6. 抢占可能带来哪些性能代价？
7. 阅读当前版本 Scheduler，画出一次调度迭代的状态变化图。

## 4.16 延伸阅读

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
