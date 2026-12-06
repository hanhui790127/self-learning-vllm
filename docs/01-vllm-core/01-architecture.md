# 第 1 章：vLLM 整体架构

## 1.1 本章目标

本章从系统视角理解 vLLM 的请求处理链路、核心运行时组件及其职责。重点不是记住目录，而是建立从 API 请求到 GPU 执行再到 Token 返回的完整心智模型。

完成本章后，应该能够：
- 描述 vLLM 的主要运行阶段；
- 区分 API Server、Engine Core、Scheduler、Executor、Worker 和 Model Runner；
- 解释 Prefill、Decode 与 KV Cache 的关系；
- 找到 V1 架构中关键源码入口；
- 沿一次请求追踪主要调用链。

## 1.2 vLLM 解决什么问题

大型语言模型推理不仅是执行一次模型 Forward。在线服务需要同时处理多个请求，并协调计算、显存、缓存、调度和通信资源。

典型挑战包括：
- 不同请求的 Prompt 长度和输出长度不同；
- 自回归 Decode 会持续产生新 Token；
- 历史 Key/Value 需要保存在 KV Cache；
- GPU 显存有限，缓存需要动态分配和回收；
- 请求不断到达、完成、取消或等待；
- 多 GPU 场景需要拆分模型计算并进行通信。

vLLM 的核心目标是提高 LLM 推理服务的吞吐量，同时兼顾延迟、显存利用率和服务稳定性。

## 1.3 一次请求的端到端流程

```text
Client
  |
  v
API Server
  |
  v
Tokenizer / Input Processing
  |
  v
Engine Core
  |
  v
Scheduler
  |
  +----> KV Cache allocation / scheduling decision
  |
  v
Executor
  |
  v
GPU Worker
  |
  v
Model Runner
  |
  v
Model Forward
  |
  +----> Attention reads/writes KV Cache
  |
  v
Sampling
  |
  v
Generated Token
  |
  v
Output Processing / Streaming Response
```

这是概念流程。不同版本、执行模式和部署方式可能改变进程边界及具体调用关系。

## 1.4 V1 核心组件

| 组件 | 主要职责 |
|---|---|
| API Server | 接收请求、参数校验、流式返回结果 |
| Engine Core | 管理推理引擎核心状态和调度迭代 |
| Scheduler | 决定本轮执行哪些请求及 Token 工作量 |
| KV Cache Manager | 管理 KV Cache Block 的分配、映射、共享和释放 |
| Executor | 把执行任务分发给 Worker |
| GPU Worker | 管理 GPU 侧执行环境 |
| Model Runner | 准备输入、元数据并驱动模型执行 |
| Attention Backend | 提供具体 Attention 计算实现 |
| Sampling | 根据 Logits 和采样参数选择下一个 Token |

这些职责是理解架构的逻辑划分，不意味着每项职责只由一个类完成。

## 1.5 Prefill 与 Decode

### Prefill

Prefill 处理 Prompt 中尚未计算的 Token。模型对输入序列执行前向计算，并将各层产生的 K/V 写入 KV Cache。

特点：
- 通常一次处理多个 Token；
- 计算并行度较高；
- 长 Prompt 会带来较大的计算和显存访问需求；
- 影响请求的首 Token 等待时间（TTFT）。

### Decode

Prefill 完成后，模型逐步生成 Token。每轮 Decode 通常为每个活跃请求处理一个新 Token，并读取历史 KV Cache。

特点：
- 每轮新增 Token 数较少；
- 需要读取已有上下文的 K/V；
- 生成长度因请求而异；
- 影响后续 Token 生成速度（TPOT）。

## 1.6 Scheduler 与执行迭代

推理引擎通常以迭代方式工作：

1. Scheduler 检查等待和运行中的请求；
2. 根据 Token Budget、KV Cache 容量等约束选择本轮工作；
3. Executor 将任务分发给 Worker；
4. Model Runner 准备 Tensor 和 Attention Metadata；
5. GPU 执行模型计算；
6. 采样得到新 Token；
7. 更新请求状态和缓存资源；
8. 进入下一轮调度。

Scheduler 不是 Linux CPU Scheduler。它调度的是推理请求和 Token 工作，而不是直接给 CPU 线程分配时间片。

## 1.7 V1 源码阅读入口

建议固定一个 vLLM Git Commit 后再阅读，避免 `main` 分支变化导致类名和调用路径不一致。

重点入口：
```text
vllm/v1/engine/
vllm/v1/core/
vllm/v1/core/sched/scheduler.py
vllm/v1/core/kv_cache_manager.py
vllm/v1/executor/
vllm/v1/worker/gpu_worker.py
vllm/v1/worker/gpu_model_runner.py
vllm/model_executor/
```

推荐阅读顺序：
1. 从 Engine Core 初始化开始；
2. 找到 Scheduler 的调度入口；
3. 追踪一次调度输出；
4. 观察 Executor 如何调用 Worker；
5. 追踪 Model Runner 的输入准备和 Forward；
6. 追踪 Token 输出与请求状态更新。

## 1.8 性能指标

| 指标 | 含义 |
|---|---|
| TTFT | Time To First Token，首 Token 延迟 |
| TPOT | Time Per Output Token，输出 Token 平均间隔 |
| Request Throughput | 单位时间完成的请求数 |
| Output Token Throughput | 单位时间生成的输出 Token 数 |
| GPU Utilization | GPU 利用率 |
| KV Cache Usage | KV Cache 资源使用情况 |
| P50/P95/P99 | 延迟分布分位数 |

吞吐量和延迟需要结合请求分布、并发数和到达速率分析，不能只用单一指标判断系统优劣。

## 1.9 本章总结

vLLM 是由请求处理、调度、缓存管理、执行器、Worker、Model Runner 和 GPU Kernel 等部分协同组成的推理系统。

理解整体架构时，始终沿着这条主线：

**请求进入 → 调度决策 → KV Cache 资源准备 → GPU 执行 → Token 生成 → 状态更新。**

## 1.10 课后练习

1. 画出一次请求从 API 到 GPU 再返回 Token 的流程图。
2. Scheduler 与 Model Runner 的职责有什么区别？
3. Prefill 和 Decode 的主要差异是什么？
4. 为什么推理引擎需要 KV Cache Manager？
5. TTFT 与 TPOT 分别反映什么体验？
6. 固定一个 vLLM Commit，找出 Engine Core、Scheduler 和 GPU Model Runner 的实际入口。

## 1.11 延伸阅读

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM GitHub Repository](https://github.com/vllm-project/vllm)
