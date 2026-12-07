# vLLM V1 系统架构与核心源码详细设计（HLD + LLD）

> 面向源码学习、系统设计理解与 AI Inference / AI Infrastructure 技术研究。  
> 目标仓库：<https://github.com/hanhui790127/vllm>  
> 上游仓库：<https://github.com/vllm-project/vllm>  
> 研究范围：vLLM V1 架构、请求执行链路、调度、KV Cache、Worker、Model Runner、Attention 与分布式执行。

---

## 0. 文档说明与源码核验边界

### 0.1 文档目标

本文按照概要设计（HLD）与详细设计（LLD）两个层次组织：

- HLD：说明系统边界、子系统职责、模块依赖和端到端数据流。
- LLD：说明关键模块内部对象、主要函数职责、状态变化、输入输出契约和源码阅读方法。
- 实践：给出在无 NVIDIA GPU 的 CPU-only WSL 环境中可执行的源码分析与小型模拟实验。
- 研究映射：把 Linux 内核、内存管理、进程通信和 RDMA 经验映射到推理引擎问题。

### 0.2 重要的版本与路径说明

vLLM 仍在快速迭代，Fork 的分支、提交和上游主线可能存在差异。本文以 V1 代码组织方式作为分析主线，提供常见源码入口和模块职责，不把未经当前 checkout 核验的函数行号、签名或调用关系伪装成确定事实。

开始阅读前，先在本地仓库执行：

```bash
git remote -v
git branch --show-current
git rev-parse HEAD
git log -1 --oneline
```

检查关键路径：

```bash
ls vllm/v1
find vllm/v1 -maxdepth 3 -type f | sort
```

本文涉及的常见入口包括：

- `vllm/v1/engine/core.py`
- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/kv_cache_manager.py`
- `vllm/v1/executor/`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`
- `vllm/v1/worker/gpu/block_table.py`
- `vllm/v1/attention/`
- `vllm/distributed/`

如果 Fork 中目录或文件名有变化，应以本地 `git ls-files` 和 `rg` 的结果为准。

### 0.3 阅读源码时必须区分的概念

1. **SchedulerOutput 与 ModelRunnerOutput 不是同一对象。** 前者主要描述调度器为执行侧准备的本轮调度结果；后者描述模型执行和采样之后返回的结果。具体字段以当前版本定义为准。
2. **KVCacheManager 不等于 KV Tensor 本身。** 管理器负责逻辑 block 的分配、映射、释放等资源管理；实际 KV 数据存放在 Worker/Model Runner 所管理的设备张量中。
3. **Block Table 不等于 CPU 页表。** 二者都体现间接映射思想，但生命周期、硬件语义、地址转换路径和一致性机制不同。
4. **IPC、ZMQ、Shared Memory、Tensor IPC、NCCL 不是同一种通信。** 它们解决的层次不同，不能统称为“进程间传输 Tensor”。
5. **CUDA Stream 不等于线程。** Stream 表示 GPU 工作的有序执行队列；CPU 线程负责提交或协调工作，两者语义不同。
6. **静态调用关系不等于运行时调用顺序。** 动态分派、异步任务、回调、进程边界和 CUDA Kernel 启动都可能使简单的文本搜索产生误判。

---

# 第一部分：概要设计（HLD）

## 1. vLLM 整体架构

### 1.1 系统定位

vLLM 是面向大语言模型在线推理的高性能执行系统。它不仅负责“加载模型并执行一次前向计算”，还要解决：

- 多个用户请求如何并发进入系统；
- 不同请求的 Prompt 长度和生成长度如何变化；
- Prefill 与 Decode 如何混合调度；
- KV Cache 如何分配、复用和回收；
- GPU Worker 如何执行调度结果；
- 多 GPU、多进程如何协同；
- 如何通过 API 将生成结果持续返回给客户端。

因此，vLLM 的核心问题可以抽象为：

> 在有限的计算资源和显存资源下，如何持续地把多个请求组织成高效率的模型执行批次，同时保证请求状态和 KV Cache 资源状态正确。

### 1.2 总体分层

可以将系统划分为六个逻辑层：

| 层次 | 主要职责 | 典型模块 |
|---|---|---|
| 接入层 | HTTP、OpenAI API、流式输出 | API Server、OpenAI Protocol |
| 输入处理层 | Tokenization、参数规范化、请求对象构造 | Input Processor、Renderer、Tokenizer |
| 引擎控制层 | 请求生命周期、调度循环、输出分发 | AsyncLLM、Engine Core |
| 资源调度层 | Batch 组成、Token Budget、KV Block 管理 | Scheduler、KVCacheManager |
| 执行层 | 进程/设备执行、模型前向、采样 | Executor、Worker、Model Runner |
| 算子与通信层 | Attention、Kernel、TP/PP、Collective | Attention Backend、CUDA、NCCL |

### 1.3 总体架构图

```mermaid
flowchart TB
    C[Client / SDK] --> API[API Server]
    API --> IP[Input Processing]
    IP --> TOK[Tokenizer / Renderer]
    TOK --> ER[Engine Request]
    ER --> EC[Engine Core]

    subgraph Control Plane[控制与调度平面]
      EC --> SCH[Scheduler]
      SCH <--> KVM[KV Cache Manager]
      SCH --> SO[Scheduler Output]
    end

    subgraph Execution Plane[模型执行平面]
      SO --> EX[Executor]
      EX --> WP[Worker Process]
      WP --> MR[GPU Model Runner]
      MR --> ATT[Attention Backend]
      MR --> MODEL[Model Forward]
      MODEL --> SAMPLE[Sampler]
    end

    SAMPLE --> MRO[Model Runner Output]
    MRO --> EC
    EC --> OUT[Output Processing]
    OUT --> API
    API --> C

    KVM -. logical block mapping .-> MR
    EX <--> DIST[Distributed Communication]
    DIST <--> WP
```

### 1.4 控制平面与执行平面

**控制平面**主要回答：

- 当前有哪些请求？
- 哪些请求等待执行？
- 本轮执行哪些请求？
- 每个请求本轮处理多少 Token？
- KV Cache 是否有足够空间？
- 是否需要抢占、延迟或释放资源？

**执行平面**主要回答：

- 本轮输入 Tensor 是什么？
- 每个序列的 Token 和位置如何组织？
- Block Table 如何映射到 KV Cache？
- 使用哪个 Attention Backend？
- 如何执行模型前向和采样？
- 如何把执行结果交回控制平面？

这两部分通过结构化的调度输入和执行输出衔接，而不是由 Scheduler 直接执行 GPU Kernel。

### 1.5 Prefill 与 Decode

| 维度 | Prefill | Decode |
|---|---|---|
| 输入 | 用户 Prompt 的多个 Token | 通常是上一步生成的 Token |
| 主要计算 | 对 Prompt 序列进行模型计算 | 逐步生成后续 Token |
| KV Cache | 建立并写入 Prompt 对应的 KV | 读取历史 KV，并写入新 Token 的 KV |
| 序列长度 | 一次可能处理较多 Token | 每步通常处理每序列一个或少量 Token |
| 性能关注 | 计算吞吐、长序列效率 | 单步延迟、并发请求吞吐、访存效率 |

在线推理系统不能简单地把 Prefill 和 Decode 当成两个互不相关的程序。调度器需要在两类工作之间分配计算预算，并结合 KV Cache 容量和请求状态做决策。

### 1.6 一次请求的端到端流程

```mermaid
sequenceDiagram
    participant U as Client
    participant A as API Server
    participant P as Input Processor
    participant E as Engine Core
    participant S as Scheduler
    participant K as KV Cache Manager
    participant X as Executor/Worker
    participant M as Model Runner
    participant O as Output Processor

    U->>A: HTTP 请求 / Prompt
    A->>P: 校验参数、规范化输入
    P->>P: Tokenize / 构造请求对象
    P->>E: Add request
    E->>S: 请求进入调度队列
    loop 每轮 Engine Step
        E->>S: Schedule
        S->>K: 申请/检查 KV Blocks
        K-->>S: Block 分配结果
        S-->>E: SchedulerOutput
        E->>X: 执行本轮调度
        X->>M: 准备输入并执行模型
        M->>M: Forward + Attention + Sampling
        M-->>X: 执行结果
        X-->>E: ModelRunnerOutput
        E->>S: 更新请求与调度状态
        E->>O: 处理生成 Token
        O-->>A: 增量输出
        A-->>U: SSE / HTTP Response
    end
```

图中是逻辑时序。实际实现可能有异步队列、进程通信、批次合并和输出缓冲；应通过当前版本代码确认具体路径。

---

## 2. 子系统与源码目录映射

| 子系统 | 主要职责 | 建议源码入口 |
|---|---|---|
| API Server | HTTP 接口、请求校验、流式响应 | `vllm/entrypoints/` |
| OpenAI API | Chat/Completion 等协议适配 | `vllm/entrypoints/openai/` |
| 输入处理 | Prompt、Tokenizer、参数转换 | `vllm/v1/engine/`、`vllm/entrypoints/` |
| Engine Core | 请求生命周期和执行循环 | `vllm/v1/engine/core.py` |
| Scheduler | 请求调度和批次构建 | `vllm/v1/core/sched/scheduler.py` |
| KV Cache 管理 | Block 分配、映射、释放 | `vllm/v1/core/kv_cache_manager.py` |
| Executor | 将调度任务派发到执行进程 | `vllm/v1/executor/` |
| GPU Worker | 设备初始化和模型执行环境 | `vllm/v1/worker/gpu_worker.py` |
| Model Runner | 输入准备、前向执行、采样 | `vllm/v1/worker/gpu/model_runner.py` |
| Block Table | 逻辑 Block 到物理 KV Block 的映射 | `vllm/v1/worker/gpu/block_table.py` |
| Attention | Attention Backend 与元数据 | `vllm/v1/attention/` |
| Distributed | 并行状态和通信组 | `vllm/distributed/` |

> 目录是定位入口，不代表所有功能只存在于该目录。实际功能可能分布在公共库、平台插件、模型实现、算子注册和 C++/CUDA 扩展中。

## 3. 核心对象与模块契约

### 3.1 SchedulerOutput

逻辑职责：

- 描述 Scheduler 本轮选择的请求；
- 描述各请求本轮需要处理的 Token 数量或相关调度信息；
- 携带执行侧准备所需的元数据；
- 传递 KV Block 映射或相关调度结果。

具体字段应从当前 Fork 的 `SchedulerOutput` 定义处确认。

### 3.2 ModelRunnerOutput

逻辑职责：

- 表示本轮模型执行和采样后的结果；
- 携带请求对应的生成 Token 或执行状态；
- 供 Engine Core 更新请求状态并生成对外输出。

它不是 Scheduler 的调度计划，也不应与 `SchedulerOutput` 混为一谈。

### 3.3 三类状态需要分开

| 状态类型 | 例子 | 主要维护者 |
|---|---|---|
| 请求状态 | waiting、running、finished、cancelled | Engine Core / Scheduler |
| KV 资源状态 | free、allocated、cached、referenced | KV Cache 管理模块 |
| 执行状态 | idle、running、failed、stopped | Executor / Worker |

一个请求完成，不代表所有相关资源在同一条语句中立即完成释放；异步执行、Prefix Cache 和共享引用都可能影响资源回收时机。

---

# 第二部分：详细设计（LLD）

## 4. 第 02 章：多进程与部署架构

### 4.1 设计目标

多进程执行架构主要用于隔离控制逻辑与设备执行逻辑，并支持多 GPU、多 Worker 的扩展。需要解决：

- Worker 的启动、初始化和退出；
- 主进程与 Worker 的命令分发；
- 执行结果返回；
- 异常、超时和进程退出检测；
- 大对象或 Tensor 数据的高效传递；
- 多进程与多 GPU 之间的协调。

### 4.2 逻辑结构

```mermaid
flowchart TB
    EC[Engine Core Process] --> ME[Multiproc Executor]
    ME --> H1[Worker Process Handle 0]
    ME --> H2[Worker Process Handle 1]
    ME --> HN[Worker Process Handle N]

    H1 --> W1[Worker 0]
    H2 --> W2[Worker 1]
    HN --> WN[Worker N]

    W1 --> G1[GPU Model Runner]
    W2 --> G2[GPU Model Runner]
    WN --> GN[GPU Model Runner]

    ME -. control messages .-> Z[IPC / ZMQ / Pipes]
    W1 -. status .-> P[Ready / Death Signals]
    W2 -. status .-> P
    WN -. status .-> P
    W1 <--> N[NCCL / Distributed Collective]
    W2 <--> N
    WN <--> N
```

### 4.3 关键组件职责

| 组件 | 职责 | 阅读重点 |
|---|---|---|
| MultiprocExecutor | 管理多进程执行器，统一派发与收集结果 | 初始化、执行入口、关闭流程 |
| Worker Process | 承载具体设备执行环境 | 进程入口、初始化顺序 |
| WorkerProcHandle | 主进程侧 Worker 句柄或代理 | 请求发送、结果接收、异常传播 |
| FutureWrapper | 对异步结果或 Future 做封装 | 等待、异常和超时语义 |
| Ready Pipe | 通知 Worker 已完成启动准备 | 启动同步 |
| Death Pipe | 监测 Worker 进程退出 | 故障检测 |
| Shared Memory | 共享大块内存数据 | 生命周期、同步和清理 |
| ZMQ / IPC | 进程间控制消息或数据通信 | Socket 类型、消息格式 |
| Tensor IPC | 共享或传递 Tensor 底层存储 | 句柄、设备、生命周期 |
| NCCL | GPU 间 collective 通信 | Process Group、Rank、通信操作 |

注意：以上机制并非每种部署模式都同时启用。具体选择取决于 Executor、平台、配置和版本。

### 4.4 Worker 生命周期

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Starting
    Starting --> Initializing
    Initializing --> Ready
    Ready --> Running
    Running --> Ready
    Ready --> Stopping
    Running --> Failed
    Starting --> Failed
    Initializing --> Failed
    Failed --> Stopping
    Stopping --> Exited
    Exited --> [*]
```

### 4.5 启动流程分析

建议在 Fork 中搜索：

```bash
rg -n "class MultiprocExecutor|WorkerProc|WorkerProcHandle" vllm
rg -n "ready.*pipe|death.*pipe|FutureWrapper" vllm
rg -n "SharedMemory|zmq|ipc://" vllm
```

按以下顺序核验：

1. Executor 在哪里创建 Worker；
2. Worker 子进程的入口函数是什么；
3. 初始化配置如何传入子进程；
4. Ready 信号由谁发送、谁等待；
5. Worker 如何暴露执行接口；
6. 主进程如何判断执行完成；
7. Worker 异常如何向上层传播；
8. 关闭时如何停止子进程并释放 IPC 资源。

### 4.6 通信机制的边界

| 机制 | 典型用途 | 不应误解为 |
|---|---|---|
| Pipe | 小型控制信号、进程同步 | 高吞吐 Tensor 总线 |
| ZMQ | 消息传递和请求/响应 | GPU collective |
| Shared Memory | 共享主机内存区域 | 自动保证数据一致性的数据库 |
| Tensor IPC | 共享设备 Tensor 存储或句柄 | 任意设备之间都可直接访问 |
| NCCL | GPU 集合通信 | 通用 HTTP/IPC 服务 |
| CUDA Stream | GPU 命令执行顺序 | CPU 线程或进程 |

### 4.7 CPU-only 实践

在无 GPU 环境中，仍然可以：

- 阅读 Executor 的进程创建与退出逻辑；
- 编写 multiprocessing 的生产者/消费者实验；
- 验证 Pipe、Queue、Shared Memory 的数据传递；
- 模拟 Worker Ready、Failed、Exited 状态；
- 分析超时、异常和清理路径。

不能在 CPU-only 环境中据此证明 NCCL、CUDA IPC 或 GPU Tensor IPC 的实际性能。

---

## 5. 第 03 章：HTTP API 与输入处理

### 5.1 设计目标

API 层将外部协议转换为内部 Engine 请求，并把内部生成结果转换成 HTTP 响应或流式事件。

核心工作：

1. 接收 HTTP 请求；
2. 校验模型名、Prompt、采样参数；
3. 处理文本或多模态输入；
4. Tokenize；
5. 构造内部请求对象；
6. 提交给 Engine；
7. 接收增量输出；
8. 编码为 SSE 或普通响应；
9. 处理取消、断连和异常。

### 5.2 逻辑数据流

```mermaid
flowchart LR
    HTTP[HTTP Request] --> VALID[Request Validation]
    VALID --> NORM[Normalize Input]
    NORM --> TOK[Tokenizer]
    TOK --> PARAM[Sampling Parameters]
    PARAM --> REQ[EngineCoreRequest]
    REQ --> ASYNC[AsyncLLM / Engine Client]
    ASYNC --> STREAM[Output Stream]
    STREAM --> SSE[SSE Encoder]
    SSE --> CLIENT[HTTP Client]
```

### 5.3 主要模块

| 模块 | 主要职责 |
|---|---|
| OpenAI Handler | 实现兼容的 Chat/Completion API |
| Request Model | 请求字段校验和默认值 |
| Input Processor | 文本/多模态输入规范化 |
| Renderer | Prompt 模板和消息格式转换 |
| Tokenizer | 文本与 Token ID 转换 |
| Sampling Params | temperature、top_p、max_tokens 等参数 |
| AsyncLLM | 面向异步调用的 Engine 接口 |
| Output Processor | 将 Token、Finish Reason 等转换为 API 输出 |
| SSE | 持续推送增量生成内容 |

### 5.4 请求对象的边界

不要把 HTTP 请求对象直接等同于 Engine 内部请求对象。中间通常存在协议对象、规范化对象和内部请求对象等转换阶段。

重点核验：

- 请求 ID 在哪里生成；
- Prompt 是字符串还是 Token ID；
- Sampling 参数如何转换；
- `max_tokens` 等参数如何规范化；
- 请求何时进入 Engine；
- 客户端断连后如何触发取消；
- 流式输出如何区分 Token 增量和最终结束事件。

### 5.5 SSE 流式输出

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API
    participant E as Engine
    C->>A: POST /v1/chat/completions
    A->>E: submit request
    loop token generation
        E-->>A: incremental output
        A-->>C: data: delta
    end
    E-->>A: finished
    A-->>C: finish event / [DONE]
```

实际协议细节以当前 API 实现为准。应检查错误响应、断连、取消和结束标志的实现。

### 5.6 源码检索

```bash
rg -n "AsyncLLM|EngineCoreRequest|InputProcessor" vllm
rg -n "StreamingResponse|text/event-stream|SSE" vllm/entrypoints
rg -n "tokenize|Tokenizer|SamplingParams" vllm
```

### 5.7 CPU-only 实践

可以构造一个最小 HTTP 服务，模拟：

- 请求字段校验；
- Prompt 转 Token ID；
- 内部请求对象构造；
- 生成 Token 序列；
- SSE 增量返回；
- 客户端取消和异常返回。

这能帮助理解 API 与 Engine 的边界，但不能替代真实模型推理测试。

---

## 6. 第 04 章：Engine Core

### 6.1 职责

Engine Core 是请求管理与执行调度之间的核心协调层。它通常负责：

- 接收新请求；
- 将请求交给 Scheduler 管理；
- 驱动调度步骤；
- 将 SchedulerOutput 交给 Executor；
- 接收 ModelRunnerOutput；
- 更新请求状态；
- 产生对上层可见的输出；
- 处理取消、错误和关闭。

### 6.2 典型入口

`vllm/v1/engine/core.py`

应从类定义和初始化函数开始，再追踪请求添加、调度、执行和输出更新路径。

### 6.3 逻辑主循环

```mermaid
flowchart TD
    A[Receive new requests] --> B[Add requests to Scheduler]
    B --> C[Scheduler.schedule]
    C --> D{Has work?}
    D -- No --> E[Wait / poll / process control]
    E --> C
    D -- Yes --> F[Build SchedulerOutput]
    F --> G[Executor.execute]
    G --> H[Receive ModelRunnerOutput]
    H --> I[Update Scheduler and request states]
    I --> J[Emit outputs]
    J --> K{Shutdown?}
    K -- No --> C
    K -- Yes --> L[Cleanup]
```

### 6.4 伪代码（概念性）

```python
while not shutting_down:
    process_new_requests()
    process_cancellations()

    scheduler_output = scheduler.schedule()

    if scheduler_output.has_work:
        model_output = executor.execute(scheduler_output)
        scheduler.update_from_output(model_output)
        publish_outputs(model_output)
    else:
        wait_for_events()
```

以上是概念性流程，不是对当前版本源码的逐行复刻。真实实现可能将等待、执行和输出拆分成异步任务。

### 6.5 重点阅读问题

1. Engine Core 的对象由谁创建？
2. Scheduler 和 Executor 在初始化阶段如何注入？
3. 请求从 API 进入 Engine 的调用入口是什么？
4. Engine Core 是否在独立进程运行？
5. 一轮调度与一轮执行如何配对？
6. 执行是否同步等待，还是通过 Future/队列异步返回？
7. 请求取消如何通知 Scheduler？
8. Worker 失败后 Engine 如何处理受影响请求？
9. 输出如何返回 API 层？

### 6.6 检索命令

```bash
rg -n "class EngineCore|def .*step|schedule\\(|execute_model|update_from_output" vllm/v1
rg -n "add_request|abort_request|shutdown|shutdown_event" vllm/v1/engine
```

---

## 7. 第 05 章：Scheduler

### 7.1 设计目标

Scheduler 决定每一轮让哪些请求进入执行批次，以及每个请求本轮处理多少 Token。它需要同时考虑：

- 请求等待时间；
- Prefill 和 Decode 的混合；
- 最大 Batch Token 数；
- 最大并发序列数；
- KV Cache 可用 Block；
- Prefix Cache 命中；
- 请求优先级或调度策略；
- 抢占和恢复。

### 7.2 典型入口

`vllm/v1/core/sched/scheduler.py`

### 7.3 请求队列与状态

不同版本的内部队列名称和结构可能变化。阅读时重点识别以下语义：

- waiting：尚未进入运行态的请求；
- running：当前参与执行的请求；
- kv_holding_waiting：因 KV 资源或相关条件等待的请求（若当前版本存在该状态）；
- async_kv_waiting：因异步 KV 传输或相关依赖等待的请求（若当前版本存在该状态）；
- finished / aborted：已完成或被取消的请求。

不要仅凭变量名推断状态转换；应追踪入队、出队和状态赋值位置。

### 7.4 Token Budget

Scheduler 不能只按请求数做批处理。一个请求可能需要处理很多 Prompt Token，另一个请求可能只需要 Decode 一个 Token。

可将本轮 Token Budget 抽象为：

\[
B_{\text{remaining}} = B_{\text{total}} - \sum_i T_i
\]

其中：

- \(B_{\text{total}}\)：本轮允许处理的 Token 总预算；
- \(T_i\)：已为第 \(i\) 个请求分配的本轮 Token 数；
- \(B_{\text{remaining}}\)：剩余预算。

真实调度还要考虑序列上限、KV 容量、模型约束和调度策略。

### 7.5 Prefill 与 Decode 调度示意

```mermaid
flowchart TD
    A[Scheduler Step] --> B[Inspect running requests]
    B --> C[Schedule decode tokens]
    C --> D[Compute remaining token budget]
    D --> E[Inspect waiting requests]
    E --> F[Check KV capacity]
    F --> G{Can allocate?}
    G -- Yes --> H[Schedule prefill tokens]
    G -- No --> I[Wait / defer / preempt]
    H --> J[Build batch metadata]
    I --> J
    J --> K[SchedulerOutput]
```

这只是说明调度决策的典型维度，不意味着所有版本都严格按图中顺序执行。

### 7.6 KV Slot 分配与抢占

Scheduler 通常需要与 KV Cache 管理器协作，判断一个请求能否获得所需 Block。常见决策包括：

- 当前请求能否继续；
- 是否能为新请求分配 Block；
- 是否需要延迟请求；
- 是否需要抢占已有请求；
- 被抢占请求如何保留或重建状态；
- 何时释放已经不再需要的 Block。

检索：

```bash
rg -n "allocate_slots|preempt|schedule|token_budget" vllm/v1/core/sched
rg -n "waiting|running|finished|aborted" vllm/v1/core/sched
```

### 7.7 SchedulerOutput 生成

调度器将内部决策编码为执行侧可理解的数据结构。需要确认：

- 请求 ID；
- 本轮 Token 数；
- 输入 Token 或相关索引；
- Sequence/Position 信息；
- Block Table 或 Block 映射；
- 是否包含采样参数；
- 是否有异步执行相关标记。

字段必须以 Fork 当前版本为准。

### 7.8 CPU-only Scheduler 模拟器

可以独立实现一个离散事件模拟器，不加载真实模型：

```python
class Request:
    def __init__(self, request_id, prompt_tokens, max_new_tokens):
        self.request_id = request_id
        self.prompt_remaining = prompt_tokens
        self.generated = 0
        self.max_new_tokens = max_new_tokens

    @property
    def finished(self):
        return (
            self.prompt_remaining == 0
            and self.generated >= self.max_new_tokens
        )

def schedule_one_step(requests, token_budget):
    batch = []
    remaining = token_budget

    for req in requests:
        if req.finished or remaining <= 0:
            continue

        if req.prompt_remaining > 0:
            n = min(req.prompt_remaining, remaining)
            req.prompt_remaining -= n
        else:
            n = 1
            req.generated += 1

        remaining -= n
        batch.append((req.request_id, n))

    return batch
```

这个实验用于理解预算分配，不是 vLLM Scheduler 的复刻，也没有模拟 KV Cache、抢占和真实调度策略。

---

## 8. 第 06 章：KV Cache 管理

### 8.1 为什么需要 KV Cache

Transformer 在自回归生成中，每一步都需要访问历史 Token 的 Key/Value。若每一步都重新计算历史 Token 的 K/V，计算会大量重复。

KV Cache 将已计算的 K/V 保存下来，使 Decode 阶段可以复用历史结果。

KV Cache 的容量会随着以下因素增长：

- 并发请求数；
- Prompt 长度；
- 已生成 Token 数；
- 模型层数；
- KV Heads 数；
- Head Dimension；
- 数据类型；
- Block Size。

粗略估算单 Token KV 字节数：

\[
M_{\text{token}} =
2 \times L \times H_{kv} \times D_h \times S
\]

其中：

- \(L\)：Transformer 层数；
- \(H_{kv}\)：KV Head 数；
- \(D_h\)：每个 Head 的维度；
- \(S\)：每个元素字节数；
- 系数 2 表示 Key 和 Value。

实际布局、量化、分组、并行切分和对齐方式会影响最终占用。

### 8.2 典型入口

`vllm/v1/core/kv_cache_manager.py`

同时需要阅读 Worker 侧 Block Table 与 KV Tensor 初始化代码，不能只看 Manager 就认为已经理解 KV Cache 的物理存储。

### 8.3 关键概念

| 概念 | 逻辑职责 |
|---|---|
| KVCacheManager | 管理请求级 KV Cache 资源 |
| KVCacheBlock | 表示一个逻辑 Cache Block |
| KVCacheBlocks | 表示一组 Block 或分配结果 |
| Coordinator | 协调不同 Cache Group 或管理器 |
| Single Type Manager | 管理某一类 Cache Block |
| Block Table | 请求逻辑序列到物理 Block 的映射 |
| Prefix Cache | 对相同前缀计算结果进行复用 |
| KV Tensor | 实际保存 K/V 数据的设备张量 |

这些名称在不同版本中可能有调整，具体类结构以当前仓库为准。

### 8.4 逻辑架构

```mermaid
flowchart TB
    SCH[Scheduler] --> KVM[KVCacheManager]
    KVM --> CO[Coordinator]
    CO --> STM[Single Type Manager]
    STM --> POOL[KV Block Pool]
    KVM --> REF[Reference / Refcount Logic]
    KVM --> PC[Prefix Cache Lookup]
    POOL --> ALLOC[Block Allocation]
    ALLOC --> BT[Block Mapping Result]
    BT --> RUNNER[GPU Model Runner]
    RUNNER --> TABLE[Device-side / Runner Block Table]
    TABLE --> KV[KV Tensor Storage]
```

### 8.5 分配与释放流程

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant K as KVCacheManager
    participant P as Block Pool
    participant R as Model Runner

    S->>K: request slots / blocks
    K->>P: allocate free blocks
    P-->>K: allocated block IDs
    K-->>S: KVCacheBlocks / mapping
    S->>R: SchedulerOutput
    R->>R: use block table to address KV tensors
    R-->>S: execution result (through Engine path)
    S->>K: free / release when eligible
    K->>P: return reusable blocks
```

### 8.6 Block Table 与 Linux 页表类比

| vLLM 概念 | 操作系统类比 | 类比价值 | 不能混同之处 |
|---|---|---|---|
| KV Block | Page | 固定粒度资源单元 | 内容和硬件语义不同 |
| Block Pool | Physical Page Pool | 管理可用资源 | 资源管理策略不同 |
| Block Table | Page Table | 间接映射 | 不承担 CPU MMU 地址转换 |
| Block Allocation | Page Allocation | 资源分配 | 生命周期由推理请求驱动 |
| Prefix Cache | 可复用缓存 | 减少重复工作 | 不是普通文件页缓存 |

这个类比非常适合用来理解“逻辑连续序列如何映射到非连续物理块”，但必须明确它不是操作系统页表的直接实现。

### 8.7 Prefix Caching

Prefix Cache 的核心思路是：如果不同请求具有相同的前缀，并且缓存键和模型执行条件满足复用要求，那么系统可以复用已计算的前缀 KV，而不必重复计算。

分析时需要确认：

- Prefix Hash 如何生成；
- Hash 是否包含模型、LoRA、位置编码等必要上下文；
- Block 如何进入缓存；
- 引用计数如何维护；
- 缓存淘汰策略是什么；
- 命中后如何把 Block 映射到新请求；
- 共享 Block 是否只读；
- 请求结束时如何避免提前释放共享资源。

### 8.8 KV Cache 与 RDMA / KV Transfer

KV Cache 的分布式传输可以支持 Prefill/Decode 分离或跨节点 KV 迁移。需要研究：

- KV Block 的序列化与布局；
- 目标节点的 Block 分配；
- 网络传输元数据；
- 传输完成通知；
- 数据一致性与失败恢复；
- RDMA 注册内存与 DMA 生命周期；
- NCCL 与专用 KV Transfer 通道的职责边界。

RDMA 不是“把 KV Cache 自动搬到远端”的开关。它只提供低开销数据传输能力，仍需要上层协议、资源管理和正确性机制。

### 8.9 CPU-only Block Allocator 实验

实现固定大小 Block 池，测试分配、释放、引用计数和碎片情况：

```python
class BlockPool:
    def __init__(self, capacity):
        self.free = list(range(capacity))
        self.refs = {}

    def allocate(self, count):
        if count > len(self.free):
            return None
        blocks = [self.free.pop() for _ in range(count)]
        for block in blocks:
            self.refs[block] = 1
        return blocks

    def acquire(self, block):
        if block not in self.refs:
            raise KeyError(block)
        self.refs[block] += 1

    def release(self, block):
        if block not in self.refs:
            raise KeyError(block)
        self.refs[block] -= 1
        if self.refs[block] == 0:
            del self.refs[block]
            self.free.append(block)
```

可进一步加入 Prefix Cache、淘汰策略、并发锁和分配失败统计。

---

## 9. 第 07 章：Executor 与 GPU Worker

### 9.1 设计目标

Executor 负责把 Engine/Scheduler 的执行请求交给一个或多个 Worker。Worker 负责准备运行环境并执行模型相关工作。

主要职责：

- 设备发现与初始化；
- Worker 进程启动；
- 模型权重加载；
- KV Cache 初始化；
- 并行组初始化；
- 执行命令接收；
- 调用 Model Runner；
- 执行结果返回；
- 异常与资源清理。

### 9.2 典型源码入口

- `vllm/v1/executor/`
- `vllm/v1/worker/gpu_worker.py`
- `vllm/v1/worker/gpu/model_runner.py`

### 9.3 执行层结构

```mermaid
flowchart TB
    EC[Engine Core] --> EX[Executor]
    EX --> WP[Worker Process]
    WP --> GW[GPU Worker]
    GW --> INIT[Device / Distributed Init]
    GW --> LOAD[Load Model]
    GW --> KV[Initialize KV Cache]
    GW --> MR[GPU Model Runner]
    MR --> FWD[Model Forward]
    FWD --> ATT[Attention / Kernels]
    MR --> SMP[Sampling]
    SMP --> RES[Runner Result]
    RES --> WP
    WP --> EX
    EX --> EC
```

### 9.4 初始化顺序

阅读 Worker 初始化时建议整理出真实依赖顺序：

1. 解析设备与执行配置；
2. 设置进程环境；
3. 初始化分布式通信；
4. 选择设备；
5. 加载模型结构和权重；
6. 探测或配置可用显存；
7. 分配 KV Cache；
8. 初始化 Model Runner；
9. 准备 Attention Backend 和相关 Kernel；
10. 报告 Worker Ready。

不同执行模式下，顺序可能不同。

### 9.5 Model Loading 与 KV Cache 初始化的边界

模型权重和 KV Cache 是两类不同的显存资源：

- 模型权重在请求之间共享；
- KV Cache 随请求的 Prefill/Decode 动态使用；
- Model Runner 管理输入缓冲区、执行状态和部分运行时元数据；
- KV Cache Manager 管理逻辑 Block 资源；
- 设备侧张量承载实际 KV 数据。

分析显存预算时，不应只计算模型权重，还应考虑 KV Cache、激活、临时工作区、CUDA Graph、通信缓冲区和碎片。

### 9.6 CPU-only 阅读重点

即使没有 GPU，也可以分析：

- Worker 进程生命周期；
- 初始化依赖；
- 配置传播；
- 模型加载抽象；
- 设备接口；
- 异常处理；
- Worker 与 Executor 的调用契约。

需要真实 GPU 才能验证的部分包括 CUDA Kernel、显存分配行为、CUDA Graph 性能和多 GPU 通信性能。

---

## 10. 第 08 章：Model Runner

### 10.1 设计目标

Model Runner 是执行侧的关键组件，负责将 Scheduler 提供的批次信息转化为模型可执行的输入，并完成前向计算和采样。

典型职责：

- 组织 Token ID；
- 组织 Position ID；
- 维护批次输入缓冲区；
- 构造 Sequence 长度和索引信息；
- 更新 Block Table；
- 构造 Attention Metadata；
- 执行模型 Forward；
- 执行 Sampling；
- 返回执行结果。

### 10.2 典型入口

`vllm/v1/worker/gpu/model_runner.py`

### 10.3 输入到执行的流程

```mermaid
flowchart TD
    SO[SchedulerOutput] --> IB[InputBatch Update]
    IB --> TOK[Input Token IDs]
    IB --> POS[Position IDs]
    IB --> SEQ[Sequence Metadata]
    IB --> BT[Block Table]
    TOK --> META[Attention Metadata Builder]
    POS --> META
    SEQ --> META
    BT --> META
    META --> FWD[Model Forward]
    FWD --> LOGITS[Logits]
    LOGITS --> SAMPLE[Sampler]
    SAMPLE --> OUT[ModelRunnerOutput]
```

### 10.4 关键对象

| 对象/概念 | 作用 |
|---|---|
| InputBatch | 组织当前执行批次的请求输入 |
| InputBuffers | 存放或复用输入相关缓冲区 |
| BlockTables | 为每个序列提供 KV Block 映射 |
| Attention Metadata | 描述 Attention 执行所需的序列和缓存信息 |
| Model Forward | 执行模型层计算 |
| Logits | 输出 Token 的未归一化分数 |
| Sampler | 根据采样参数选择 Token |
| ModelRunnerOutput | 返回本轮执行结果 |

### 10.5 Attention Metadata 为什么重要

Attention Kernel 不能只拿到一个 Token Tensor 就完成计算。它还需要知道：

- Query 长度；
- Key/Value 的有效长度；
- 每个序列的边界；
- Block Table；
- Slot Mapping；
- 位置编码相关信息；
- Prefill/Decode 模式；
- Attention Backend 特定参数。

这些元数据决定 Kernel 如何找到正确的历史 KV 数据并执行计算。

### 10.6 CUDA Graph

CUDA Graph 的目的之一是减少重复提交大量 GPU 操作时的 CPU 启动开销。它适合执行结构较稳定、可复用的计算图。

研究时需要确认：

- 哪些 Batch Size 或形状可以捕获；
- 图捕获时输入地址如何管理；
- 动态形状如何处理；
- 哪些操作不能被捕获；
- Graph Replay 的输入缓冲区如何更新；
- 图模式与 eager 模式如何切换；
- 捕获失败时如何回退。

没有 GPU 时可以阅读代码路径和配置逻辑，但不能据此测量 Graph Replay 的真实收益。

### 10.7 检索命令

```bash
rg -n "class GPUModelRunner|InputBatch|AttentionMetadata" vllm/v1/worker
rg -n "BlockTable|block_table|slot_mapping" vllm/v1
rg -n "cuda_graph|CUDAGraph|capture|replay" vllm
```

---

## 11. 第 09 章：Attention 与 Kernel

### 11.1 设计目标

Attention 层负责在不同硬件、数据布局和序列形态下执行注意力计算。高性能推理往往需要针对 Prefill、Decode、Paged KV Cache、不同 Head 配置选择不同 Kernel 或 Backend。

### 11.2 典型组件

- Attention Backend 接口；
- Backend 注册和选择逻辑；
- Attention Metadata；
- FlashAttention 类实现；
- FlashInfer 类实现；
- Triton Kernel；
- PyTorch Operator；
- C++/CUDA 扩展；
- 平台相关实现。

实际支持情况取决于版本、平台、模型结构和安装依赖。

### 11.3 逻辑调用关系

```mermaid
flowchart TB
    MR[Model Runner] --> AM[Attention Metadata]
    MR --> LAYER[Attention Layer]
    LAYER --> SELECT[Backend Selection]
    SELECT --> FA[FlashAttention Backend]
    SELECT --> FI[FlashInfer Backend]
    SELECT --> TR[Triton Backend]
    FA --> KERNEL[GPU Kernel]
    FI --> KERNEL
    TR --> KERNEL
    KERNEL --> KV[KV Cache Tensor]
    KERNEL --> OUT[Attention Output]
```

### 11.4 必须理解的元数据

| 元数据 | 用途 |
|---|---|
| Query Start / Length | 确定每个请求 Query 范围 |
| Sequence Length | 确定历史上下文长度 |
| Block Table | 定位 KV Cache Block |
| Slot Mapping | 确定新 KV 写入位置 |
| Context Length | 区分 Prefill/Decode 的上下文 |
| Dtype / Head Shape | 决定 Kernel 数据类型与形状 |
| Backend Metadata | 适配特定 Kernel 的输入格式 |

字段名应以当前 Backend 接口为准。

### 11.5 Python 到 Kernel 的调用链

典型层次可以抽象为：

```text
Model Runner
  -> Model / Attention Layer
    -> Attention Backend Interface
      -> Backend-specific implementation
        -> PyTorch operator / custom op
          -> C++ binding
            -> CUDA / Triton kernel
```

不要假设每条路径都经过完全相同的层次。有些实现会直接调用 Triton，有些经由自定义算子，有些会调用外部库。

### 11.6 CPU-only 数学验证

可以用 PyTorch CPU 或 NumPy 实现简化 Attention：

\[
Attention(Q,K,V)=softmax\left(\frac{QK^T}{\sqrt{d}}\right)V
\]

示例：

```python
import torch
import math

def attention(q, k, v):
    scores = q @ k.transpose(-2, -1)
    scores = scores / math.sqrt(q.shape[-1])
    probs = torch.softmax(scores, dim=-1)
    return probs @ v

q = torch.randn(2, 4, 8)
k = torch.randn(2, 6, 8)
v = torch.randn(2, 6, 8)

out = attention(q, k, v)
print(out.shape)
```

这个实验用于理解张量形状和数学过程，不包含 PagedAttention 的 Block Table 寻址，也不代表 vLLM 的实际 Kernel 实现。

---

## 12. 第 10 章：Distributed 与多 GPU 推理

### 12.1 设计目标

当单 GPU 无法容纳模型或无法满足吞吐要求时，需要通过并行策略将模型、请求或计算分布到多个设备或节点。

### 12.2 常见并行方式

| 并行方式 | 核心思想 | 主要关注 |
|---|---|---|
| Tensor Parallelism (TP) | 将张量计算切分到多个设备 | Collective 通信与切分布局 |
| Pipeline Parallelism (PP) | 将模型层分配到不同设备 | Pipeline Stage 与气泡 |
| Data Parallelism (DP) | 多副本处理不同请求 | 请求路由和负载均衡 |
| Expert Parallelism (EP) | 将 MoE Experts 分布到设备 | Token Dispatch / Combine |
| Context Parallelism (CP) | 对上下文维度进行并行 | 长上下文通信与切分 |

并行模式可以组合使用，具体支持与实现以当前版本为准。

### 12.3 典型入口

- `vllm/distributed/parallel_state.py`
- `vllm/distributed/`
- Executor 与 Worker 中的并行初始化逻辑
- 模型实现中的并行 Linear、Attention 和 MoE 层

### 12.4 分布式结构

```mermaid
flowchart TB
    EC[Engine / Executor] --> R0[Rank 0 Worker]
    EC --> R1[Rank 1 Worker]
    EC --> RN[Rank N Worker]

    R0 <--> PG[Process Groups]
    R1 <--> PG
    RN <--> PG

    PG --> TP[Tensor Parallel]
    PG --> PP[Pipeline Parallel]
    PG --> EP[Expert Parallel]
    PG --> DP[Data Parallel]

    TP --> NCCL[NCCL Collectives]
    PP --> NCCL
    EP --> NCCL
```

### 12.5 NCCL 的职责

NCCL 主要提供 GPU 集合通信能力，例如 AllReduce、AllGather、ReduceScatter、Broadcast 等。上层模型并行逻辑决定何时调用这些操作，以及张量如何切分和组合。

分析时应区分：

- Process Group 创建；
- Rank 与 World Size；
- Collective 调用；
- 通信 Buffer；
- Stream 语义；
- 通信与计算重叠；
- 故障与超时处理。

### 12.6 Prefill-Decode 分离与 KV Transfer

Prefill-Decode 分离的基本思想是将 Prompt 计算与逐 Token 生成放在不同资源池执行。其价值可能包括：

- 分别优化 Prefill 与 Decode 的资源配置；
- 提高 GPU 利用率；
- 减少不同工作负载之间的干扰；
- 根据请求特征动态扩缩容。

但它引入 KV Cache 跨节点传输、请求状态迁移和调度协调等问题。

```mermaid
flowchart LR
    C[Client] --> P[Prefill Pool]
    P --> KV[KV Transfer Layer]
    KV --> D[Decode Pool]
    D --> C

    P --> PM[Prefill Model Workers]
    D --> DM[Decode Model Workers]
    KV --> NET[RDMA / Network Transport]
```

### 12.7 RDMA 研究切入点

Linux 内核网络开发经验可迁移到：

- RDMA QP/CQ 生命周期；
- Memory Registration；
- DMA 与 IOMMU；
- GPU Direct RDMA 条件与限制；
- KV Block 分片传输；
- 传输完成通知；
- 远端资源分配与回收；
- 超时、重试和故障恢复；
- 网络拥塞与带宽调度。

核心研究问题不是单纯“用 RDMA 替换 TCP”，而是：

> 如何让 KV Cache 的资源生命周期、内存注册、传输协议和推理调度形成一致的端到端设计。

---

# 第三部分：跨模块分析

## 13. 核心对象关系与数据流

### 13.1 对象关系图

```mermaid
flowchart TB
    APIReq[API Request] --> Input[Input Processor]
    Input --> EngineReq[Engine Request]
    EngineReq --> Core[Engine Core]
    Core --> Scheduler[Scheduler]
    Scheduler <--> KVManager[KV Cache Manager]
    Scheduler --> SchedOut[SchedulerOutput]
    SchedOut --> Executor[Executor]
    Executor --> Worker[Worker]
    Worker --> Runner[Model Runner]
    Runner --> BlockTable[Block Table]
    BlockTable --> KVTensor[KV Tensor]
    Runner --> Attention[Attention Backend]
    Attention --> Forward[Model Forward]
    Forward --> Sampler[Sampler]
    Sampler --> RunnerOut[ModelRunnerOutput]
    RunnerOut --> Core
    Core --> APIOut[Output Processor]
    APIOut --> Client[Client]
```

### 13.2 模块边界表

| 上游 | 下游 | 交互内容 | 设计边界 |
|---|---|---|---|
| API | Input Processor | 用户输入和参数 | 协议解析 |
| Input Processor | Engine | 内部请求对象 | 输入规范化 |
| Engine | Scheduler | 新请求、取消、调度触发 | 请求生命周期 |
| Scheduler | KV Manager | Block 资源申请和释放 | 资源管理 |
| Scheduler | Executor | SchedulerOutput | 执行计划 |
| Executor | Worker | 执行命令 | 进程/设备派发 |
| Worker | Model Runner | 模型执行调用 | 设备执行 |
| Model Runner | Attention | Tensor 与 Attention Metadata | 算子执行 |
| Model Runner | Engine | ModelRunnerOutput | 执行结果 |
| Engine | API | 增量输出和结束状态 | 输出协议 |

### 13.3 一次 Decode Step 的概念流程

1. Engine Core 触发一轮调度。
2. Scheduler 检查运行中请求和等待请求。
3. Scheduler 决定本轮 Token 分配。
4. Scheduler 与 KV Cache Manager 确认所需 Block。
5. Scheduler 生成 SchedulerOutput。
6. Executor 将调度结果发送给 Worker。
7. Worker 调用 Model Runner。
8. Model Runner 准备 Token、Position、Block Table 和 Attention Metadata。
9. 模型执行 Attention 与其他层计算。
10. Sampler 根据 Logits 和采样参数选出 Token。
11. Model Runner 返回 ModelRunnerOutput。
12. Engine/Scheduler 更新请求状态。
13. 输出处理模块将增量结果返回客户端。

这是概念步骤。真实代码可能将步骤拆分到多个线程、进程或异步任务中。

---

# 第四部分：源码阅读路线与验证方法

## 14. 推荐源码阅读顺序

建议先沿一条请求的执行链阅读，再回头深入单个子系统。推荐顺序：

| 顺序 | 文件/目录 | 要回答的问题 |
|---:|---|---|
| 1 | `vllm/v1/engine/core.py` | 请求如何进入 Engine，Engine 如何驱动调度与执行？ |
| 2 | `vllm/v1/core/sched/scheduler.py` | Scheduler 如何决定本轮执行哪些请求？ |
| 3 | `vllm/v1/core/kv_cache_manager.py` | KV Block 如何申请、映射和释放？ |
| 4 | `vllm/v1/executor/` | 调度结果如何派发到 Worker？ |
| 5 | `vllm/v1/worker/gpu_worker.py` | Worker 如何初始化模型和运行环境？ |
| 6 | `vllm/v1/worker/gpu/model_runner.py` | 输入如何组织、模型如何执行、结果如何返回？ |
| 7 | `vllm/v1/worker/gpu/block_table.py` | 逻辑 Block 如何转换为执行侧映射？ |
| 8 | `vllm/v1/attention/` | Attention Backend 如何选择和执行？ |
| 9 | `vllm/distributed/parallel_state.py` | 并行通信组如何初始化和使用？ |
| 10 | `vllm/entrypoints/` | API 如何完成请求输入与输出？ |

### 14.1 每个文件的阅读模板

对每个核心文件，统一记录：

1. 文件职责；
2. 核心类；
3. 对外接口；
4. 初始化入口；
5. 核心成员变量；
6. 主要状态；
7. 直接调用者；
8. 直接被调用者；
9. 输入输出数据结构；
10. 异步、进程或设备边界；
11. 异常处理；
12. 可验证的测试。

### 14.2 OpenGrok / ripgrep 辅助

在 WSL 仓库根目录：

```bash
# 查类和函数
rg -n "class Scheduler|def schedule" vllm/v1

# 查核心对象使用位置
rg -n "SchedulerOutput|ModelRunnerOutput" vllm

# 查 KV Cache 相关符号
rg -n "KVCacheManager|allocate_slots|BlockTable" vllm

# 查 Executor / Worker
rg -n "MultiprocExecutor|GPUWorker|GPUModelRunner" vllm

# 查 CUDA Graph
rg -n "CUDAGraph|cuda_graph|capture|replay" vllm

# 查分布式通信
rg -n "ProcessGroup|all_reduce|all_gather|NCCL" vllm
```

在 OpenGrok 中先定位定义，再查看引用关系。对于动态分派、装饰器、注册表和插件机制，要回到代码确认真实调用路径。

### 14.3 调用链证据等级

建议给每条架构图连线标记证据类型：

- **A：直接调用证据**——源码中明确调用目标函数；
- **B：接口/消息证据**——通过接口、队列、RPC 或消息结构连接；
- **C：配置/注册证据**——通过注册表、配置或工厂选择实现；
- **D：架构推断**——由多个模块职责推导，尚未核验完整运行时路径。

公开技术文章中，A/B/C/D 应明确区分，避免把架构推断写成已经证明的函数调用链。

---

# 第五部分：CPU-only WSL 实践计划

## 15. 当前环境约束

目标实践环境：

- Windows 11；
- Ubuntu 24.04 WSL；
- 32 GB RAM；
- Intel CPU；
- 无独立 NVIDIA GPU；
- 已有 OpenGrok，可通过 `http://localhost:8080/source/` 阅读索引源码。

这套环境足以开展大量架构分析、Python 实验、CPU 数学验证和进程通信实验，但不能运行依赖 CUDA 的完整 GPU 推理路径，也不能测量 GPU Kernel 或 NCCL 的真实性能。

## 16. 实践项目拆分

### 实验 1：源码结构索引

目标：建立目录、类、函数和关键对象索引。

```bash
find vllm/v1 -type f | sort > /tmp/vllm-v1-files.txt
rg -n "class .*Scheduler|class .*KVCache|class .*ModelRunner" vllm/v1
rg -n "SchedulerOutput|ModelRunnerOutput" vllm
```

产出：

- 核心文件清单；
- 类定义清单；
- 数据结构定义清单；
- 模块依赖草图。

### 实验 2：调用关系候选提取

使用 AST 或静态分析工具提取 Python 调用候选，再人工核验：

- 直接函数调用；
- 方法调用；
- 动态分派；
- 装饰器包装；
- 工厂和注册表；
- 跨进程消息调用。

静态分析结果只能作为候选，不应直接视为完整运行时调用图。

### 实验 3：Scheduler Token Budget 模拟器

目标：模拟多个请求在固定 Token Budget 下的批次选择。

指标：

- 每轮调度 Token 数；
- 请求等待轮数；
- Prefill/Decode 比例；
- 吞吐量；
- 简化的公平性指标。

### 实验 4：KV Block Allocator

目标：模拟固定大小 Block 池。

功能逐步增加：

1. Allocate / Free；
2. 引用计数；
3. Prefix Cache；
4. Block 复用；
5. 分配失败；
6. 淘汰策略；
7. 并发访问保护。

### 实验 5：Worker / IPC Demo

目标：模拟 Engine 主进程与多个 Worker 子进程。

验证：

- Worker 启动；
- Ready 通知；
- 任务派发；
- 结果返回；
- Worker 异常；
- 超时；
- 优雅退出。

### 实验 6：Model Runner 输入模拟

目标：构造简化输入批次，理解：

- Token ID；
- Position ID；
- Sequence Length；
- Block Table；
- Slot Mapping；
- Attention Metadata。

### 实验 7：CPU Attention 验证

目标：用 PyTorch CPU 实现基础 Attention，验证维度、Mask 和数值结果。

可扩展为：

- Causal Mask；
- Batch；
- Multi-Head；
- KV Cache 增量追加；
- 不同序列长度。

### 实验 8：端到端架构模拟

将前述模块组合成一个小型推理 Runtime：

```text
Client
  -> Request Parser
  -> Tokenizer Stub
  -> Engine
  -> Scheduler
  -> KV Block Allocator
  -> Worker Process
  -> CPU Model Stub
  -> Sampler Stub
  -> Output Stream
```

目标不是重写 vLLM，而是用最小实现验证模块边界和数据契约。

## 17. 建议阶段安排

| 阶段 | 重点 | 产出 |
|---|---|---|
| 第 1 阶段 | HLD、目录和请求主链路 | 总体架构图、源码索引 |
| 第 2 阶段 | Engine Core、Scheduler | 请求状态图、调度模拟器 |
| 第 3 阶段 | KV Cache Manager、Block Table | Block 分配器、映射图 |
| 第 4 阶段 | Executor、Worker | 多进程 Demo |
| 第 5 阶段 | Model Runner、Attention | 输入元数据图、CPU Attention |
| 第 6 阶段 | Distributed、KV Transfer | 通信设计分析 |
| 第 7 阶段 | 综合实验与文章 | 可复现实验、技术文章 |

---

# 第六部分：Linux 内核与网络开发经验映射

## 18. 技术能力迁移矩阵

| Linux / 网络开发经验 | vLLM 对应问题 | 可迁移能力 |
|---|---|---|
| 内存分配器 | KV Block Allocator | 分配、回收、碎片和并发 |
| 页管理 | KV Block 管理 | 固定粒度资源管理 |
| 页表映射 | Block Table | 间接映射和地址索引思想 |
| 进程生命周期 | Worker 生命周期 | 启动、退出、异常恢复 |
| IPC | Executor 与 Worker 通信 | 消息协议、同步和资源清理 |
| 网络协议栈 | KV Transfer | 数据面、控制面和拥塞管理 |
| RDMA | 跨节点 KV Cache 传输 | 内存注册、QP/CQ、完成通知 |
| DMA / IOMMU | GPU 数据传输 | 地址映射和设备访问约束 |
| NUMA | 多 GPU / 多节点资源布局 | 拓扑感知和亲和性 |
| 锁与并发 | Scheduler / Cache 管理 | 状态一致性和竞争分析 |

### 18.1 重要的差异

- KV Block 是推理运行时资源，不是 CPU 物理页。
- Block Table 是软件层映射结构，不是由 MMU 自动解释的页表。
- GPU 显存管理还受 CUDA Runtime、驱动和设备内存模型约束。
- NCCL 与 RDMA 的层次和使用方式不同。
- 推理调度目标同时包含吞吐、延迟、公平性和显存约束，不只是 CPU 调度意义上的时间片分配。

## 19. 值得进一步研究的方向

### 19.1 KV Cache Runtime 优化

研究问题：

- Block 分配和释放是否成为高并发瓶颈？
- Prefix Cache 的查找、引用计数和淘汰成本如何？
- 能否采用更适合并发场景的数据结构？
- 是否可以降低 Python 控制路径的开销？

### 19.2 KV Transfer 与 RDMA

研究问题：

- 如何将 KV Block 生命周期与 RDMA Buffer 生命周期绑定？
- 如何减少注册/注销开销？
- 如何实现批量传输和完成通知聚合？
- 如何在网络拥塞时与 Scheduler 协同？
- 如何处理传输失败、目标节点资源不足和请求取消？

### 19.3 Scheduler 优化

研究问题：

- 如何联合考虑 Token Budget、KV 容量和请求延迟目标？
- Prefill 与 Decode 是否应采用不同资源队列？
- 如何降低长 Prompt 对 Decode 延迟的影响？
- 如何结合节点负载和 KV Transfer 成本做调度？

### 19.4 Hybrid Python/C++ Runtime

研究问题：

- 哪些 Runtime 热路径值得迁移到 C++？
- Python 与 C++ 之间的数据结构边界如何设计？
- 如何减少对象分配、GIL 竞争和跨语言转换？
- 如何保证异步、异常和资源生命周期正确？

不要因为“C++ 更快”就整体重写。应先用 profiling 找出真实瓶颈，再对小范围热点做可验证的改进。

### 19.5 异构资源管理

研究问题：

- GPU、CPU、边缘服务器之间如何分配 Prefill/Decode？
- KV Cache 能否分层放置于 GPU、CPU 和远端内存？
- 迁移成本如何进入调度决策？
- 如何在资源利用率和尾延迟之间取得平衡？

---

# 第七部分：源码核验清单与交付标准

## 20. Fork 源码核验清单

在把本文转化为严格的源码分析文章之前，逐项完成：

### 20.1 仓库版本

- [ ] 记录 Fork 当前 HEAD commit；
- [ ] 记录上游对应 commit 或分支；
- [ ] 明确分析的是 V1 路径；
- [ ] 记录与上游的差异。

### 20.2 核心对象

- [ ] 找到 Engine Core 的实际类定义；
- [ ] 找到 Scheduler 的实际类定义；
- [ ] 找到 KVCacheManager 的实际类定义；
- [ ] 找到 SchedulerOutput 的实际定义；
- [ ] 找到 ModelRunnerOutput 的实际定义；
- [ ] 确认 Block Table 的数据结构和更新路径。

### 20.3 调用链

- [ ] API 到 Engine 的请求入口；
- [ ] Engine 到 Scheduler 的调度入口；
- [ ] Scheduler 到 KV Manager 的资源申请；
- [ ] SchedulerOutput 到 Executor 的传递；
- [ ] Executor 到 Worker 的派发；
- [ ] Worker 到 Model Runner 的执行；
- [ ] Model Runner 到 Attention Backend 的调用；
- [ ] ModelRunnerOutput 返回 Engine 的路径；
- [ ] 输出到 API/SSE 的路径。

### 20.4 资源与通信

- [ ] KV Block 分配和释放；
- [ ] Prefix Cache 命中与引用计数；
- [ ] Worker 进程启动和退出；
- [ ] IPC 消息格式；
- [ ] Shared Memory 的创建与清理；
- [ ] Tensor IPC 的适用条件；
- [ ] NCCL Process Group 初始化；
- [ ] CUDA Stream 与执行同步点；
- [ ] KV Transfer 的数据面与控制面。

### 20.5 证据质量

每个关键结论至少应有一种可复核证据：

- 源码定义；
- 直接调用点；
- 消息结构或接口定义；
- 单元测试；
- 集成测试；
- 运行日志或 Trace。

对无法在 CPU-only 环境验证的 GPU 行为，明确标注“源码分析”或“待 GPU 环境验证”，不要写成已经实测。

## 21. 建议的技术文章结构

如果将研究成果公开发表，可以按以下结构组织：

1. vLLM 要解决的推理系统问题；
2. vLLM V1 总体架构；
3. 一次请求的完整执行链路；
4. Engine Core 与 Scheduler；
5. KV Cache 管理与 Block Table；
6. Executor、Worker 与 Model Runner；
7. Attention Backend 与 Kernel；
8. 多 GPU 与分布式通信；
9. Linux 内核内存管理和 RDMA 视角；
10. CPU-only 源码分析实践；
11. 性能瓶颈与研究方向；
12. 总结。

文章应把“源码事实”“架构解释”“个人推断”和“实验结论”分开标注。

---

# 总结

vLLM V1 可以从三个相互协作的平面理解：

1. **控制与调度平面**：API、Input Processing、Engine Core、Scheduler，负责请求生命周期和批次决策。
2. **资源管理平面**：KV Cache Manager、Block Pool、Block Table，负责 KV Cache 的逻辑资源分配、映射和回收。
3. **执行与通信平面**：Executor、Worker、Model Runner、Attention、Kernel、Distributed，负责把调度结果转化为真实模型计算，并在设备或节点之间协同。

对具有 Linux 内核网络开发经验的工程师，值得重点深入的方向包括：

- KV Block 管理与内存分配器；
- Block Table 与间接映射；
- Worker 进程生命周期与 IPC；
- KV Cache Transfer 与 RDMA；
- Prefill/Decode 分离调度；
- Python/C++ Runtime 热路径优化；
- GPU/CPU/网络异构资源协同。

建议始终沿着“一次用户请求”的真实源码路径阅读，并用类定义、调用点、数据结构和测试逐条验证架构图。这样可以避免仅凭目录名称或概念类比推断实现，也能把源码学习逐步转化为可复现的工程实验和研究成果。
