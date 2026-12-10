# 07｜GPU Worker：设备初始化、模型加载与 Worker 执行入口

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **Worker 目录：** [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)  
> **Worker 基类与包装器：** [`worker_base.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)  
> **GPU Worker：** [`gpu_worker.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)  
> **EngineCore 初始化协调：** [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)

本篇从第 06 篇 Executor 的 Worker dispatch 继续向下，分析 GPU Worker 在设备进程中的角色：它如何初始化本地设备、建立 rank 上下文、加载模型、接收 KV cache 配置，并把 `SchedulerOutput` 交给 Model Runner。

> **源码核对说明：** 本轮能够逐段核对固定分支 `core.py` 中 EngineCore 创建 Executor、初始化 KV cache、下发配置与 warmup 的路径；`worker_base.py` / `gpu_worker.py` 的目录入口按固定分支链接提供。由于这两个文件的 Blob / Raw 页面本轮无法稳定读取，本文不伪造内部函数行号，也不把其他分支的行号标成已核实结果。阅读时应以固定分支文件当前内容为准。

---

## 1. GPU Worker 在系统中的位置

![GPU Worker 架构](assets/gpu-worker-architecture.svg)

GPU Worker 是执行拓扑中真正面向设备的一层。它通常运行在 Executor 创建的 Worker process 或对应执行环境中，持有一个 rank 的设备上下文、模型执行对象和 KV cache 资源。

它接收 Executor 发来的调用，但不负责决定请求准入或 token budget。它的核心职责是：

1. 初始化本地设备与运行环境；
2. 建立分布式 rank / device 关联；
3. 构造并加载模型；
4. 根据 EngineCore 下发的 KV cache config 初始化本地缓存；
5. 进行模型 compile / warmup；
6. 接收执行计划并调用 Model Runner；
7. 将本 rank 执行结果返回 Executor。

### 1.1 四层边界

| 层 | 解决的问题 |
|---|---|
| EngineCore | 本轮安排哪些请求，执行何时提交、何时取回结果 |
| Executor | 将执行命令分发到哪些 Worker / rank |
| GPU Worker | 在本地设备上建立模型运行环境并调用 Model Runner |
| Model Runner | 将请求级调度计划变成模型输入、forward 和输出 |

### 1.2 Worker 不是“每个请求一个 GPU 线程”

一个 Worker 通常代表一个设备执行 rank 或一个本地执行实体，而不是单个 HTTP 请求。多个请求会被 Scheduler 组织成 batch，再由 Worker / Model Runner 在同一执行路径中处理。

---

## 2. WorkerBase 与 WorkerWrapperBase

在 V1 worker 结构中，需要区分 Worker 的抽象接口和 WorkerWrapper 的生命周期封装。

### 2.1 WorkerBase：硬件 Worker 的接口

`WorkerBase` 的定位是为不同硬件实现提供统一 Worker 接口。它保存与本地执行有关的配置，例如：

- `vllm_config`
- `model_config`
- `cache_config`
- `parallel_config`
- `scheduler_config`
- `device_config`
- `speculative_config`
- `kv_transfer_config`
- `compilation_config`
- `local_rank` 与 `rank`
- `device`
- `model_runner`

WorkerBase 的抽象方法 / 接口族覆盖：

| 接口 | 作用 |
|---|---|
| `init_device()` | 初始化本地设备状态 |
| `load_model()` | 加载模型权重与模块 |
| `get_model()` | 获取模型对象 |
| `get_kv_cache_spec()` | 获取 KV cache 规格 |
| `get_supported_kv_cache_layouts()` | 查询支持的 KV layout |
| `compile_or_warm_up_model()` | 编译 / warmup |
| `execute_model()` | 接收 SchedulerOutput 并执行 |
| `sample_tokens()` | 在执行路径需要时完成采样 |
| `synchronize_device()` | 等待设备侧 in-flight 工作完成 |
| `shutdown()` | 清理 Worker 资源 |

### 2.2 WorkerWrapperBase：Worker 生命周期与调用包装

`WorkerWrapperBase` 代表 Executor 中的一个 Worker 执行实体。它先持有 worker class / rank 等信息，再在初始化阶段真正构造 Worker。

它负责的公共逻辑包括：

- 根据配置解析 Worker 类；
- 设置本 rank 的环境变量；
- 载入插件与平台 kernel override；
- 设置当前 VllmConfig 上下文；
- 构造 Worker 实例；
- 通过 `__getattr__` 将调用转发给内部 Worker；
- 在调用 `execute_model()` 前处理多模态 receiver cache 等公共步骤。

因此 Wrapper 不是另一个模型执行器，而是 Worker 的初始化与调用适配层。

### 2.3 为什么要有 Wrapper？

多进程 Executor 需要先创建 Worker process，再在正确的环境、rank 和设备上下文中实例化 Worker。Wrapper 可以把这些跨硬件 / 跨执行后端的初始化步骤统一起来。

---

## 3. GPU Worker 初始化主链

![GPU Worker 初始化流程](assets/gpu-worker-initialization.svg)

初始化过程可以分为四个阶段：

### 阶段 A：Worker 对象构造

Executor 在目标 Worker process 中创建 `WorkerWrapperBase`，调用 `init_worker()`。

Wrapper 根据配置解析 Worker class，加载必要插件，设置 Worker extension（若配置），并在 `set_current_vllm_config()` 上下文中创建 Worker 实例。

这一阶段主要完成 Python 对象与运行配置的建立，还不等于模型已经能在 GPU 上执行。

### 阶段 B：设备与分布式环境初始化

随后调用 Worker 的 `init_device()`。

典型工作包括：

- 确认当前 rank 对应的本地设备；
- 设置 CUDA / HIP device；
- 初始化或连接分布式通信环境；
- 建立本地 Worker 所需的 device state；
- 创建 Model Runner 所需的基础执行环境。

具体 device binding 与 process group 初始化顺序取决于平台和 distributed executor backend。

### 阶段 C：模型加载

调用 Worker 的 `load_model()`，由 Worker / Model Runner 路径加载模型权重、构造模型模块与必要运行对象。

模型加载是设备内存生命周期的重要节点：

- 权重可能通过不同 loader 读取；
- 不同 rank 加载模型分片；
- 模型可能包含 speculative draft model；
- LoRA / multimodal / quantization 等能力可能改变加载过程；
- 权重加载期间需要考虑临时显存与 checkpoint page cache。

不要把模型权重显存与 KV cache 显存混为一谈。

### 阶段 D：KV Cache 初始化与 warmup

EngineCore 在初始化过程中通过 Executor 获取 Worker 侧 KV cache layer configs，进行显存测量和 KV cache 规划，再将配置下发到 Worker。

固定分支 `core.py` 中可确认的关键调用关系包括：

```text
EngineCore._initialize_kv_caches()
    │
    ├─ model_executor.get_kv_cache_layer_configs()
    ├─ model_executor.determine_available_memory()
    ├─ EngineCore 计算 KVCacheConfig
    ├─ model_executor.initialize_from_config()
    └─ model_executor.compile_or_warm_up_model()
```

Worker 收到 KV cache 配置后，才在本地设备侧建立对应缓存资源。warmup / compile 则为后续稳定执行做准备。

---

## 4. EngineCore 为什么参与 GPU Worker 初始化？

GPU Worker 是设备侧执行实体，但 KV cache 的全局配置不能完全由每个 Worker 独立决定。

EngineCore 需要知道：

- 模型各层需要什么 KV cache spec；
- 各 Worker 可用多少显存；
- 全局 KV cache groups 如何组织；
- block size / hash block size 如何确定；
- pipeline stages 与 cache layout 如何协调；
- Scheduler 侧需要什么 block 容量信息。

因此 EngineCore 通过 Executor 收集设备信息，形成一致的 KV cache 配置，再将配置广播给 Worker。

这是一种典型的控制面 / 数据面分工：

- EngineCore：全局规划与控制；
- Worker：本地设备资源落实；
- Scheduler：请求级 block 分配；
- Model Runner：执行时消费 block table / slot mapping。

---

## 5. Rank、Local Rank 与 Device 的关系

GPU Worker 必须明确自己属于哪个 rank，以及该 rank 使用哪个本地设备。

### 5.1 `rank`

通常表示分布式执行组中的全局 rank。它决定当前 Worker 在 TP / PP 等通信拓扑中的身份。

### 5.2 `local_rank`

表示当前节点或本地执行范围内的 rank / device index。多节点环境中，local rank 与 global rank 不应混为一谈。

### 5.3 为什么 rank mapping 很重要？

例如 TP=4、PP=2 时，模型并行 world size 可能为 8。不同 rank 可能处于不同 pipeline stage，也可能持有同一 stage 中不同 tensor partition。

Worker 需要把：

- 进程身份；
- 分布式 rank；
- 本地 device；
- 模型分片；
- KV cache group / layer ownership；

关联起来。若映射错误，可能导致设备选择错误、通信组不一致、模型权重分片不匹配或 KV cache layout 错位。

![多 Worker Rank 拓扑](assets/gpu-worker-rank-topology.svg)

---

## 6. Worker 如何消费 SchedulerOutput

Worker 的执行入口接收 `SchedulerOutput`。但 Worker 不会重新运行 Scheduler 的准入算法，也不会重新决定本轮 token budget。

它把计划交给 Model Runner，后者负责进一步组织：

- 新请求 token IDs；
- cached request 的增量输入；
- request / sequence 的 batch 映射；
- position IDs；
- block table；
- slot mapping；
- attention metadata；
- speculative decoding 输入；
- multimodal features；
- connector metadata。

因此 Worker 的主要角色是执行边界，而 Model Runner 才是调度计划到模型输入之间的核心转换层。

### 6.1 为什么多模态缓存可能在 Wrapper 侧处理？

WorkerWrapperBase 可以在调用内部 Worker 前处理 multimodal receiver cache，例如将缓存中的 features 合并到 `scheduled_new_reqs` 对应输入数据中。

这说明 Wrapper 可能承担一些跨硬件、跨 Worker 实现都通用的输入准备工作；但模型如何消费 multimodal features，仍由 Model Runner / 模型实现负责。

---

## 7. 多 Worker / 多 Rank 的执行

在 TP / PP 等并行执行中，Executor 会把同一轮调度计划分发到参与执行的 Worker。每个 Worker 根据自己的 rank 执行相应模型分片。

### 7.1 Tensor Parallel

Tensor Parallel 下，一个模型层的张量运算可能分布在多个 rank。Worker 负责本 rank 的计算，模型执行代码在需要时调用 collective communication 完成跨 rank 数据交换。

### 7.2 Pipeline Parallel

Pipeline Parallel 下，不同 Worker rank 可能负责不同模型层区间。中间激活需要在 pipeline stage 之间传递。

Worker 不等于一个完整模型副本；一个 rank 可能只持有模型的一部分。

### 7.3 输出并不意味着所有 rank 返回相同内容

不同 rank 的职责可能不同：

- 有的 rank 负责中间 stage；
- 有的 rank 参与 tensor collective；
- 最终输出可能只由指定的 driver / last-stage rank 提供；
- Executor 负责把需要的结果聚合或返回。

因此分析输出回传时，必须结合并行拓扑和 Executor 的结果聚合逻辑，不能假设所有 Worker 都返回完整 `ModelRunnerOutput`。

---

## 8. Worker 的设备内存生命周期

Worker 的内存管理至少涉及：

1. 模型权重；
2. KV cache tensors；
3. CUDA / HIP runtime workspace；
4. attention backend 临时 buffer；
5. graph capture / compilation 相关内存；
6. speculative decoding 与 multimodal 临时对象；
7. 分布式通信 buffer。

### 8.1 权重加载与 KV Cache 分配的先后关系

EngineCore 的初始化代码显示，KV cache 容量规划需要结合模型加载后的设备内存测量。Worker 的 model runner 提供 KV cache layer configs 和设备 memory profiling 能力，EngineCore 再计算 KV cache 容量。

### 8.2 为什么要 warmup？

warmup 不只是“跑一次模型看看能否工作”。它可能触发：

- kernel 初始化；
- compile；
- cudagraph capture / graph preparation；
- workspace 分配；
- attention backend 初始化；
- 运行路径缓存。

因此 warmup 的峰值内存与耗时会影响可用于 KV cache 的最终资源规划。

---

## 9. Worker 异常与设备同步

### 9.1 Worker failure

Worker 可能因为设备错误、模型执行异常、通信失败或进程退出而不可用。Executor 负责检测和上报执行端故障；EngineCore / 上层负责根据故障类型采取停止、重建或失败返回等策略。

### 9.2 `synchronize_device()`

WorkerBase 提供设备同步接口。其语义是等待当前设备上的 in-flight 工作完成。对于不属于 `torch.accelerator` 的后端，具体 Worker 可能需要覆盖实现。

### 9.3 为什么不能只依赖 Python Future？

Future 表示 Python 执行结果何时可用；GPU 工作可能通过 stream / event 异步执行。Worker 必须在需要读取结果、释放资源或退出设备上下文时，正确处理设备同步。

这和内核中的 DMA / device queue 完成语义类似：提交成功不等于设备工作已经完成。

---

## 10. 与 Linux 内核 / RDMA 背景的联系

| vLLM Worker 概念 | 系统软件类比 | 类比边界 |
|---|---|---|
| Worker process | 设备服务进程 | 不是每个请求一个进程 |
| `rank` / `local_rank` | 节点 / 设备执行身份 | 由分布式模型并行语义决定 |
| `init_device()` | 设备驱动 / runtime 初始化 | 不等于 Linux probe 流程 |
| WorkerWrapperBase | 设备调用适配层 | 不是内核驱动 shim |
| `execute_model()` | 提交设备工作 | 不是 GPU kernel 本身 |
| `synchronize_device()` | 等待设备队列完成 | 与 DMA completion 有相似性但实现不同 |
| KV cache tensor | 设备侧缓存资源 | 不是 CPU page cache |
| rank collective | 多设备通信 | 不等于 RDMA verbs API |

你可以重点从以下角度理解 Worker：

- 每个 rank 的资源归属；
- 设备上下文与进程生命周期；
- 模型权重与 KV cache 的内存规划；
- 执行提交与设备完成之间的同步；
- Worker 故障如何向 Executor / EngineCore 传播。

---

## 11. 性能观察点

| 现象 | 可能问题 | 观察方向 |
|---|---|---|
| Worker 启动慢 | 模型加载、device init、通信组初始化 | 启动分段耗时 |
| 显存不足 | 权重、workspace、KV cache 规划冲突 | peak memory / available memory |
| 某 rank 明显慢 | 模型分片不均、设备差异、通信等待 | rank-level profiling |
| GPU 利用率低 | Worker 输入准备、调度等待、通信或同步 | Model Runner 与 Executor 时间线 |
| PP pipeline bubble | stage 不均衡、batch queue 深度不足 | 各 stage 执行耗时 |
| Worker 偶发 hang | collective 等待、设备错误、进程通信异常 | watchdog、rank 日志、device sync |
| warmup 很慢 | compile / graph capture / backend 初始化 | compilation 与 warmup 时间 |

---

## 12. 源码阅读路线

固定分支建议按以下顺序阅读：

1. [`worker_base.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)：先理解 `WorkerBase` 和 `WorkerWrapperBase` 的职责边界。
2. [`gpu_worker.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)：追踪 GPU Worker 的 device init、model load、KV 初始化和 execute 入口。
3. [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)：阅读 `_initialize_kv_caches()`，理解 EngineCore 如何通过 Executor 协调 Worker。
4. [`multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)：追踪 Worker process 创建、rank mapping、消息队列与结果返回。
5. [`worker/` 目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)：进一步定位 Model Runner 实现。

### 12.1 关键函数入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `WorkerBase` | 硬件 Worker 的公共接口 | [worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| `WorkerWrapperBase.init_worker` | 创建 Worker 与注入配置 | [worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| `WorkerWrapperBase.init_device` | 包装调用设备初始化 | [worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| `WorkerWrapperBase.execute_model` | Wrapper 将计划交给 Worker | [worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py) |
| `Worker.init_device` | GPU 设备与通信环境初始化 | [gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| `Worker.load_model` | 加载模型权重 | [gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| `Worker.initialize_from_config` | 初始化本 rank KV cache | [gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| `Worker.execute_model` | 执行入口，转交 Model Runner | [gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| `EngineCore._initialize_kv_caches` | 全局 KV 规划与 Worker 配置同步 | [core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |

> 行号策略：本篇不为未能稳定读取 Blob 页面确认的 Worker 内部函数标注行号。`core.py` 中 EngineCore 的 KV 初始化链可通过固定分支源码直接追踪；Worker 函数请以仓库页面当前行号为准。

---

## 13. 本篇总结

GPU Worker 是 Executor 与 Model Runner 之间的设备侧执行实体。它负责建立 rank / device 运行环境、加载模型、初始化本地 KV cache，并把 SchedulerOutput 交给 Model Runner。

```text
Executor / Worker Process
          │
          ▼
WorkerWrapperBase.init_worker()
          │
          ▼
Worker.init_device()
          │
          ▼
Worker.load_model()
          │
          ▼
EngineCore / Executor 下发 KVCacheConfig
          │
          ▼
Worker.initialize_from_config()
          │
          ▼
compile_or_warm_up_model()
          │
          ▼
Worker.execute_model(SchedulerOutput)
          │
          ▼
Model Runner
```

请记住：

1. Worker 是设备执行边界，不是请求调度器。
2. WorkerWrapperBase 负责公共初始化与调用包装；Worker 实现设备相关逻辑。
3. EngineCore 通过 Executor 统筹全局 KV cache 规划，Worker 在本地设备落实。
4. Worker 接收 SchedulerOutput，Model Runner 再把它转换成模型输入与实际 forward。

**下一篇：08｜Model Runner：SchedulerOutput 到模型输入、Forward 与输出的完整路径。**
