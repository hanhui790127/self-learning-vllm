# vLLM V1：GPU Worker：设备初始化、模型加载与 Worker 执行入口（详细设计 LLD · 深化修订版）

> 对应 HLD：`07-gpu-worker.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 把一个执行 rank 绑定到设备，完成设备环境、模型权重、KV cache 和 warmup，并消费 Executor 下发的执行任务。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![GPU Worker：设备初始化、模型加载与 Worker 执行入口架构图](assets/07-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)
- [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)
- [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
- [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['vllm_config', 'rank/local_rank', 'device'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | vllm_config；rank/local_rank；device；Worker；WorkerWrapperBase；GPUModelRunner；model weights；KVCacheConfig；CUDA stream/event | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `vllm_config` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `rank/local_rank` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `device` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `Worker` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `WorkerWrapperBase` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `GPUModelRunner` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `model weights` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVCacheConfig` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `CUDA stream/event` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

### 2.1 数据合同检查法

对每个跨模块对象，必须回答：

- **谁构造？** 是 API 层、EngineCore、Scheduler、Worker 还是 Model Runner？
- **谁修改？** 哪些字段会在 step 间变化？是否有 CPU/GPU 两份状态？
- **谁消费？** 下游按 request ID、index、block ID、rank 还是 Tensor shape 对齐？
- **何时失效？** 请求完成、抢占、取消、异常、graph replay 或 connector transfer 完成后，哪些引用要释放？
- **是否跨边界？** 进程间传递是否序列化；设备间传递是否通过 Tensor/IPC/collective；跨节点是否依赖 transport。

## 3. 关键入口 API 与功能函数：逐函数拆解

下表按运行时逻辑顺序排列。它是阅读路线，不意味着所有分支都形成单一同步调用栈。

| 顺序 | API / 功能函数 | 职责与输入输出 | 源码入口 |
|---:|---|---|---|
| 1 | WorkerWrapperBase 构造与 worker 实例化路径 | 建立 worker wrapper 与具体 worker 实例的关系。 | [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| 2 | `GPUWorker.init_device()` | 绑定设备、初始化设备上下文与分布式通信相关环境。 | 见 §1.1 源码入口地图 |
| 3 | `GPUWorker.load_model()` | 通过模型加载路径创建模型执行对象并加载权重。 | 见 §1.1 源码入口地图 |
| 4 | `GPUWorker.determine_available_memory()` | 在设备上评估可用显存，为 KV cache 容量规划提供依据。 | 见 §1.1 源码入口地图 |
| 5 | `GPUWorker._make_model_runner()` | 接收 KV cache/执行配置并完成 runner 侧初始化。 | 见 §1.1 源码入口地图 |
| 6 | `GPUModelRunner.execute_model()`（Worker 侧执行委托路径） | 消费 SchedulerOutput，转调 ModelRunner 执行。 | [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py) |
| 7 | `GPUWorker.synchronize_device()` | 在需要时显式同步设备，建立 CPU/GPU 完成边界。 | 见 §1.1 源码入口地图 |

### 3.1 入口函数的统一阅读模板

对表中每个函数，在本地源码逐项记录：

1. 函数定义、调用者和调用条件；
2. 参数类型、关键字段与默认值；
3. 前置状态/资源条件；
4. 主要分支与下游调用；
5. 返回对象、side effect 与状态更新；
6. 异常、取消、资源不足或超时路径；
7. 同步/异步语义以及完成通知来源。

### 3.2 本篇最关键的调用链

```text
Worker process 启动 -> rank/device 绑定 -> 分布式环境初始化 -> 模型权重加载 -> 显存 profiling -> KV cache 初始化 -> warmup/graph capture -> execute_model
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![GPU Worker：设备初始化、模型加载与 Worker 执行入口主流程图](assets/07-02-main-flow.svg)

### 4.1 Wrapper 为什么不直接等于 Worker
Wrapper 让 Executor 能先持有 worker class、rank 和初始化参数，再在 worker process/设备环境就绪后构造真正 Worker。它还可以在调用边界做多模态缓存、方法分发或 RPC 包装。分析时应分清 wrapper 的代理方法与 GPUWorker 的真实设备操作。

### 4.2 初始化顺序的因果关系
先建立进程与 rank/device 映射，再初始化设备与分布式通信环境；随后加载模型权重，执行 profiling 以估计可用显存；EngineCore 协调 KV cache 配置后，Worker/Runner 分配 KV tensor 并进行 warmup/graph capture。顺序不能随意颠倒：KV 容量要基于权重等常驻显存之后的可用空间估算。

### 4.3 Rank 映射
`global rank` 标识整个分布式作业中的进程；`local_rank` 是本节点设备/进程映射维度；`device` 是当前进程实际绑定的 CUDA device。DP、TP、PP 的 rank 组合决定某 worker 属于哪个模型分片。只打印一个 rank 数字不足以诊断错卡或通信组错配。

### 4.4 Worker 消费计划
Worker 不重新做用户级调度。它接收 Executor 转发的 SchedulerOutput，将请求状态同步到 ModelRunner，准备本轮 forward，并返回 ModelRunnerOutput/IntermediateTensors。Worker 的返回形态取决于 PP rank：中间 stage 主要传递中间激活，最后 stage 才负责最终 logits/sampling 输出。

### 4.5 设备完成边界
CUDA kernel launch 通常是异步排队；CPU 侧函数返回并不自动证明 GPU 工作完成。`synchronize_device()` 或 stream/event 依赖用于特定的计时、内存复用和跨设备依赖场景。若过早复用 KV buffer 或销毁资源，会形成 use-after-free 式设备竞态。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | Worker process 启动 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | rank/device 绑定 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | 分布式环境初始化 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | 模型权重加载 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | 显存 profiling | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | KV cache 初始化 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | warmup/graph capture | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 8 | execute_model | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![GPU Worker：设备初始化、模型加载与 Worker 执行入口协作闭环](assets/07-03-collaboration.svg)

### 5.1 与相邻子系统的协作

| 协作者 | 交互内容 | 需要明确的边界 |
|---|---|---|
| 上游子系统 | 请求/状态/执行计划输入 | 不重复承担上游职责；确认数据已经规范化 |
| 本层 | 核心算法、状态维护与执行协调 | 明确唯一状态 owner 和提交点 |
| 下游子系统 | 执行、通信、存储或结果处理 | 明确异步完成、错误传播和资源归还 |
| 可观测性/测试 | 事件、计数器、trace、断言 | 指标应能关联 request/step/rank/device |

### 5.2 提交路径与完成路径必须分开画

提交路径回答“工作何时被接受并派发”；完成路径回答“工作何时真正结束并允许状态推进/资源复用”。如果存在 Future、IPC、GPU stream、NCCL collective 或 KV transfer，至少要画出提交、执行、完成通知三个时点。

## 6. 状态机、并发与资源生命周期

### 6.1 状态 owner

本篇重点对象：`vllm_config；rank/local_rank；device；Worker；WorkerWrapperBase；GPUModelRunner；model weights；KVCacheConfig；CUDA stream/event`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

### 6.2 并发边界

- **asyncio**：协程让出控制权的位置与同步 CPU 工作的位置不同；
- **线程池**：只有显式 executor/thread dispatch 才能说明工作转移到线程；
- **进程/IPC**：消息提交与 worker 实际执行分离；
- **GPU**：kernel launch、stream dependency、event/synchronize 与 CPU 返回时点不同；
- **分布式**：collective 必须满足 group 成员和调用顺序一致；
- **资源**：任何 block/buffer 复用都必须晚于最后一个消费者完成。

### 6.3 资源生命周期表

| 资源 | 创建/分配 | 使用者 | 释放条件 | 过早释放风险 |
|---|---|---|---|---|
| 请求状态 | 请求接纳 | Engine/Scheduler/Worker | finish/abort/异常清理完成 | stale request/index 复用 |
| 执行对象 | 调度/派发 | Executor/Worker | Future/执行完成 | 丢失异常或覆盖在途结果 |
| 设备 buffer/cache | 初始化/分配 | GPU kernel/模型层 | stream 完成且无引用 | use-after-free/数据污染 |
| 通信资源 | group/process 初始化 | rank/worker | 所有相关调用结束 | collective hang/进程泄漏 |

## 7. 异常、取消、抢占与回收

本篇需要逐条沿源码验证的故障场景：

1. 初始化中途失败：已创建的 worker、process group、buffer 是否清理；
2. 执行阶段抛异常：异常如何从 Worker/Executor 传播到 EngineCore/前端；
3. 请求取消：前端取消是否只停止输出，还是进一步触发 Engine abort 和资源释放；
4. 资源不足：是可恢复的延后/抢占，还是请求级错误；
5. 乱序/重复结果：是否存在 request ID、step ID 或 rank 对齐保护；
6. shutdown：是否等待 in-flight 工作完成，如何关闭队列/进程/通信组。

## 8. 性能分析与可观测性

| 维度 | 需要采集 | 诊断目标 |
|---|---|---|
| 延迟 | queue wait、prepare、dispatch、execution、wait、postprocess | 区分排队、CPU、GPU 与通信时间 |
| 吞吐 | requests/s、tokens/s、batch tokens、active requests | 判断预算/批处理是否充分 |
| 资源 | block free/used、cache hit/evict、显存、buffer occupancy | 识别容量瓶颈与碎片/回收问题 |
| 并发 | Future pending、queue depth、in-flight batch、rank skew | 识别背压与慢 rank |
| 正确性 | stale output、abort、preempt、allocation failure、kernel error | 识别状态错乱和边界竞态 |

**常见误判：** 把 Future wait 全部算作 GPU kernel 时间；把 cache hit 当成无计算成本；把 block 数当作实际显存字节数；把所有通信都归因于 RDMA/NCCL。

## 9. 从 Linux 内核/系统软件视角理解

可用内核开发经验理解对象所有权、状态机、队列、资源池、引用计数、异步完成、故障传播与 teardown。但类比只帮助建立思维模型：vLLM Scheduler 不是 CFS；KV block 不是 CPU page；CUDA stream 不是 CPU thread；NCCL collective 不是普通 socket RPC。需要从 vLLM 实际代码确认每个语义。

## 10. 源码阅读与验证路线

### 10.1 推荐阅读顺序

1. [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)
2. [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)
3. [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
4. [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
5. [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py)

### 10.2 本地检索命令

```bash
rg -n "__init__/init_worker|init_device|load_model|determine_available_memory|initialize_from_config" vllm/
rg -n "class .*|def .*" vllm/v1/worker/gpu_worker.py vllm/v1/worker/worker_base.py vllm/v1/worker/gpu_model_runner.py vllm/v1/executor/multiproc_executor.py vllm/distributed/parallel_state.py
```

### 10.3 建议验证场景

多 GPU 环境验证 rank-to-device 映射、权重加载、可用显存统计、KV cache 容量、warmup、设备同步和 worker 故障恢复。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

把一个执行 rank 绑定到设备，完成设备环境、模型权重、KV cache 和 warmup，并消费 Executor 下发的执行任务。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？


## 源码行级定位：本轮已核验的定义入口

以下行号来自固定分支 `v0.35.0-study` 的 GitHub 源码页面；它们只标记已实际定位的函数定义，不代表所有间接调用点。

| 符号 | 固定分支源码位置 | 核验说明 |
|---|---|---|
| `GPUWorker.init_device()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py#L2995) | 设备初始化入口，包含 local_rank 到设备映射。 |
| `GPUWorker._make_model_runner()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py#L3224) | 按配置构造 GPUModelRunner / encoder-only runner。 |
| `GPUWorker.load_model()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py#L3245) | 调用 model_runner.load_model 加载模型权重。 |
| `GPUWorker.determine_available_memory()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py#L3390) | profiling 模型峰值显存并计算 KV cache 可用容量。 |

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| WorkerWrapperBase 构造与 worker 实例化路径 | 建立 worker wrapper 与具体 worker 实例的关系。 | [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py) |
| `GPUWorker.init_device()` | 绑定设备、初始化设备上下文与分布式通信相关环境。 | 见 §1.1 源码入口地图 |
| `GPUWorker.load_model()` | 通过模型加载路径创建模型执行对象并加载权重。 | 见 §1.1 源码入口地图 |
| `GPUWorker.determine_available_memory()` | 在设备上评估可用显存，为 KV cache 容量规划提供依据。 | 见 §1.1 源码入口地图 |
| `GPUWorker._make_model_runner()` | 接收 KV cache/执行配置并完成 runner 侧初始化。 | 见 §1.1 源码入口地图 |
| `GPUModelRunner.execute_model()`（Worker 侧执行委托路径） | 消费 SchedulerOutput，转调 ModelRunner 执行。 | [vllm/distributed/parallel_state.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/distributed/parallel_state.py) |
| `GPUWorker.synchronize_device()` | 在需要时显式同步设备，建立 CPU/GPU 完成边界。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/07-01-architecture.svg`：架构边界与状态归属。
- `assets/07-02-main-flow.svg`：主流程阶段图。
- `assets/07-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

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
| `WorkerBase` | 硬件 Worker 的公共接口 | 见 §1.1 源码入口地图 |
| `WorkerWrapperBase.init_worker` | 创建 Worker 与注入配置 | 见 §1.1 源码入口地图 |
| `WorkerWrapperBase.init_device` | 包装调用设备初始化 | 见 §1.1 源码入口地图 |
| `WorkerWrapperBase.execute_model` | Wrapper 将计划交给 Worker | 见 §1.1 源码入口地图 |
| `Worker.init_device` | GPU 设备与通信环境初始化 | 见 §1.1 源码入口地图 |
| `Worker.load_model` | 加载模型权重 | 见 §1.1 源码入口地图 |
| `Worker.initialize_from_config` | 初始化本 rank KV cache | 见 §1.1 源码入口地图 |
| `Worker.execute_model` | 执行入口，转交 Model Runner | 见 §1.1 源码入口地图 |
| `EngineCore._initialize_kv_caches` | 全局 KV 规划与 Worker 配置同步 | 见 §1.1 源码入口地图 |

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

