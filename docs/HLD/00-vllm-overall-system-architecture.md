# vLLM V1：整体系统架构与源码目录地图

> **文档定位：系列总纲 / HLD（概要设计）**  
> 学习目标：先建立 vLLM V1 的系统级认知，再沿一次请求的真实执行路径逐层进入源码。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study) · 分支 `v0.35.0-study`

---

## 0. 阅读说明与核验边界

本文回答四个问题：

1. vLLM V1 是一个什么样的推理系统？
2. 一次用户请求从 HTTP 到模型计算、再到响应返回，经过哪些系统边界？
3. 控制流、数据流和执行流分别是什么，三者如何协作？
4. 每个子系统应该从哪些源码目录和核心文件开始阅读？

本文是**系统地图**，不是逐行源码审计报告。图中的箭头表达逻辑依赖或主要信息传递方向，不应自动理解为同一线程中的直接函数调用。异步任务、进程通信、动态分派和设备执行会改变运行时的具体时序。

源码定位统一使用 study 仓库的 Blob 链接。若未逐项核实具体行号，则只链接文件，不编造行号。阅读前建议在本地确认版本：

```bash
git remote -v
git branch --show-current
git rev-parse HEAD
git log -1 --oneline
```

---

## 1. vLLM V1 的系统定位

vLLM 是面向大语言模型在线推理的高性能执行系统。它不仅要完成一次 Transformer 前向计算，还必须持续管理大量并发请求及其计算、内存和执行资源。

从系统工程角度看，vLLM 需要同时解决：

- **请求接入**：HTTP / OpenAI API 请求如何被接收、校验和转换。
- **输入构造**：Chat Messages、Prompt、图片/音频/视频等输入如何转换为模型可消费的表示。
- **请求生命周期**：请求如何进入 Engine、排队、运行、暂停、完成或被取消。
- **动态调度**：每一轮选择哪些请求，Prefill 和 Decode 如何混合，Token Budget 如何分配。
- **缓存资源管理**：KV Cache Block 如何分配、映射、复用和回收。
- **模型执行**：调度结果如何转化为 Tensor、Attention Metadata 和真实模型计算。
- **并行与通信**：多个进程、多个 GPU、多个节点如何协同。
- **输出交付**：Token 如何增量解码，并以流式或非流式 API 响应返回。

可以把 vLLM 的核心问题概括为：

> 在计算资源和显存资源有限的条件下，持续把并发请求组织成高效率的模型执行批次，同时保证请求状态、缓存资源状态和执行结果的一致性。

## 2. 总体系统分层

| 逻辑层 | 主要职责 | 典型模块 |
|---|---|---|
| 接入层 | HTTP、OpenAI API、鉴权/校验、流式响应 | API Server、Router、Serving Handler |
| 输入处理层 | Chat Template、Tokenizer、多模态预处理、参数规范化 | Renderer、OnlineRenderer、InputProcessor |
| 引擎控制层 | 请求提交、请求生命周期、Engine 主循环、输出分发 | AsyncLLM、Engine Core、Output Processor |
| 资源调度层 | 请求队列、批次组成、Token Budget、KV Block 管理 | Scheduler、KVCacheManager |
| 执行层 | 执行后端、Worker、模型输入准备、前向与采样 | Executor、GPU Worker、Model Runner、Sampler |
| 算子与通信层 | Attention、Kernel、并行通信、设备间数据传输 | Attention Backend、CUDA/C++、NCCL、Distributed |

![vLLM V1 总体系统架构](assets/vllm-v1-overall-architecture.svg)

**理解这张图时要区分两类关系：**

- 纵向主链路：请求从接入层向下进入引擎和执行层，再由输出路径返回客户端。
- 横向协作关系：Scheduler 与 KVCacheManager 协作；Executor 与 Worker 协作；Model Runner 使用 Attention Backend 和模型实现；Distributed 为并行执行提供通信能力。

## 3. 三条需要分开理解的主线

### 3.1 控制流：谁决定下一步做什么

控制流关注对象、状态和决策：

1. 服务启动并创建 API Server。
2. Router 将请求分发给对应 Serving Handler。
3. Serving / Renderer 将用户输入整理为 Engine 可接受的输入。
4. AsyncLLM 将请求提交给 Engine Core。
5. Engine Core 驱动调度循环。
6. Scheduler 选择本轮运行的请求并形成调度结果。
7. Engine Core 根据调度结果触发执行。
8. 执行结果返回后，Engine Core / Scheduler 更新请求状态。
9. 输出处理组件把生成结果交付给上层调用方。

### 3.2 数据流：各层之间传递什么

| 边界 | 主要输入 | 主要输出 / 数据对象 | 说明 |
|---|---|---|---|
| HTTP → Serving | JSON 请求、Chat Messages | 已解析的 API 请求对象 | 协议层输入，不是模型 Tensor |
| Serving → Renderer | 消息、模板参数、采样参数 | Conversation / EngineInput 等 | 完成模板渲染和输入构造 |
| Renderer → InputProcessor | EngineInput 或 Prompt 表示 | EngineCoreRequest | 规范化为 Engine 请求对象 |
| AsyncLLM → Engine Core | EngineCoreRequest | 请求注册/提交结果 | 请求跨越前端与 Engine 边界 |
| Scheduler → Executor | 本轮调度决策 | SchedulerOutput 等 | 描述本轮执行工作与元数据 |
| Worker / Model Runner → Engine | 模型执行结果 | ModelRunnerOutput 等 | 具体字段以版本源码为准 |
| Output Processor → Serving | Token / 请求级输出 | 文本片段、完成状态、统计信息 | 增量解码和请求级聚合 |

特别注意：`SchedulerOutput` 与 `ModelRunnerOutput` 是不同阶段的对象；`EngineInput` 与 `EngineCoreRequest` 也不是同一个抽象。不要把“用户原始输入”“模型输入 Tensor”“调度元数据”和“模型执行结果”统称为 Prompt。

### 3.3 执行流：工作实际上在哪里运行

执行流关注线程、协程、进程、设备和通信边界：

- API Server 处理网络请求；请求处理路径可能包含 async coroutine。
- 输入处理可使用专门的线程池/执行器处理 CPU 侧预处理工作。
- Engine Core 按配置运行于相应的进程/执行模式中。
- Executor 负责把执行任务派发到 Worker。
- Worker 在设备上下文中准备输入并驱动模型执行。
- GPU Kernel 在 GPU 上运行；CUDA Stream 是 GPU 工作的有序执行队列，不等同于 CPU 线程。
- 多 GPU / 多节点场景还会引入通信组和 Collective 操作。
- 输出处理可能与后续 Engine Step 并发推进，因此端到端流程不应误读为单线程同步调用栈。

![控制流、数据流与执行流](assets/vllm-v1-three-flows.svg)

## 4. 一次请求的端到端逻辑路径

![从 HTTP Prompt 到响应的端到端路径](assets/vllm-v1-request-lifecycle.svg)

可以先用下面这条概念路径建立记忆：

```text
Client
  -> API Router
  -> Serving Handler
  -> Renderer / Input Processor
  -> AsyncLLM
  -> Engine Core
  -> Scheduler + KVCacheManager
  -> Executor
  -> Worker / Model Runner
  -> Model Forward + Attention + Sampler
  -> Engine 状态更新 / Output Processing
  -> Serving Handler
  -> HTTP Response / SSE
```

这是一条用于学习的主路径。不同 API 类型、引擎配置、并行模式、异步模式和模型实现可能走不同分支。

## 5. Prefill 与 Decode：调度系统为什么存在

| 维度 | Prefill | Decode |
|---|---|---|
| 输入 | 用户 Prompt 的多个 Token | 前一轮生成的 Token（及其历史上下文） |
| 主要工作 | 处理 Prompt 序列并建立 KV Cache | 读取历史 KV 并追加新 Token 对应的 KV |
| 典型计算形态 | 单请求可能包含较多 Token，计算密集 | 每步通常为每个活跃序列处理少量 Token，重复多轮 |
| 关注点 | Prompt 吞吐、长序列计算效率 | 单步延迟、并发 Decode 吞吐、KV 访存 |
| 调度影响 | 可能消耗较大的本轮 Token Budget | 需要在大量活跃请求间维持进度和公平性 |

在线推理系统必须在 Prefill 与 Decode 之间协调计算资源。Scheduler 不是简单地把队列头部请求依次执行，而是结合 Token Budget、请求状态和 KV Cache 可用性决定本轮工作。

## 6. 12 个子系统与源码目录地图

以下是本系列后续拆解的 12 个专题。目录是源码入口地图，不代表功能只存在于该目录。

| 编号 | 子系统 | 主要职责 | 重点源码入口 |
|---:|---|---|---|
| 01 | Entrypoints | 服务启动、API Server、Router、Serving Handler | [`vllm/entrypoints/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/entrypoints) |
| 02 | Input Processing | Chat Template、Renderer、Tokenizer、多模态预处理、请求规范化 | [`vllm/renderers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers)、[`vllm/v1/engine/input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) |
| 03 | Engine Core | 请求接入、Engine Step、执行循环、状态更新 | [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) |
| 04 | Scheduler | 请求队列、调度策略、Token Budget、抢占 | [`vllm/v1/core/sched/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/core/sched) |
| 05 | KV Cache Manager | KV Block 分配、复用、释放、Prefix Cache | [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py) |
| 06 | Executor | 执行后端抽象、任务派发、执行进程协作 | [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor) |
| 07 | GPU Worker | 设备初始化、模型加载、执行环境管理 | [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker) |
| 08 | Model Runner | 输入 Tensor、位置/序列元数据、前向执行与采样衔接 | [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) |
| 09 | Model Executor / Models | 模型执行抽象、模型结构和模型实现 | [`vllm/model_executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor) |
| 10 | Attention Backend | Attention 元数据、后端选择、Attention 实现 | [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention) |
| 11 | CUDA / C++ Kernel | 自定义算子、低层计算、设备侧优化 | [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) |
| 12 | Distributed | TP/PP/DP 等并行状态与通信 | [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed) |

## 7. 三个协作闭环

### 7.1 请求控制闭环

```text
请求进入 -> Engine 注册 -> Scheduler 选择 -> Worker 执行
   ^                                  |             |
   |                                  v             v
输出交付 <- Output Processor <- Engine / Scheduler 更新状态
```

它保证请求从进入系统到完成/取消之间的生命周期可被持续推进。

### 7.2 KV Cache 资源闭环

```text
请求需要计算
  -> Scheduler 评估本轮工作
  -> KVCacheManager 查询/分配 Block
  -> Worker 按映射读写 KV Cache
  -> 请求完成 / 被抢占 / 释放
  -> KV Block 回收或进入可复用状态
```

KVCacheManager 管理的是逻辑缓存资源及其映射关系；实际 KV Tensor 位于执行侧管理的设备内存中。两者必须区分。

### 7.3 模型执行闭环

```text
SchedulerOutput
  -> Executor
  -> Worker
  -> Model Runner
  -> Model Forward / Attention
  -> Sampler
  -> ModelRunnerOutput
  -> Engine Core
```

这一闭环将调度决策转化为真实模型计算，再把执行结果反馈给 Engine。

## 8. 源码目录总览与阅读方法

建议先查看当前分支实际文件，而不是仅凭文档中的目录树推断实现：

```bash
# 查看 V1 目录结构
find vllm/v1 -maxdepth 3 -type f | sort

# 查看入口、类和关键函数定义
rg -n "class (AsyncLLM|EngineCore|Scheduler|KVCacheManager|GPUModelRunner)" vllm
rg -n "def (schedule|step|process_inputs|render_chat|execute_model)" vllm

# 查看某个符号的定义和调用点
rg -n "symbol_name" vllm
```

建议每次追踪一个模块时都记录：

1. 类/函数定义位置；
2. 直接调用点；
3. 输入和输出对象定义；
4. 状态由谁拥有、谁修改；
5. 线程、协程、进程和设备边界；
6. 对应测试；
7. 哪些结论是源码事实，哪些是架构解释或个人推断。

## 9. 推荐阅读顺序

1. **01 Entrypoints**：先理解服务如何启动、HTTP 请求如何进入。
2. **02 Input Processing**：理解用户输入如何成为 Engine 请求。
3. **03 Engine Core**：理解请求注册和 Engine 主循环。
4. **04 Scheduler**：理解每轮执行决策。
5. **05 KV Cache Manager**：理解缓存资源管理。
6. **06 Executor / 07 GPU Worker**：理解执行任务如何派发。
7. **08 Model Runner**：理解模型输入准备和实际执行。
8. **09 Model Executor / Models**：理解模型结构与执行接口。
9. **10 Attention Backend / 11 Kernel**：深入计算路径。
10. **12 Distributed**：理解多 GPU、多节点执行和通信。

## 10. Linux 内核与网络开发视角的映射

| Linux / 系统软件经验 | vLLM 中可研究的对应问题 |
|---|---|
| 进程、线程、调度 | API Server、输入线程池、Engine Core、Worker 生命周期 |
| 网络协议栈、Socket I/O | HTTP API、SSE、请求接入与流式输出 |
| 内存管理、页分配器 | KV Block 分配、回收和资源复用（仅思想类比） |
| 页表、间接映射 | Block Table 与逻辑 Token 到 KV Block 的映射（不是 CPU 页表） |
| IPC、共享内存 | Engine 与 Worker 之间的控制/数据传递 |
| RDMA、零拷贝、DMA | KV Cache Transfer、Prefill/Decode 分离、跨节点数据移动 |
| 性能分析与 tracing | 请求排队延迟、调度耗时、Kernel 时间、通信开销拆分 |

对从 Linux 内核网络开发转向 AI Infrastructure 的工程师，建议重点关注 **KV Cache 生命周期、Worker/Executor 边界、KV Transfer、RDMA 与 Prefill/Decode 分离**。

## 11. 本系列文档结构

本系列采用统一的 HLD + LLD 标准：

- HLD：目标、架构位置、模块职责、上下游依赖、系统图、数据流、目录地图。
- LLD：核心类、关键数据结构、函数入口、调用链、状态变化、并发/进程/设备边界、异常和资源回收。
- 验证：测试入口、源码检索命令、可复现实验、尚未核验的边界。
- 索引：核心函数表、源码文件链接、术语表。

### 子系统拆解标准

每个子系统至少回答：

1. 它解决什么系统问题？
2. 它处于哪条主链路、与哪些模块交互？
3. 核心类和对象是什么？
4. 关键函数从哪里进入，如何调用？
5. 输入/输出数据结构是什么？
6. 哪些状态会变化，状态由谁拥有？
7. 是否涉及 async、线程池、进程间通信、GPU Stream 或网络通信？
8. 错误、取消、超时和资源释放如何处理？
9. 性能瓶颈可能出现在哪里？
10. 如何通过源码、测试或实验验证结论？

## 12. 总结

理解 vLLM V1，不能只把它看作“模型加载 + Forward”。它是一个由请求接入、输入转换、请求控制、动态调度、缓存资源管理、执行派发、模型计算和输出交付组成的在线推理 Runtime。

学习时始终沿着一条主线：**一次请求如何进入系统、如何获得计算与 KV Cache 资源、如何被执行、如何推进状态，最后如何把结果返回给用户。** 接下来两篇分别深入这条链路最前端的两个子系统：Entrypoints 与 Input Processing。
