# 00｜整体系统架构与源码目录地图：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 00  
> **源码基准：** [hanhui790127/vllm-v0.35.0-study](https://github.com/hanhui790127/vllm-v0.35.0-study)，固定分支 `v0.35.0-study`  
> **融合原则：** 保留原始设计文档与源码走读文档的全部正文；在前部增加本章专属的设计—实现映射、执行链、状态 owner 与异步边界说明。  
> **阅读边界：** 本篇新增融合层不代表所有历史行号均已重新进行源码认证；未经当前分支实际核验的行号不标记为“已验证”。

## 0. 如何阅读本篇

本篇不是把 LLD 与代码走读简单并排。阅读顺序采用：**设计问题 → 子系统边界 → 运行时执行链 → 对象/状态变化 → 源码落点 → 原文证据**。

- **LLD 视角：** 回答为什么需要该子系统、职责边界在哪里、输入输出合同是什么、状态由谁拥有、有哪些资源与并发约束。
- **源码走读视角：** 回答固定版本中由哪些类/函数承载这些责任、执行顺序是什么、数据如何转换、返回值由谁消费。
- **融合视角：** 将设计责任映射到真实执行路径，并区分直接函数调用、队列/IPC 交接、Future 等待和设备异步执行。

本篇原始材料本身是整体架构 LLD，已包含端到端源码主路径；因此不虚构一份不存在的独立代码走读原文。融合正文在其前面增加跨子系统执行链与状态 owner 解释，原始 LLD 全文在附录 A 保留。

## 1. 本章设计问题与系统定位

**本章核心问题：** 一次请求如何穿过 vLLM V1 的各层，哪些模块负责控制，哪些模块负责数据转换，哪些模块真正执行模型计算？

**设计关注点：** 建立从外部请求到模型输出的端到端系统模型，明确 Serving、Engine、Scheduler、KV Cache、Executor、Worker、Model Runner、Model、Attention 与 Kernel 的责任边界。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **入口与协议层** | CLI、API Server、Router、Serving handler | 请求协议、路由、服务生命周期 |
| **输入规范化层** | Renderer、Tokenizer、InputProcessor | 外部输入到 EngineInput 的转换 |
| **运行时控制层** | AsyncLLM、EngineClient、EngineCore | 请求登记、主循环、取消、输出汇聚 |
| **调度与缓存层** | Scheduler、KVCacheManager、Block Pool | 运行集合选择、token budget、KV block 生命周期 |
| **执行编排层** | Executor、Worker、Model Runner | 跨进程/设备执行、批次构造、forward |
| **算子执行层** | Model、Attention Backend、CUDA/Triton Kernel | 模型语义、attention 元数据与设备算子 |
| **分布式层** | Parallel State、ProcessGroup、TP/PP/DP | rank 拓扑与 collective / pipeline 通信 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. API / Offline API 接收调用并完成协议适配
2. Input Processing 将文本、对话或多模态输入规范化为 Engine 可消费的输入契约
3. AsyncLLM / Engine Client 负责前端请求登记与异步交接
4. EngineCore 接纳请求并驱动迭代主循环
5. Scheduler 选择本轮运行请求并生成 SchedulerOutput
6. KV Cache Manager 为请求分配、复用和释放 KV blocks
7. Executor 将调度结果映射到 Worker 执行拓扑
8. GPU Worker 将执行任务交给 Model Runner
9. Model Runner 准备批次张量并调用模型 forward
10. Attention Backend / Kernel 完成 attention 与底层算子
11. 结果经 EngineCore 与前端输出处理路径返回调用方

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** 请求身份与前端输出状态由 Serving / AsyncLLM 侧维护；可运行请求集合及其调度状态由 Scheduler 管理；KV block 的分配与引用生命周期由 KV Cache Manager / Pool 管理；设备侧批次与请求槽位由 Model Runner 管理；并行拓扑由 Distributed / Parallel State 管理。不能把这些状态压成一个“request state”。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

API handler 的异步等待、Engine Client 的 IPC/队列交接、EngineCore 的迭代调度、Executor 的 Future/执行器分发、Worker 的设备执行、CUDA stream 的完成语义是不同边界。图中的跨层箭头需要区分直接调用、消息交接和异步完成。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 HTTP 请求等同于一次 model forward
- 把 SchedulerOutput 等同于 GPU tensor 输入
- 把 KV block 元数据等同于 KV tensor 本身
- 把 Executor、Worker 和 Model Runner 当作同一层
- 把函数调用图与跨进程/异步消息流混成一张图

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/v1/engine/input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py)
- [`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- [`vllm/v1/engine/core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
- [`vllm/v1/core/sched/scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)
- [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：整体系统架构与源码目录地图（详细设计 LLD）

> 文档类型：LLD / 系统级详细设计入口  
> 对应 HLD： [vLLM V1：整体系统架构与源码目录地图](https://hanhui790127.github.io/self-learning-vllm/HLD/00-vllm-overall-system-architecture/)  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study)，分支 `v0.35.0-study`  
> 本文目标：把 HLD 的系统分层、三条主线和协作闭环落到可追踪的源码入口、对象边界和执行阶段。

## 0. 阅读说明与核验边界

本文是系统级 LLD，不替代后续 12 篇子系统 LLD。重点是建立跨模块的真实调用与数据传递地图，随后再逐篇深入 Scheduler、KV Cache、Executor、Worker 等内部实现。

### 0.1 源码链接规则

全文只使用 `v0.35.0-study` 分支的 GitHub 链接。对于已从该分支源码页核验的函数，使用 `#Lx-Ly` 行范围；对于本篇只作目录定位、尚未逐函数核验的模块，链接到文件或目录，不猜测行号。

> 说明：当前执行环境无法直接 `git clone` GitHub 仓库，因此本次行号核验依据是目标分支 GitHub Blob 页面。本文只对实际检查过的 `EngineCore.step`、`EngineCore.__init__`、`AsyncLLM.generate`、`AsyncLLM._add_request`、`Scheduler.schedule` 使用行号链接。其他模块保留文件级链接，后续对应专题再逐项核验。

### 0.2 三种关系不能混为一谈

- **函数调用关系**：同一执行上下文中发生的直接调用。
- **消息/数据关系**：通过队列、异步流、IPC、RPC 或共享对象传递信息。
- **执行依赖关系**：一个阶段必须等待另一个阶段的结果，但不一定由同一线程直接调用。

本文架构图中的箭头会标明关系类型，避免把跨进程消息画成普通函数调用。

## 1. 系统设计目标与边界

vLLM V1 是在线 LLM 推理 Runtime。系统级职责并不止于执行一次模型 Forward，而是持续推进多个并发请求，并协调请求状态、Token 计算进度、KV Cache 资源和设备执行。

从详细设计角度，可以把系统目标拆成六项：

1. **接入与协议适配**：接收 HTTP/OpenAI API 请求，完成协议层解析、参数校验和 Serving 路由。
2. **输入语义转换**：把 Chat、Prompt 及多模态输入转换成引擎可处理的请求表示。
3. **请求生命周期管理**：注册、排队、执行、增量输出、完成、取消或异常终止。
4. **迭代式调度**：每个 Engine Step 选择本轮要推进的请求和 Token 工作量。
5. **资源与计算协同**：调度结果必须与 KV Block 可用性、Worker 执行能力和模型输入元数据一致。
6. **结果回传**：将模型执行结果转化为请求级输出，并支持流式或非流式响应。

### 1.1 系统边界

| 边界 | 输入 | 输出 | 本文关注点 |
|---|---|---|---|
| 客户端 → API Server | HTTP 请求、JSON | API 请求对象 | 协议和 Serving 入口 |
| Serving → Engine 前端 | Prompt/消息、采样参数 | Engine 请求输入 | 输入规范化和请求提交 |
| Engine 前端 → EngineCore | EngineCoreRequest 等消息 | 请求注册/控制结果 | 前后端边界、异步与 IPC |
| EngineCore → Scheduler | 当前请求状态 | SchedulerOutput | 每轮调度决策 |
| EngineCore → Executor | SchedulerOutput | ModelRunnerOutput/Future | 执行派发和等待 |
| Worker/Runner → EngineCore | 模型执行结果 | 执行输出对象 | 设备计算结果回传 |
| Engine 前端 → Serving | RequestOutput | 文本/结构化结果 | 输出处理与响应交付 |

## 2. 系统总体架构

![vLLM V1 系统总体架构](assets/01-system-architecture.svg)

### 2.1 分层职责与源码落点

| 层次 | 主要职责 | 主要源码落点（目标分支） | 深入专题 |
|---|---|---|---|
| API 接入 | CLI 启动、HTTP Server、Router、Serving Handler | [`vllm/entrypoints/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/entrypoints) | 01 Entrypoints |
| 输入处理 | Renderer、Tokenizer、Input Processor、多模态处理 | [`vllm/renderers/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers)、[`input_processor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/input_processor.py) | 02 Input Processing |
| Engine 前端 | AsyncLLM、输出处理、请求流管理 | [`async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 03 Engine Core（与前端协作） |
| Engine Core | 请求注册、Engine Step、调度和执行编排 | [`core.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py) | 03 Engine Core |
| 调度 | 请求队列、Token 预算、抢占、批次构造 | [`scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py) | 04 Scheduler |
| KV 资源管理 | KV Block 分配、释放、映射和复用 | [`kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py) | 05 KV Cache Manager |
| 执行后端 | 执行器抽象、执行任务派发 | [`vllm/v1/executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor) | 06 Executor |
| GPU Worker | 设备上下文、模型加载、执行环境 | [`vllm/v1/worker/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker) | 07 GPU Worker |
| Model Runner | 输入 Tensor、元数据、模型执行和采样衔接 | [`model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py) | 08 Model Runner |
| 模型实现 | 模型结构、模型加载和 Forward | [`vllm/model_executor/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor) | 09 Model Executor / Models |
| Attention | Attention Backend、元数据和后端实现 | [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention) | 10 Attention Backend |
| Kernel | CUDA/C++ 自定义算子 | [`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc) | 11 CUDA / C++ Kernel |
| Distributed | TP/PP/DP/EP 等并行与通信 | [`vllm/distributed/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed) | 12 Distributed |

## 3. 一次请求的真实主路径

![从请求进入到响应返回的主路径](assets/02-request-lifecycle.svg)

以下以 API Server 使用异步 Engine 前端的典型在线请求为主线。具体 API、模型类型和运行配置可能改变入口分支，但不会改变本文所描述的主要职责边界。

### 3.1 阶段 A：请求进入 Serving 层

1. 客户端发送 OpenAI 兼容请求。
2. API Router 根据 endpoint 将请求交给相应 Serving Handler。
3. Serving Handler 解析请求体、完成 API 参数校验，并组织 Prompt/采样参数。
4. 输入处理组件负责将上层语义输入转换为引擎请求所需的表示。

**设计边界**：HTTP 请求对象不是 EngineCore 的内部请求对象；API 协议层字段也不等同于模型输入 Tensor。

入口索引：
- [Entrypoints 源码目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/entrypoints)
- [OpenAI API Serving 源码目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/entrypoints/openai)
- [Renderer 源码目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/renderers)

### 3.2 阶段 B：AsyncLLM 接收并登记请求

`AsyncLLM` 是 API Server 面向异步推理调用的重要前端对象。目标分支中 `AsyncLLM.generate()` 的文档注释明确说明其职责包括创建请求输出流、处理输入、登记 Detokenizer/输出处理侧请求，以及把请求加入独立的 EngineCore 进程；输出处理由后台 asyncio task 持续拉取 EngineCore 输出，再放入对应请求的异步流。

关键入口：

- [`AsyncLLM.generate()`，函数定义及职责注释](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702-L813)
- [`AsyncLLM._add_request()`，前端登记与 EngineCore 提交](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553-L572)
- [`AsyncLLM.add_request()`，请求接收入口](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396-L552)

`_add_request()` 体现了一个重要并发设计：先在本地 `output_processor` 登记请求，再 `await engine_core.add_request_async(request)` 把请求提交到 EngineCore。源码注释解释了先本地登记的原因：在第一次 await 之前完成登记，使并发任务能够看到该请求。不要把这段逻辑简化为“先发给 EngineCore，之后再登记”。

### 3.3 阶段 C：EngineCore 注册请求并推进主循环

`EngineCore` 是引擎内部的核心控制循环。目标分支源码将其描述为 Engine 的 inner loop。

- [`EngineCore` 类与构造函数](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2398-L2450)
- [`EngineCore.step()`：Schedule → Execute → Output](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656-L684)

从 `step()` 的已核验代码可以确认本轮主干：

1. 若 Scheduler 没有请求，返回空输出且标记本轮未执行模型。
2. 调用 `scheduler.schedule(...)` 生成 `SchedulerOutput`。
3. 当本轮 `total_num_scheduled_tokens > 0` 时，推进执行步计数。
4. 调用 `model_executor.execute_model(scheduler_output, non_block=True)`，以非阻塞方式发起模型执行并得到 Future。
5. 获取语法约束相关输出，并在错误上下文中等待执行结果。

这段逻辑是本篇最重要的跨子系统连接点：EngineCore 不直接实现调度算法，也不直接实现 GPU Kernel；它组织 Scheduler 与 Model Executor 完成一次迭代。

### 3.4 阶段 D：Scheduler 形成当前迭代工作集

`Scheduler.schedule()` 返回 `SchedulerOutput`。源码注释特别指出，调度器不把请求划分成互斥的“Decode 阶段”和“Prefill 阶段”；其调度目标是让各请求的 `num_computed_tokens` 逐步追上 `num_tokens_with_spec`，以统一处理 Chunked Prefill、Prefix Caching、Speculative Decoding 等情况。

- [`Scheduler.schedule()` 定义与算法注释](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449-L3490)
- [KVCacheManager 文件](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)

因此，Scheduler 的输出不只是“本轮有哪些请求”，还需要携带执行本轮工作所需的调度信息。KV Cache Manager 与 Scheduler 协作，保证本轮计划所需的 KV Block 资源能够被分配或复用。其内部算法和数据结构留到第 04、05 篇详细拆解。

### 3.5 阶段 E：Executor / Worker / Model Runner 执行

EngineCore 将 `SchedulerOutput` 交给 `model_executor`。执行后端负责把本轮工作派发到具体 Worker；Worker 在设备上下文中驱动 Model Runner；Model Runner 准备模型输入和执行元数据，再调用模型 Forward、Attention Backend、Kernel 和采样逻辑。

本篇只建立职责链，不把所有模式都描述成固定的单进程直接调用栈：

- [Executor 源码目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/executor)
- [Worker 源码目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)
- [GPU Model Runner](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [Model Executor](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor)
- [Attention Backend](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention)

### 3.6 阶段 F：执行结果回到请求输出流

模型执行结果返回 EngineCore 后，EngineCore 根据执行结果更新请求和调度状态，并将输出交给 Engine 前端。`AsyncLLM` 的后台 output handler 负责接收 EngineCore 输出、交给输出处理组件，再写入每请求的输出流。Serving Handler 消费输出流，生成普通 HTTP 响应或 SSE 增量事件。

**关键理解**：`EngineCore.step()` 的返回并不等于客户端响应已经完成。前端输出处理、请求级聚合、Detokenization 和 HTTP/SSE 编码仍然是独立职责。

## 4. 三条主线的详细设计视图

![控制流、数据流与执行流](assets/03-control-data-execution.svg)

### 4.1 控制流：谁决定下一步做什么

控制流的核心对象是请求及其状态。典型推进关系为：

1. API 层选择 Serving Handler。
2. Serving/Renderer 形成引擎可接受的输入。
3. AsyncLLM 建立请求级输出通道，并将请求提交给 EngineCore。
4. EngineCore 接收请求并进入 Engine Step。
5. Scheduler 计算本轮工作集和资源需求。
6. EngineCore 调用 Executor 发起执行。
7. 执行完成后，EngineCore/Scheduler 推进请求的计算进度和生命周期。
8. 输出处理侧把增量结果交付给请求消费者。

控制流的中心不是某一个 API，而是请求状态与每轮迭代的持续推进。

### 4.2 数据流：边界之间传递什么

| 数据对象/类别 | 产生或整理位置 | 消费位置 | 语义 |
|---|---|---|---|
| HTTP JSON / Chat Messages | API Server | Serving Handler | 协议层输入 |
| Prompt / EngineInput | Serving、Renderer | Input Processor / AsyncLLM | 经过语义处理的输入 |
| EngineCoreRequest | Input Processor / Engine 前端 | EngineCore | 引擎侧请求描述 |
| Request / RequestStatus | EngineCore | Scheduler 等 | Engine 内部请求状态 |
| SchedulerOutput | Scheduler | Executor / Worker 路径 | 本轮执行计划和元数据 |
| KVCacheBlocks / Block 映射 | KVCacheManager | Scheduler、执行路径 | 逻辑缓存资源描述 |
| ModelRunnerOutput | 执行侧 | EngineCore | 模型执行结果 |
| RequestOutput | 输出处理侧 | Serving Handler | 面向请求消费者的结果 |

注意：表中对象位于不同抽象层。不能把 `EngineInput`、`EngineCoreRequest`、`SchedulerOutput`、模型 Tensor 和 `RequestOutput` 当作同一种“Prompt 数据”。具体字段必须以对应版本的类型定义为准。

### 4.3 执行流：工作实际运行在哪里

执行流关注运行载体，而非单纯的模块依赖：

- API Server 的请求处理通常处于 asyncio Web 服务上下文。
- AsyncLLM 使用 asyncio task/异步流组织请求输入和输出。
- EngineCore 在配置对应的 Engine 执行模式中运行；前端与 EngineCore 之间存在明确的进程/通信边界。
- Executor 将工作分派给 Worker；具体实现取决于执行后端和并行配置。
- Worker/Model Runner 在设备上下文中组织模型执行。
- CUDA Kernel 在 GPU 上执行；CUDA Stream 是设备工作队列，不等同于 CPU 线程。
- TP/PP/DP/EP 等并行配置会引入跨 GPU 或跨进程通信。

所以端到端请求不是一条可以简单用 Python 同步调用栈完整表达的路径。必须同时观察协程、Future、进程通信、设备执行和输出回传。

## 5. 三个协作闭环

### 5.1 请求控制闭环

![请求控制闭环](assets/04-request-control-loop.svg)

请求被接收后，系统需要反复执行“选择工作—执行—更新状态—产生输出”，直到请求完成、被取消或失败。EngineCore 负责迭代编排；Scheduler 负责选择本轮推进对象；输出处理侧负责请求级结果交付。

### 5.2 KV Cache 资源闭环

```text
请求进入调度候选集
    → Scheduler 计算本轮 Token 工作量
    → KVCacheManager 检查/分配/复用逻辑 Block
    → SchedulerOutput 描述本轮执行计划
    → Worker / Model Runner 按缓存映射读写 KV Tensor
    → 请求完成、被抢占或释放
    → KV Block 回收或进入可复用状态
```

必须区分两层：

- KVCacheManager 管理逻辑 Block、请求到 Block 的映射及资源生命周期。
- 实际 KV Tensor 存储在执行侧管理的设备内存中，并由模型执行路径读写。

把 Block 元数据管理直接等同于 GPU Tensor 分配，会混淆控制面和数据面。

### 5.3 模型执行闭环

```text
SchedulerOutput
    → Executor
    → Worker
    → Model Runner
    → Model Forward / Attention / Kernel
    → Sampling
    → ModelRunnerOutput
    → EngineCore 状态推进
```

该闭环体现了控制面到数据面的转换：调度结果描述“本轮做什么”，执行侧把它转成设备可执行的 Tensor/元数据和算子调用，最后将结果反馈给 Engine。

## 6. 核心 API 与函数入口索引

| 层次 | 核心入口 | 作用 | 源码定位 |
|---|---|---|---|
| Engine 前端 | `AsyncLLM.generate()` | API Server 启动异步请求生成流程 | [async_llm.py L3438-L3505](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702-L813) |
| Engine 前端 | `AsyncLLM.add_request()` | 接收/组织请求并返回请求输出收集器 | [async_llm.py L2874-L2917](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396-L552) |
| Engine 前端 | `AsyncLLM._add_request()` | 前端登记请求并提交 EngineCore | [async_llm.py L3165-L3196](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553-L572) |
| Engine Core | `EngineCore.__init__()` | 初始化核心配置、执行器和调度控制对象 | [core.py L2398-L2450](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2398-L2450) |
| Engine Core | `EngineCore.step()` | 执行一次 Schedule/Execute/Output 迭代 | [core.py L3364-L3391](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656-L684) |
| Scheduler | `Scheduler.schedule()` | 形成当前迭代的调度输出 | [scheduler.py L3449-L3490](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449-L3490) |
| Executor | `execute_model()` 调用点 | EngineCore 发起非阻塞模型执行 | [core.py L3379-L3391](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L668-L673) |
| GPU Worker | Worker 执行入口 | 设备侧执行环境与任务承载 | [worker 目录](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/worker)；后续专题核验具体函数 |
| Model Runner | GPU Model Runner | 准备输入并驱动模型执行 | [model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)；后续专题核验具体函数 |

## 7. 关键对象关系与状态归属

系统级阅读时，先建立下列对象的语义区分。具体字段和状态转移将在各子系统 LLD 中展开。

| 对象 | 所属阶段 | 主要表达内容 | 不应误解为 |
|---|---|---|---|
| `EngineCoreRequest` | Engine 接入边界 | 进入 EngineCore 的请求描述 | HTTP JSON 或 GPU Tensor |
| `Request` | Engine Core / Scheduler | Engine 内部请求状态与 Token 进度 | API 层 Request Model |
| `SchedulerOutput` | 调度输出 | 本轮要执行的工作和相关元数据 | 模型 Forward 结果 |
| KV Block 元数据 | KV 资源管理 | 逻辑缓存块和请求映射 | KV Tensor 本身 |
| `ModelRunnerOutput` | 执行输出 | 模型执行阶段返回的数据 | 最终 HTTP 响应 |
| `RequestOutput` | Engine 前端输出 | 请求级生成结果 | 原始模型 logits |

状态归属的基本原则：请求生命周期状态由 Engine 请求管理路径维护；本轮执行计划由 Scheduler 形成；KV 资源状态由 KVCacheManager 管理；设备 Tensor 和执行上下文由 Worker/Model Runner 路径管理；请求级输出流由 Engine 前端输出处理路径维护。不要在没有源码证据时把某个状态字段归属到错误的模块。

## 8. 并发、进程与设备边界

### 8.1 AsyncIO 边界

`AsyncLLM.generate()` 是异步生成接口，输出通过异步生成器交给调用方；后台 output handler 与请求处理协作。`await` 是协程挂起点，不等同于创建线程，也不代表下一步一定在另一个 OS 线程运行。

### 8.2 EngineCore 通信边界

`AsyncLLM._add_request()` 中对 `engine_core.add_request_async()` 的 await 表明请求提交跨越 Engine 前端与 EngineCore 的接口边界。其具体传输机制、消息序列化和进程生命周期应在 Engine Core 专题中继续追踪，不在本篇仅凭接口名推断实现细节。

### 8.3 Future 与非阻塞执行

`EngineCore.step()` 调用 `execute_model(..., non_block=True)`，随后通过 Future 等待结果。这表示 EngineCore 可以先发起执行，再在适当位置等待结果；不能把它理解为 GPU kernel 已在 Python 调用点同步完成。

### 8.4 GPU Stream 与分布式通信

GPU Stream 负责设备侧操作的顺序组织；分布式通信可能通过 NCCL 等后端完成。CPU 线程、asyncio task、EngineCore 进程、GPU Stream 和通信 collective 是不同层次的执行实体。

## 9. 异常、取消与资源回收：系统级观察点

本篇不替代异常处理专题，但应先明确端到端失败可能发生的位置：

1. **API/参数校验失败**：请求尚未进入 EngineCore，应由 Serving 层返回协议错误。
2. **输入处理失败**：Renderer/Tokenizer/多模态预处理失败，需阻止非法请求进入执行阶段。
3. **请求提交失败**：前端登记后提交 EngineCore 失败，需要清理请求级输出状态，避免孤儿请求。
4. **执行器/Worker 失败**：执行 Future 异常或 EngineCore 失效，前端输出处理需要感知 Engine 错误。
5. **客户端取消**：取消路径必须同时考虑请求输出侧和 EngineCore 中的请求状态。
6. **正常完成/抢占**：请求退出执行集合后，相关 KV Block 等资源需要按其所有权规则释放或复用。

已核验的取消入口可从 [`AsyncLLM.abort()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L909-L919) 开始阅读：它先处理 OutputProcessor 中的请求，再向 EngineCore 提交 abort 请求。这里再次体现前端输出状态与 EngineCore 请求状态是两个需要协调的边界。

## 10. 性能分析：把端到端延迟拆成阶段

建议把在线请求的性能拆为以下阶段，而不是只看模型 Forward 时间：

| 阶段 | 可观测指标/问题 | 典型分析方向 |
|---|---|---|
| API 接入 | 请求排队、协议处理耗时 | Web Server 并发、请求体解析 |
| 输入处理 | Tokenize/Render/多模态预处理耗时 | CPU 线程池、缓存、预处理并行 |
| Engine 等待 | 请求进入后等待首个调度的时间 | 队列长度、调度周期、Admission |
| Scheduler | 单次 schedule 耗时、Token Budget 利用率 | 请求扫描、KV 分配、抢占 |
| KV Cache | Block 分配失败、Prefix Cache 命中、回收压力 | Block 粒度、碎片、复用和传输 |
| Executor/Worker | 派发和同步开销 | 进程通信、任务粒度、Worker 数量 |
| Model Runner/Kernel | GPU 执行时间、Kernel launch 开销 | Tensor 形状、Kernel、CUDA Graph |
| Distributed | Collective 等待、跨卡传输 | TP/PP 拓扑、带宽、通信计算重叠 |
| 输出处理 | Detokenization、流式发送间隔 | 输出批处理、网络发送和消费者速度 |

对 Linux 内核网络工程师，值得重点建立的性能观念是：**端到端吞吐和延迟由控制面调度、内存资源、计算执行、跨进程/跨设备通信共同决定**。仅优化某个 Kernel 不一定改善整体 TTFT 或 TPOT。

## 11. 测试与源码验证方法

### 11.1 先固定源码版本

```bash
git clone https://github.com/hanhui790127/vllm-v0.35.0-study.git
cd vllm-v0.35.0-study
git checkout v0.35.0-study
git branch --show-current
git rev-parse HEAD
git log -1 --oneline
```

### 11.2 建立跨模块符号地图

```bash
# 核心类和入口函数
rg -n "class (AsyncLLM|EngineCore|Scheduler|KVCacheManager)" vllm
rg -n "def (generate|add_request|step|schedule|abort)" vllm/v1

# 关键对象定义和引用
rg -n "EngineCoreRequest|SchedulerOutput|ModelRunnerOutput|RequestOutput" vllm

# 执行派发与输出回传
rg -n "execute_model|output_handler|add_request_async|abort_requests_async" vllm/v1

# 测试目录定位
find tests -maxdepth 4 -type f | sort | grep -E "(engine|scheduler|kv_cache|worker|executor)"
```

### 11.3 建议验证实验

1. 使用最小文本模型启动服务，发送单条非流式请求，确认基本请求路径。
2. 发送流式请求，观察输出是否按增量返回，并区分 Engine 输出与 SSE 编码。
3. 并发发送多个请求，观察请求进入、调度批次和输出完成的关系。
4. 使用长 Prompt 与短 Prompt 混合请求，观察 Prefill/Decode 工作如何共同进入迭代调度。
5. 中途取消请求，沿 `AsyncLLM.abort()` 追踪前端和 EngineCore 两侧的状态清理。
6. 开启日志/Tracing/Profiler，尝试将端到端时间拆分到输入处理、排队、调度、执行和输出阶段。

实验记录必须注明模型、硬件、并行配置、启动参数和源码 commit；否则不同环境的数据不宜直接比较。

## 12. Linux 内核与网络开发视角的映射

| Linux/系统软件概念 | vLLM 中可对照研究的机制 | 类比边界 |
|---|---|---|
| Socket/协议栈 | HTTP API、SSE 输出 | 仅对应服务接入和数据交付，不是同一协议栈实现 |
| 进程/线程/协程 | API Server、AsyncIO、EngineCore、Worker | 执行实体不同，不能互换概念 |
| IPC/RPC | Engine 前端与 EngineCore、Executor 与 Worker 的协作 | 具体传输方式需按实现核验 |
| 调度器 | Scheduler 的迭代请求/Token 调度 | 不是 CPU CFS 调度器；调度对象不同 |
| 页分配器/内存池 | KV Block 分配、回收和复用 | 仅资源管理思想类比，KV Block 不是物理页 |
| 页表/间接映射 | Block Table 与逻辑 Token 到 KV Block 的映射 | 不是 CPU MMU 页表 |
| DMA/RDMA/零拷贝 | KV Cache Transfer、跨节点数据移动 | 需在 KV Connector/Distributed 具体实现中核验 |
| 网络性能分析 | TTFT、TPOT、排队、通信耗时拆分 | 应把计算、内存和网络开销分开测量 |

## 13. 推荐源码阅读顺序

建议按“先主干、再边界、后细节”的顺序阅读：

1. `AsyncLLM.generate()`：理解请求如何进入异步 Engine 前端。
2. `AsyncLLM._add_request()`：理解请求登记与提交 EngineCore 的边界。
3. `EngineCore.__init__()`：理解核心对象初始化和依赖装配。
4. `EngineCore.step()`：掌握每轮调度、执行和结果等待的主干。
5. `Scheduler.schedule()`：理解本轮工作集如何形成。
6. `KVCacheManager`：理解调度计划如何受到缓存资源约束。
7. Executor → Worker → Model Runner：理解调度计划如何变成设备执行。
8. Output Handler / Output Processor：理解结果如何回到请求级输出流。
9. Distributed / Attention / Kernel：最后进入并行通信与计算内核。

## 14. 核心函数入口总表

| 函数/模块 | 所在文件 | 本篇定位 | 行号核验状态 |
|---|---|---|---|
| `AsyncLLM.add_request()` | `vllm/v1/engine/async_llm.py` | 请求接收 | 已核验：[L2874-L2917](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L396-L552) |
| `AsyncLLM._add_request()` | `vllm/v1/engine/async_llm.py` | 本地登记并提交 EngineCore | 已核验：[L3165-L3196](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L553-L572) |
| `AsyncLLM.generate()` | `vllm/v1/engine/async_llm.py` | API Server 主要异步生成入口 | 已核验：[L3438-L3505](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L702-L813) |
| `AsyncLLM.abort()` | `vllm/v1/engine/async_llm.py` | 请求取消 | 已核验：[L3826-L3845](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L909-L919) |
| `EngineCore.__init__()` | `vllm/v1/engine/core.py` | Engine Core 初始化 | 已核验：[L2398-L2450](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L2398-L2450) |
| `EngineCore.step()` | `vllm/v1/engine/core.py` | 单轮调度和执行主循环 | 已核验：[L3364-L3391](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656-L684) |
| `Scheduler.schedule()` | `vllm/v1/core/sched/scheduler.py` | 迭代调度 | 已核验：[L3449-L3490](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449-L3490) |
| `model_executor.execute_model()` 调用点 | `vllm/v1/engine/core.py` | EngineCore 发起执行 | 已核验调用点：[L3379-L3391](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L668-L673) |
| Worker 执行入口 | `vllm/v1/worker/` | 执行后端承载 | 本篇只定位目录，留待第 07 篇逐函数核验 |
| GPU Model Runner | `vllm/v1/worker/gpu/model_runner.py` | 输入准备与模型执行 | 本篇只定位文件，留待第 08 篇逐函数核验 |
| Output Handler | `vllm/v1/engine/async_llm.py` | 后台输出接收和分发 | 本篇只定位文件，留待第 03 篇逐函数核验 |

## 15. 本篇结论与后续文档衔接

系统级最重要的执行骨架是：

```text
HTTP / Serving
  → Renderer / Input Processor
  → AsyncLLM
  → EngineCore
  → Scheduler + KVCacheManager
  → Executor
  → Worker / Model Runner
  → Model / Attention / Kernel
  → EngineCore 状态推进
  → AsyncLLM 输出处理
  → Serving / HTTP 或 SSE
```

这不是一条单线程同步调用栈，而是由异步请求处理、EngineCore 迭代控制、调度决策、执行器派发、设备计算和输出回传共同组成的运行系统。

下一篇对应 HLD 的 **01 Entrypoints**，将从 CLI/服务启动入口开始，逐层追踪 Server、Router、Serving Handler、Engine 初始化和请求处理 API，补齐本篇在 HTTP 接入层尚未展开的细节。

---

## 附录 A：本篇配套图文件

- `assets/01-system-architecture.svg`：系统分层和主要模块协作关系。
- `assets/02-request-lifecycle.svg`：一次请求的端到端生命周期。
- `assets/03-control-data-execution.svg`：控制流、数据流、执行流的区别。
- `assets/04-request-control-loop.svg`：请求控制闭环。

所有图均为独立 SVG 文件，可直接由 MkDocs Material/GitHub Pages 渲染；图片路径采用相对路径，目录整体复制到文档站点即可。


> **说明：** 当前归档材料中没有独立的 `00` 代码走读文档。为避免伪造原文，附录仅保留整体架构 LLD；端到端源码路径以本篇融合正文及原 LLD 已有内容为准。
