# 01｜Entrypoints：请求入口与 API 接入：LLD 与源码走读融合版

> **文档类型：** 详细设计（LLD）+ 源码走读（Code Walkthrough）融合文档  
> **专题编号：** 01  
> **源码基准：** [hanhui790127/vllm-v0.35.0-study](https://github.com/hanhui790127/vllm-v0.35.0-study)，固定分支 `v0.35.0-study`  
> **融合原则：** 保留原始设计文档与源码走读文档的全部正文；在前部增加本章专属的设计—实现映射、执行链、状态 owner 与异步边界说明。  
> **阅读边界：** 本篇新增融合层不代表所有历史行号均已重新进行源码认证；本轮新增源码证据审计章节；未能从固定分支直接确认的行号继续降级为文件级链接。

## 0. 如何阅读本篇

本篇不是把 LLD 与代码走读简单并排。阅读顺序采用：**设计问题 → 子系统边界 → 运行时执行链 → 对象/状态变化 → 源码落点 → 原文证据**。

- **LLD 视角：** 回答为什么需要该子系统、职责边界在哪里、输入输出合同是什么、状态由谁拥有、有哪些资源与并发约束。
- **源码走读视角：** 回答固定版本中由哪些类/函数承载这些责任、执行顺序是什么、数据如何转换、返回值由谁消费。
- **融合视角：** 将设计责任映射到真实执行路径，并区分直接函数调用、队列/IPC 交接、Future 等待和设备异步执行。

原始 LLD 与源码走读正文均在文末附录完整保留。融合正文负责建立两份材料之间的映射，不以摘要替代原文。

## 1. 本章设计问题与系统定位

**本章核心问题：** 服务从 CLI 启动后，HTTP 请求如何被路由到具体 Serving handler，并获得 AsyncLLM / Engine Client 的服务对象？

**设计关注点：** 追踪服务启动、FastAPI 应用构建、Router 注册、App State 注入以及 Chat/Completion Handler 如何把外部协议请求提交给 vLLM 引擎。

## 2. 设计责任到源码实现的映射

| 设计责任 | 主要源码对象/实现层 | 设计与实现之间的关系 |
|---|---|---|
| **进程入口** | CLI serve / API server launcher | 参数解析、进程启动和服务配置 |
| **应用构建** | FastAPI app builder | 中间件、生命周期回调、路由挂载 |
| **路由分发** | Router / API router | URL、HTTP method 与 handler 的映射 |
| **服务状态** | App State | 引擎实例及 serving 对象的依赖注入 |
| **协议适配** | Chat / Completion Serving | 请求校验、模板/参数适配、响应封装 |
| **引擎交接** | AsyncLLM / Engine Client | 把 API 层请求转交给运行时 |

以上映射用于建立阅读路径，不表示表中对象之间全部是同步直接调用。跨进程、异步任务和设备执行边界需结合原文中的具体调用与通信机制判断。

## 3. 端到端执行链：从输入到输出

1. CLI serve 命令解析参数并进入 API Server 启动路径
2. Launcher 创建并配置 ASGI / FastAPI application
3. Router 注册 OpenAI-compatible API 路由
4. App State 初始化并保存 AsyncLLM、模型信息及 serving 对象
5. HTTP 请求进入 router 对应的 serving handler
6. Handler 完成协议校验、参数适配与响应模式选择
7. Handler 调用 AsyncLLM / input renderer 进入后续请求链路
8. Streaming 或非 streaming 响应由 Serving 层按协议回传

### 3.1 调用链阅读原则

沿链路阅读时，每一步都要回答四个问题：

1. **输入是什么：** 是 API 请求、规范化输入、内部请求对象、调度计划、张量，还是设备元数据？
2. **谁拥有状态：** 当前状态由本层创建、维护，还是仅持有上游传入的快照/句柄？
3. **输出给谁：** 返回值由哪个调用方消费，是否经过队列、IPC、Future 或异步回调？
4. **何时完成：** 函数返回、任务提交、设备执行完成和结果可见是否为同一个时点？

## 4. 核心对象与状态 owner

**本章状态归属结论：** Entrypoints 层通常不拥有 Scheduler 内部 Request 或 KV block 状态。它持有应用生命周期对象、模型/服务配置和请求级协议上下文；请求真正进入引擎后，生命周期由 AsyncLLM 与 Engine Core 路径继续管理。

| 状态/对象类别 | 应追踪的关键问题 | 不应混淆的对象 |
|---|---|---|
| 输入/请求对象 | 谁构造、谁校验、何时转移所有权？ | 外部 API 对象与内部运行时对象 |
| 子系统内部状态 | 哪个模块是权威 owner，谁只是缓存/镜像？ | authoritative state 与 local snapshot |
| 资源/执行对象 | 分配、映射、执行和释放分别由谁负责？ | 逻辑句柄与物理资源 |
| 输出/反馈对象 | 谁生产、谁消费、是否需要反馈更新？ | 中间执行结果与最终用户响应 |

## 5. 并发、异步与资源边界

ASGI 请求协程与 AsyncLLM 的异步接口之间是协程调用边界；Engine Client 之后可能涉及进程间通信。不要把 Router 到 EngineCore 画成必然的同步直接调用。

源码走读中应特别标记：

- 同步函数调用：调用方在当前控制流中直接进入被调函数。
- 协程/后台任务：调用关系存在，但执行可能在 await 或任务调度处让出控制权。
- IPC/队列：数据通过消息通道交接，不等于同一进程内的函数调用。
- Future/异步执行：提交与完成是两个时间点。
- GPU stream/kernel：host 侧 launch 返回不代表设备工作已经完成。

## 6. 关键边界与常见误读

- 把 CLI 启动函数误认为请求处理函数
- 把 FastAPI App State 当作引擎内部状态仓库
- 把 Chat handler 的协议对象直接等同于 EngineInput
- 忽略 streaming 与非 streaming 响应路径的差异

## 7. 源码入口索引（文件级）

以下入口从本章原始材料中已有的固定仓库链接提取；这里只提供文件级导航，不把历史行号提升为本轮已核验结论。

- [`vllm/entrypoints/llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- [`vllm/entrypoints/cli/main.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py)
- [`vllm/entrypoints/cli/serve.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)
- [`vllm/entrypoints/launchers/api_server/entry.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)
- [`vllm/entrypoints/launchers/api_server/routers.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py)
- [`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- [`vllm/entrypoints/launchers/app.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/app.py)
- [`vllm/entrypoints/openai/chat_completion/api_router.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py)
- [`vllm/entrypoints/launchers/api_server/app_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/app_state.py)
- [`vllm/entrypoints/openai/chat_completion/serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)

## 8. 本章学习与核验清单

- [ ] 能用自己的话说明本章的设计目标、上游输入和下游输出。
- [ ] 能区分本章核心对象、状态 owner 与临时执行数据。
- [ ] 能从入口函数跟到关键对象构造、状态更新和返回值消费方。
- [ ] 能区分直接调用、异步任务、IPC/队列和设备执行边界。
- [ ] 能指出异常、取消、资源不足或 shutdown 时状态如何收敛。
- [ ] 对所有需要精确行号的结论，已在固定分支源码中逐项核验。

---

## 9. 源码证据审计：入口层真实控制链（固定分支核验）

> 本节是本轮新增的源码审计层。核验基线固定为 `hanhui790127/vllm-v0.35.0-study@v0.35.0-study`。能从目标分支文件内容直接确认的结论才写为“已核验”；其余保留文件级链接，不用旧文档中的行号冒充当前源码行号。

### 9.1 入口层不是一条单线：至少要区分三类入口

| 入口形态 | 入口对象 | 后续主路径 | 本章边界 |
|---|---|---|---|
| Python Offline API | `vllm.entrypoints.llm.LLM` | 用户调用 `LLM.generate()` / `LLM.chat()`，由 Offline API 组织输入和生成请求 | 不经过 HTTP Router / FastAPI |
| HTTP Online API | `vllm serve` → API Server → Router → Serving handler | Serving handler 调用 `EngineClient` 接口，在线引擎对象在服务生命周期内复用 | 本章重点路径 |
| 其他服务入口 | CLI 子命令及独立 launcher（例如 gRPC、headless、DP supervisor 等） | 由各自子命令和进程拓扑决定 | 不能把所有入口都简化为 OpenAI HTTP API |

**关键纠正：** `vllm serve` 的命令入口、API Server 进程入口、FastAPI 路由入口和 Serving handler 不是同一个函数，也不在同一个抽象层。Offline `LLM` 也是另一条路径，不能画成 `vllm serve` 的前置步骤。

### 9.2 CLI `serve` 的职责是解析启动模式并分派，不直接处理单个 HTTP 请求

目标分支 `vllm/entrypoints/cli/serve.py` 中定义 `ServeSubcommand`，其 `cmd(args)` 根据参数决定运行分支。已核验的分支包括：

- gRPC 模式：导入并运行 `serve_grpc`，然后返回。
- headless 模式：不启动 API Server，并将 `api_server_count` 约束为 0。
- Data Parallel 负载均衡模式：识别 external / hybrid / multi-port 等模式，并校验互斥条件。
- API Server 数量与前端模式：根据配置决定默认 API server 数量，之后再进入相应的 launcher / supervisor 路径。

源码：[`serve.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)（`ServeSubcommand.cmd` 定义可从文件开头附近核验）。

因此，启动拓扑不能被概括为“CLI 调用一次 `run_server()` 就结束”。在多 API Server、DP supervisor、headless 或 Rust frontend 配置下，进程关系和监听职责会变化。

### 9.3 API Server 的装配顺序与 EngineClient 生命周期

目标分支 `vllm/entrypoints/launchers/api_server/entry.py` 可直接确认以下结构：

1. `build_async_engine_client(args, ...)` 将 CLI Namespace 转为 `AsyncEngineArgs`，传播相关配置，再进入 `build_async_engine_client_from_engine_args(...)`。
2. `build_async_engine_client_from_engine_args(...)` 创建 `VllmConfig`，构造 `AsyncLLM`，在上下文管理器中 `yield` 引擎客户端。
3. 上下文退出时，在 `finally` 中调用 `async_llm.shutdown(...)`，所以 EngineClient 生命周期受服务 worker 的上下文管理。
4. `build_and_serve(...)` 先查询 `engine_client.get_supported_tasks()`，读取模型配置，构造 FastAPI app，初始化 app state，最后交给 `serve_http(...)`。
5. `run_server(...)` 建立监听 socket 后进入 `run_server_worker(...)`；worker 在 `async with build_async_engine_client(...)` 生命周期内装配 app 并运行服务。

已核验源码入口：
- [`build_async_engine_client` / `build_async_engine_client_from_engine_args`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L30)
- [`build_and_serve`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L102)
- [`run_server` / `run_server_worker`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)

### 9.4 Router 注册是能力驱动的，不应假设所有 endpoint 对所有模型都存在

目标分支 `routers.py` 的 `register_api_routers(args, app, supported_tasks, model_config)`：

- 注册基础 vLLM serve、models、structured decisions、decisions 等 Router。
- 根据 `supported_tasks` 决定是否注册 generate、speech-to-text、pooling 等任务路由。
- 根据环境变量、模型配置或启动参数决定是否挂载 dev、RL、checkpoint、fault-tolerance 等额外路由。

源码：[`register_api_routers`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py#L10)。

这说明 Router 是服务能力装配的一部分：**模型支持的任务和启动配置会影响最终 API surface**。不要把“代码仓库里存在某个 Router 文件”误读成“当前 server 实例必然注册该 Router”。

### 9.5 AsyncLLM 是 EngineClient 实现之一，不等于整个 API Server

目标分支 `vllm/v1/engine/async_llm.py` 中 `AsyncLLM` 实现 `EngineClient` 协议。它承接 Serving handler 传入的请求，但 API Server 仍负责 HTTP、ASGI 生命周期、路由和协议响应。

在 `AsyncLLM.add_request(...)` 中，源码可确认其输入可为：

- `EngineCoreRequest`（兼容路径；源码带有弃用提示）；
- `EngineInput`（已渲染输入）；
- 原始 `PromptType`；
- 流式输入 `AsyncGenerator[StreamingInput, None]`。

非流式请求会进入相应的输入处理分支，完成请求对象准备后分配内部 request ID、启动输出 handler，并创建 request output collector。随后 `_add_request(...)` 先登记 `OutputProcessor`，再 `await self.engine_core.add_request_async(request)`。这不是“HTTP handler 直接调用 Scheduler”。

源码：[`AsyncLLM`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 9.6 `generate()` 的输出语义：Async Generator 与后台输出 handler 配合

`AsyncLLM.generate(...)` 不是一次调用就返回完整字符串的普通同步函数。它：

1. 调用 `add_request(...)` 建立请求并取得 `RequestOutputCollector`；
2. 从 collector 中取出输出；
3. 按 `RequestOutput` 逐项 yield 给调用方；
4. 在请求被取消或生成器关闭时执行 abort 清理路径。

与此同时，后台 `output_handler` 持续从 EngineCore 接收输出，并把结果分发给对应请求的 collector。因此应把“请求提交方向”和“输出返回方向”画成两条逻辑流：

- 请求方向：Serving → AsyncLLM → EngineClient / EngineCore；
- 输出方向：EngineCore → AsyncLLM output handler → OutputProcessor / collector → `generate()` 消费者。

源码：[`AsyncLLM`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 9.7 入口层关键对象及其 owner

| 对象 | 创建/管理层 | 本章中的责任 | 不代表什么 |
|---|---|---|---|
| FastAPI `app` | API app builder | 路由、中间件、生命周期、app state 容器 | 不拥有 Scheduler 内部 request 状态 |
| `EngineClient` / `AsyncLLM` | API worker 生命周期 | 提供异步引擎接口、提交请求、关联输出 | 不等于 HTTP server 本身 |
| `supported_tasks` | EngineClient 查询结果 | 影响 Router 能力注册 | 不是某个请求的运行状态 |
| `RequestOutputCollector` | AsyncLLM 请求路径 | 缓冲/交付某个请求的输出 | 不等于 EngineCore 的调度队列 |
| `OutputProcessor` | AsyncLLM | 维护请求与输出流的关联及处理 | 不等于 Scheduler |

### 9.8 入口层状态与错误边界

- **服务初始化失败：** EngineClient 构造与 app 构建处于 worker 生命周期内；上下文管理器负责在退出时 shutdown 已创建的 AsyncLLM。
- **请求参数错误：** Serving / 输入处理路径负责把外部协议错误转换为 API 可见错误；错误请求不应被描述成已经进入 Scheduler。
- **客户端断开/取消：** `generate()` 的取消清理会触发 abort；取消传播与后台线程中止不是一回事。
- **Engine 故障：** AsyncLLM 有独立错误传播和输出 handler 路径，不能把 Engine 死亡当作单个 HTTP handler 普通返回。
- **多进程拓扑：** API server 与 Engine 可能并非同一进程；跨进程边界要按 EngineClient / IPC 实现核验，不可默认直接 Python 调用。

### 9.9 设计—实现一致性审计

| 原设计描述 | 审计结论 | 说明 |
|---|---|---|
| CLI、API Server、Router、Serving 分层 | 已核验 | `serve.py`、`entry.py`、`routers.py` 职责不同 |
| Router 按模型支持任务装配 | 已核验 | `register_api_routers` 接收 `supported_tasks` 并条件注册 |
| AsyncLLM 作为在线 EngineClient | 已核验 | API server builder 构造 `AsyncLLM` 并以 EngineClient 形态 yield |
| 请求提交和输出回传是不同方向 | 已核验 | `add_request` / `engine_core.add_request_async` 与后台 output handler / collector 分工 |
| 所有 HTTP 请求都必经同一 `generate()` 路径 | 不应作此泛化 | Chat、completion、pooling、speech、特殊接口可能调用不同 serving 方法和 EngineClient API |
| 所有部署模式都只有一个 API server worker | 不成立 | DP、headless、Rust frontend、external LB 等模式改变拓扑 |

### 9.10 证据边界与尚未完成的细粒度审计

本轮确认了 CLI serve 分支、API Server EngineClient 生命周期、FastAPI app 装配、任务驱动 Router 注册、AsyncLLM 请求提交/输出回传的主干。以下内容不在本节中宣称已完成逐项审计：

- 每一种 OpenAI endpoint 的 Router → Serving handler → Renderer / EngineClient 逐函数映射；
- 每种 DP / external LB / Rust frontend / gRPC / headless 模式的完整进程拓扑矩阵；
- 每个 HTTP 响应字段与 EngineCore 输出字段的逐字段映射；
- 所有错误码、超时、客户端断开与 shutdown 竞态的完整测试矩阵。

以上边界不影响本章主链路结论，但意味着不能把本章称为“所有入口分支已穷尽证明”。

### 历史源码行号勘误

原始 LLD / Code Walkthrough 附录中部分历史行号与当前固定分支文件长度不一致。本轮已将无法从目标分支直接核验的 GitHub 行号锚点降级为文件级链接，并把历史行号文字改为函数/类定义位置提示。请以第 9 节的证据审计和固定分支当前源码为准；不将旧行号作为当前分支的精确定位。

---

## 附录 A：原始 LLD 文档（全文保留）

> 以下内容为原始 LLD 正文，未以摘要替代。

---

# vLLM V1：Entrypoints 入口层详细设计（LLD）

> 对应 HLD：`01 Entrypoints`  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)  
> 分支：`v0.35.0-study`  
> 文档定位：把“用户如何进入 vLLM”拆解到 CLI、Python API、HTTP API、入口适配层、EngineClient/AsyncLLM 的真实职责与协作边界。

---

## 0. 本篇阅读目标与边界

本篇不把 Entrypoints 简化成几个启动命令。入口层实际承担四类职责：

1. **选择交互形态**：离线 Python 调用、在线 HTTP 服务，以及 CLI 管理/运维命令。
2. **完成启动装配**：解析参数、校验配置、构造引擎配置、选择进程拓扑、创建 EngineClient、初始化 Web App。
3. **完成请求适配**：把不同外部协议的数据转换成 vLLM 内部可处理的 prompt/input、sampling/pooling 参数、request id 和上下文元数据。
4. **完成生命周期协调**：把取消、异常、流式输出、服务退出和引擎关闭连接起来。

本篇重点分析两条主路径：

- **Offline 路径**：`from vllm import LLM` → `LLM(...)` → `LLM.generate()/chat()` → `LLMEngine`。
- **Online 路径**：`vllm serve` → CLI 分发 → `ServeSubcommand.cmd()` → `run_server()` → `AsyncLLM` → FastAPI 路由 → `AsyncLLM.generate()`。

另外会把 `AsyncLLM` 作为在线入口与 EngineCore 之间的关键适配层解释清楚。调度器、KV Cache、GPU Worker、模型执行内部不在本篇展开，它们分别属于后续 LLD。

### 0.1 源码行号规则

本文 GitHub 行号均以 `v0.35.0-study` 分支文件为准。已通过该分支文件页面核对的函数使用行号链接；对于仅确认文件职责、尚未逐行核对的实现，不虚构行号，只给文件链接。不要把上游 `main`、官方文档版本或其他 tag 的行号混用到本篇。

### 0.2 一张图理解入口层

![Entrypoints 总览](assets/05-entrypoints-overview.svg)

入口层不是引擎本身。它负责接收外部调用、整理请求语义、选择同步或异步调用方式，并把请求交给引擎侧接口。离线 API 与在线 API 的主要差异在于调用模型、并发模型和输出交付方式，而不是各自实现一套独立推理内核。

---

## 1. Entrypoints 的分层结构

### 1.1 外部入口、入口适配器与引擎接口

| 层次 | 代表入口/模块 | 核心责任 | 不负责什么 |
|---|---|---|---|
| 用户入口 | `LLM`、`vllm serve`、HTTP API | 暴露稳定、易用的调用接口 | 不直接执行 Attention/GEMM CUDA Kernel |
| 命令分发 | `vllm.entrypoints.cli.main.main`、`ServeSubcommand` | 命令注册、参数解析、校验和 dispatch | 不负责请求级 token 调度 |
| 服务启动器 | `launchers.api_server.entry` | 创建 EngineClient、FastAPI app、监听 HTTP | 不实现 OpenAI 协议业务细节本身 |
| 协议路由 | `launchers.api_server.routers` 及各 API router | 将 URL/HTTP 请求映射到协议处理器 | 不负责 GPU batch 调度 |
| 入口适配层 | `LLM`、`AsyncLLM`、serving 对象 | 参数归一化、输入处理、request 生命周期和输出适配 | 不替代 EngineCore Scheduler |
| 引擎边界 | `LLMEngine` / `EngineClient` / `AsyncLLM` → EngineCore | 接收内部请求并驱动引擎执行 | 入口层不应越过边界直接操作 Worker 内部状态 |

**关键设计原则：入口协议与推理执行解耦。** `LLM.generate()`、HTTP `/v1/...` 和其他 API 最终可以汇聚到统一的引擎能力，但它们在输入校验、协议字段、同步/异步交付、取消语义方面仍有各自的适配逻辑。

### 1.2 入口类型矩阵

| 入口类型 | 用户如何调用 | 典型对象 | 主要执行方式 | 输出形式 |
|---|---|---|---|---|
| Offline completion | `LLM.generate(prompts, params)` | `LLM`、`LLMEngine` | 同步批量调用 | `list[RequestOutput]` |
| Offline chat | `LLM.chat(messages, params)` | `LLM` | chat template → generate | `list[RequestOutput]` |
| Online serving | `vllm serve MODEL` | CLI、FastAPI、`AsyncLLM` | asyncio + HTTP + 异步引擎客户端 | JSON 或 SSE 流 |
| Internal async engine API | `AsyncLLM.generate(...)` | `AsyncLLM` | per-request async generator | `AsyncGenerator[RequestOutput]` |
| Other task APIs | pooling、embedding、rerank、transcription 等 | 各任务 router/serving | 依任务类型选择适配器 | 任务特定响应 |

> 说明：表中的 `AsyncLLM` 是引擎客户端/入口适配对象，不等同于历史版本中的 `AsyncLLMEngine` 命名习惯。分析 v0.35.0-study 时应以该分支真实类和模块为准。

---

## 2. Offline 入口：Python `LLM` 类

### 2.1 对外 API 与内部对象

用户代码通常从顶层包导入：

```python
from vllm import LLM, SamplingParams

llm = LLM(model="<model>")
outputs = llm.generate(
    ["Explain Linux epoll", "Explain KV Cache"],
    SamplingParams(temperature=0.7, max_tokens=128),
)
```

`LLM` 是面向离线推理的同步门面（Facade）。它把模型配置、tokenizer/renderer、引擎初始化和批量请求执行封装在一个对象中。它不是 GPU Worker，也不是 Scheduler。

关键源码：

- [`vllm/entrypoints/llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- `class LLM`： [约对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- `LLM.__init__()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- `LLM.generate()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- `LLM.chat()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)

### 2.2 构造阶段：`LLM.__init__()` 做了什么

入口构造不是简单保存 `model` 字符串。构造函数的核心链路如下：

1. 接收用户给出的模型、tokenizer、dtype、量化、并行、KV Cache、编译、LoRA、多模态等配置。
2. 对部分字典配置进行类型化，例如 KV transfer、Compilation、Structured Outputs、Profiler、Attention 等配置对象。
3. 对不支持的组合进行入口级校验。例如普通单进程 Offline `LLM` 不允许直接使用不匹配的多进程 DP 配置，以免进入不可用/挂起路径。
4. 将参数汇总为 `EngineArgs`。
5. 根据 `EngineArgs` 创建 logging 配置并完成日志初始化。
6. 调用 `LLMEngine.from_engine_args(...)`，创建离线引擎对象。
7. 从引擎读取模型配置、runner 类型、任务能力等信息，并初始化 `LLM` 自身的请求计数、默认采样参数等状态。

源码关键位置：

- `LLM.__init()` 参数与入口： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- 配置归一化与校验： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- 构造 `EngineArgs`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- 创建 `LLMEngine`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)

![LLM 构造流程](assets/06-offline-llm-construction.svg)

#### 2.2.1 `EngineArgs` 是什么角色

`EngineArgs` 是入口参数到引擎配置的转换边界。入口层允许用户用便于使用的参数表达意图；引擎层需要经过校验、补默认值、解析模型配置和并行配置后才能执行。

可以把它理解成：

```text
用户 API 参数
    ↓
EngineArgs（入口参数集合）
    ↓ create_engine_config / engine construction
VllmConfig（引擎内部配置组合）
    ↓
LLMEngine / EngineCore / Executor
```

不要把 `EngineArgs` 和 `VllmConfig` 当成同一个对象：前者更接近 CLI/Python 入口参数承载对象；后者是构建后的引擎配置结构。

### 2.3 `LLM.generate()`：离线生成主入口

`generate()` 是离线文本生成最重要的公开 API。其入口逻辑有明确的分工：

1. 检查当前模型 runner 是否支持 `generate`。
2. 如果用户没有传 `sampling_params`，则通过 `get_default_sampling_params()` 取模型默认值。
3. 把 prompts、参数和附加上下文交给 `_run_completion(...)`。
4. `_run_completion` 负责离线请求准备、请求提交、收集结果和进度显示；底层引擎执行由 `LLMEngine` 承担。
5. 返回与输入 prompt 对应的 `RequestOutput` 列表。

已核验源码： [`LLM.generate()` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)。

这里要区分两个层次：

- `generate()` 是用户可见的 API 入口，负责 API 语义和参数缺省处理。
- `_run_completion()` 是离线 completion 的内部执行辅助路径；它继续处理 prompt 批次和引擎调用，不是另一个独立的用户入口。

**批量语义非常重要。** `prompts` 可以是单条输入，也可以是输入序列。用户把多条 prompt 一次性传入时，vLLM 可以统一组织请求，而不是让用户在 Python 层逐条循环调用。

### 2.4 `LLM.chat()`：对话 API 如何复用 generate

`chat()` 接受 message 列表，而不是已经渲染好的纯 prompt。它的关键工作是把对话结构变成模型可以处理的输入：

1. 接收一条对话或多条对话序列。
2. 结合 tokenizer/chat template、工具定义、模板参数和多模态参数，将 messages 转成模型 prompt。
3. 将转换后的 prompt 交给 `generate()`。
4. 复用相同的离线生成、批处理和引擎执行路径。

源码明确说明 `chat()` 将 conversation 转换为 text prompt，并调用 `LLM.generate()`：[`LLM.chat()` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)。

这意味着 `chat()` 与 `generate()` 不是两套推理引擎：差别主要在输入表达和模板渲染阶段。

### 2.5 Offline 关键调用链

![Offline LLM 调用链](assets/07-offline-request-flow.svg)

```text
用户 Python
  └─ LLM(model=...)
       └─ LLM.__init__
            ├─ 参数归一化 / 校验
            ├─ EngineArgs(...)
            └─ LLMEngine.from_engine_args(...)

用户 Python
  └─ llm.generate(prompts, SamplingParams)
       ├─ runner_type 检查
       ├─ 默认 SamplingParams（必要时）
       └─ _run_completion(...)
            └─ LLMEngine 请求接口
                 └─ V1 Engine Core / Scheduler / Worker（后续篇章）
       └─ list[RequestOutput]
```

### 2.6 Offline 路径中的协作对象

| 对象/函数 | 所在位置 | 在入口链路中的职责 |
|---|---|---|
| `LLM` | `vllm/entrypoints/llm.py` | 同步离线 API 门面 |
| `EngineArgs` | `vllm/engine/arg_utils.py` 等配置模块 | 汇总并验证用户入口配置 |
| `LLMEngine` | `vllm/v1/engine/llm_engine.py` | 离线同步引擎接口 |
| `SamplingParams` | `vllm/sampling_params.py` | 生成策略参数 |
| `PromptType` | `vllm/inputs` | 统一描述输入 prompt 的类型 |
| `RequestOutput` | `vllm/outputs.py` | 面向调用者的结果对象 |

---

## 3. Online 入口：`vllm serve` CLI

### 3.1 CLI 启动命令不是 API Server 本身

用户执行：

```bash
vllm serve <model> --host 0.0.0.0 --port 8000
```

真正的调用过程分成两段：

- **CLI 通用入口**负责发现子命令、解析参数、验证并 dispatch。
- **serve 子命令**负责根据配置选择单 API Server、多 API Server、headless Engine、DP supervisor 等启动拓扑。

源码：

- [`vllm/entrypoints/cli/main.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py)
- [`vllm/entrypoints/cli/serve.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)

### 3.2 CLI 分发入口 `main()`

`vllm.entrypoints.cli.main.main()` 的主要步骤：

1. 首先检查是否需要把 `--omni` 请求委派给 vLLM Omni。
2. 延迟导入各个 CLI 子模块，避免模块在启动早期被不必要地 eager import。
3. 构造 `CMD_MODULES`，其中包括 `openai`、`serve`、`launch`、benchmark、环境收集、kernel 下载、batch、snapshot 等命令模块。
4. 对各命令调用 `cmd_init()`，获取命令对象。
5. 命令对象注册到 argparse subparser，并将 `cmd.cmd` 设置为 dispatch 函数。
6. `parse_args()` 解析命令行。
7. 根据命令名查找命令对象，配置日志、执行 `validate(args)`，最后调用 `args.dispatch_function(args)`。

源码入口：[`cli/main.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py)。

这段代码的关键不是“调用 serve”，而是实现了一个可扩展的命令注册/分发框架。新增子命令通常通过命令模块的 `cmd_init()` 加入，而不是把所有命令逻辑塞进一个巨大 `main()`。

### 3.3 `ServeSubcommand` 如何接管 `serve`

`vllm/entrypoints/cli/serve.py` 中：

- `ServeSubcommand.name = "serve"` 声明命令名称。
- `ServeSubcommand.subparser_init()` 创建 `serve` 参数解析器，并调用 `make_arg_parser()` 注册大量模型、并行、前端、网络和服务参数。
- `cmd_init()` 返回 `ServeSubcommand()`，供 CLI 主入口注册。
- `ServeSubcommand.validate()` 调用 `validate_parsed_serve_args(args)` 做参数校验。
- `ServeSubcommand.cmd(args)` 才是 `vllm serve` 的主要分发逻辑。

已核验源码：

- `ServeSubcommand` 与 `cmd()`：[`serve.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)
- `subparser_init()`、`cmd_init()`：[`serve.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)

### 3.4 `ServeSubcommand.cmd()` 的启动分支

`cmd()` 不是无条件启动一个 uvicorn。它先根据参数决定部署模式：

1. 如果命令行位置参数给出 `model_tag`，它覆盖 `args.model`。
2. 如果指定 gRPC，转交 `serve_grpc()`。
3. 检查 Rust frontend 配置。
4. 如果 `--headless`，不启动 HTTP API Server，而是启动 Engine/Core 侧进程。
5. 根据 DP external LB、hybrid LB、multi-port 等参数确定 API Server 数量和进程布局。
6. 按条件进入 `run_dp_supervisor()`、`run_headless()`、`run_multi_api_server()` 或单 API Server 路径 `uvloop.run(run_server(args))`。

源码分支位置：[`ServeSubcommand.cmd()` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)。

**学习时不要把所有部署拓扑都当成默认路径。** 对第一次追踪入口，先以最常见的单 API Server 路径为主线：

```text
vllm serve MODEL
  → cli.main.main()
  → ServeSubcommand.cmd(args)
  → uvloop.run(run_server(args))
```

多 API Server、headless、DP supervisor 和 Rust frontend 是同一入口下的部署分支，后续可按部署架构专题深入。

![CLI 启动与拓扑分支](assets/08-cli-startup-branches.svg)

---

## 4. Online 服务装配：API Server 与 EngineClient

### 4.1 启动器的核心职责

主要源码：[`vllm/entrypoints/launchers/api_server/entry.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)

服务启动器解决的是“如何把一个引擎客户端装进一个 HTTP 服务”：

- 解析/校验服务启动参数（独立入口模式）。
- 建立监听 socket。
- 构建 EngineClient（底层可使用 AsyncLLM 本地对象或多进程 RPC 客户端路径）。
- 读取支持的任务类型和模型配置。
- 构建 FastAPI app。
- 初始化 `app.state` 中的 serving/engine 对象。
- 注册路由并通过 HTTP server 开始监听。
- 在服务退出时关闭 socket 和引擎资源。

### 4.2 `main()`、`run_server()`、`run_server_worker()` 的层次

| 函数 | 源码位置 | 责任 |
|---|---|---|
| `main()` | [`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 独立 API Server CLI 入口：环境初始化、参数解析、日志和参数校验、启动 event loop |
| `run_server()` | [`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 单 worker 服务启动：创建监听 socket，进入 worker 生命周期 |
| `run_server_worker()` | [`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 在上下文管理器中取得 EngineClient，构建 app，等待服务退出并关闭 socket |
| `build_async_engine_client()` | [`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 根据 args 取得异步引擎客户端上下文 |
| `build_async_engine_client_from_engine_args()` | [`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 从 AsyncEngineArgs 创建 AsyncLLM，并在退出时 shutdown |
| `build_and_serve()` | [`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 创建 FastAPI app、初始化状态并启动 HTTP serving |

### 4.3 `EngineClient` 为什么是重要抽象

服务端不应该把 HTTP handler 与某个具体引擎实现强耦合。`EngineClient` 抽象了服务端所需的引擎操作，使上层 serving 逻辑可以通过统一接口查询任务能力、提交请求、取消请求、读取输出等。

在当前源码中，`build_async_engine_client_from_engine_args()` 通过 `AsyncLLM.from_vllm_config(...)` 创建异步引擎对象，并将其作为 EngineClient 使用；函数文档也说明客户端可能是进程内 AsyncLLM，也可能走多进程 RPC 路径。

关键代码：[`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)。

要建立正确的架构认识：

- HTTP 层依赖的是 EngineClient 能力。
- EngineClient 的一个重要实现是 `AsyncLLM`。
- AsyncLLM 再与 EngineCore 进行异步协作。
- EngineCore 内部才进入 Scheduler、Executor、Worker 和 Model Runner。

### 4.4 `build_and_serve()` 的装配顺序

函数执行顺序可概括为：

1. 获取 Uvicorn 日志配置。
2. `engine_client.get_supported_tasks()` 获取模型可用任务。
3. 从 `engine_client.model_config` 获取模型配置。
4. `build_app(args, supported_tasks, model_config)` 创建 FastAPI app。
5. `init_app_state(...)` 把引擎客户端、任务能力及 serving 对象初始化到 app state。
6. 调用 `serve_http(...)` 启动 HTTP 服务。

源码：[`entry.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)。

这里有一个重要的依赖顺序：**先有 EngineClient，再构建 app 和 app.state，最后开始接收请求。** 这避免了 HTTP 请求已经进入但后端引擎对象尚未准备好的状态。

---

## 5. HTTP 路由层：URL 到任务处理器

### 5.1 Router 不等于 Serving 实现

`vllm/entrypoints/launchers/api_server/routers.py` 中的 `register_api_routers(...)` 是路由族装配入口：

- 注册 vLLM 自有 serve API。
- 注册 models API。
- 注册 decisions、structured decisions 等 API。
- 根据 `supported_tasks` 注册 generate、pooling、speech-to-text 等任务路由。
- 根据运行配置有条件注册 dev、RL、fault tolerance、checkpoint、scale-out 等路由。

已核验入口：[`routers.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py)。

这说明 API surface 是由模型任务能力和服务配置共同决定的，不是所有模型启动后都无条件暴露完全相同的接口集合。

### 5.2 请求处理的典型分工

一次 OpenAI-compatible 请求通常经过以下逻辑角色（具体路由函数分布在对应 API router 和 serving 模块中）：

| 角色 | 输入/输出 | 责任 |
|---|---|---|
| HTTP route handler | HTTP body → handler 调用 | 路径匹配、协议入口、请求上下文 |
| Protocol model | JSON → Pydantic 请求对象 | 字段类型、默认值、约束和协议结构 |
| Serving handler | 协议请求 → engine 调用 | 业务语义、参数转换、stream/non-stream 分支 |
| Renderer/Input processor | prompt/message → EngineInput | 模板、tokenizer、多模态预处理和内部输入表示 |
| EngineClient | EngineInput + params → async output | 提交、取消、输出流 |
| Response serializer | RequestOutput → HTTP/SSE | 协议响应、增量事件、结束标记 |

**边界提醒：** 不要把 `register_api_routers()` 当作 `/v1/chat/completions` 的具体处理函数。它负责把路由族安装到 FastAPI app；真正的 endpoint handler 和 serving 实现位于各自 API 模块。后续“HTTP Prompt to GPU Kernel”专题会把某一个 API 的 route → protocol → serving → renderer → engine 路径逐函数追踪。

### 5.3 任务能力驱动路由注册

例如 `register_api_routers()` 只有在 `"generate" in supported_tasks` 时才注册 generate API；只有模型支持 pooling task 时才注册 pooling API；transcription/realtime 任务才装配语音路由。

因此启动阶段的 `supported_tasks` 不只是日志信息，而是 API surface 的输入之一。

源码：[`routers.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py)。

---

## 6. `AsyncLLM`：在线请求进入 EngineCore 的关键适配层

### 6.1 为什么 Online 入口使用 AsyncLLM

在线服务必须同时面对大量并发 HTTP 请求、请求取消、客户端断开、流式 token 返回和引擎异步执行。同步地等待每条请求全部结束，会阻塞服务协作并降低并发能力。

`AsyncLLM` 通过异步请求提交和 per-request 输出流，将 API Server 的请求生命周期与 EngineCore 的执行生命周期连接起来。

源码：[`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)

- `class AsyncLLM`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- `add_request()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- `_add_request()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- `generate()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- `abort()`： [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)

### 6.2 `AsyncLLM.generate()` 的职责

源码 docstring 将其描述为 API Server 启动请求的主要函数，并列出关键动作：

1. 创建与请求对应的 AsyncStream/collector。
2. 处理输入。
3. 将请求加入输出处理体系。
4. 将请求提交到独立进程中的 EngineCore。
5. 后台 `output_handler` 持续从 EngineCore 拉取输出，放入该请求自己的异步队列。
6. 调用方迭代 `generate()` 返回的 async generator，逐项拿到 `RequestOutput`。

源码：[`AsyncLLM.generate()` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

注意：`generate()` 的返回值不是一个已经生成完毕的 list，而是异步生成器。调用方通过 `async for` 消费输出。请求完成标志 `out.finished` 控制迭代终止。

### 6.3 `add_request()` 与 `_add_request()` 的分工

`generate()` 本身把请求生命周期串起来，真正的输入处理与请求入队委托给 `add_request()`。

从源码可确认的协作动作包括：

- `add_request()` 接收 request id、prompt、sampling/pooling 参数、LoRA、优先级、tokenization kwargs、trace headers 等上下文。
- 输入处理器把用户输入归一化为内部请求表示。
- 输出处理器登记请求，建立 request 与输出队列之间的映射。
- `engine_core.add_request_async(...)` 将内部请求异步提交到 EngineCore。
- 如果提交过程异常，会触发 abort 清理。

关键调用位置：`add_request()` 中向 EngineCore 提交请求的代码见 [`async_llm.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)；内部 `_add_request()` 位于 [对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)。

### 6.4 后台输出协作与请求取消

在线请求不是“调用 add_request 后就结束”。提交后还有独立的输出回传链路：

- EngineCore 产出 EngineCoreOutput。
- AsyncLLM 的后台 `output_handler` 读取输出并交给 OutputProcessor。
- OutputProcessor 将输出关联到具体 request id，并做输出处理/解码。
- 对应请求的 collector/queue 收到 RequestOutput。
- `generate()` 通过 `yield` 把结果交给 serving handler。
- serving handler 再编码成 JSON 或 SSE chunk。

如果 HTTP 客户端断开或调用方取消 async generator，`AsyncLLM.generate()` 捕获 `CancelledError` / `GeneratorExit` 并调用 `abort()`；`abort()` 同时通知 OutputProcessor 和 EngineCore，防止请求继续占用引擎资源。

源码：

- 输出 handler 创建与后台任务：[`async_llm.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- 取消处理：[`async_llm.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)
- `abort()`：[`async_llm.py` 对应函数定义位置](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)

![Online 请求生命周期](assets/09-online-request-lifecycle.svg)

---

## 7. Offline 与 Online 的对比：同一个推理核心，不同的入口适配

| 维度 | Offline `LLM` | Online `vllm serve` |
|---|---|---|
| 入口形态 | Python 对象方法 | CLI + HTTP API |
| 核心对象 | `LLM` / `LLMEngine` | FastAPI / EngineClient / `AsyncLLM` |
| 参数输入 | Python 参数对象 | HTTP JSON / Protocol model |
| 并发模型 | 调用方批量提交，接口同步返回 | asyncio、并发请求、异步输出流 |
| 请求标识 | 内部创建/维护 | 服务端生成或传播 request id |
| 输出 | `list[RequestOutput]` | async generator → JSON/SSE |
| 取消 | 调用/进程生命周期 | HTTP disconnect、task cancellation、abort |
| 服务管理 | 用户管理 Python 对象生命周期 | launcher 管理 socket、app、EngineClient 和 worker |
| 主要目标 | 离线批量推理、脚本和应用集成 | 在线服务、API 兼容和多客户端并发 |

两条路径最终都要进入 vLLM 的执行引擎，但不能据此推断它们共享同一个入口函数。它们共享的是更下层的模型执行和调度基础设施。

---

## 8. 入口层的关键协作流程

### 8.1 CLI 与 Server Launcher 协作

```text
shell
  → console script / vllm CLI
  → cli.main.main()
  → CMD_MODULES 注册
  → ServeSubcommand.cmd(args)
  → run_server(args)
  → run_server_worker(...)
  → build_async_engine_client(...)
  → AsyncLLM / EngineClient
  → build_and_serve(...)
  → build_app + init_app_state
  → serve_http / Uvicorn
```

### 8.2 HTTP Handler 与 AsyncLLM 协作

```text
HTTP Request
  → FastAPI Router
  → Protocol Request Object
  → Serving Handler
  → EngineClient.generate(...)
  → AsyncLLM.generate(...)
       ├─ add_request(...)
       │    ├─ input processing
       │    ├─ output processor registration
       │    └─ EngineCore.add_request_async(...)
       ├─ await per-request output queue
       └─ yield RequestOutput
  → Serving Handler
  → JSON / SSE response
```

### 8.3 输出与取消的双向闭环

正常输出方向：`EngineCore → output_handler → OutputProcessor → request queue → AsyncLLM.generate() → HTTP response`。

取消方向：`HTTP disconnect / task cancellation → serving generator cancellation → AsyncLLM.generate() 捕获取消 → abort() → OutputProcessor 清理 + EngineCore.abort_requests_async()`。

![入口层关键协作时序](assets/10-entrypoint-collaboration.svg)

### 8.4 为什么入口层需要多个对象协作

| 协作对象 | 为什么不能省略 |
|---|---|
| CLI command object | 让命令注册、参数校验、命令 dispatch 解耦 |
| EngineArgs / AsyncEngineArgs | 把 CLI/Python 参数转换成引擎可消费的配置 |
| EngineClient | 隔离 API server 与具体引擎客户端实现 |
| FastAPI app.state | 为 request handler 提供共享的模型/引擎/serving 状态 |
| Router | 将 HTTP 路径映射到对应 API 族 |
| Protocol model | 把不可信的外部 JSON 转成结构化、可校验的输入 |
| AsyncLLM | 管理请求提交、异步输出和取消生命周期 |
| OutputProcessor | 将引擎输出转换为请求级结果并关联 request id |

---

## 9. 入口函数索引表（建议按此顺序读源码）

### 9.1 必读入口

| 顺序 | 函数/类 | 文件 | 已核验行号 | 阅读重点 |
|---:|---|---|---|---|
| 1 | `main()` | `vllm/entrypoints/cli/main.py` | [465–606](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py) | CLI 注册与 dispatch |
| 2 | `ServeSubcommand.cmd()` | `vllm/entrypoints/cli/serve.py` | [1110–1284](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py) | 启动模式选择 |
| 3 | `ServeSubcommand.subparser_init()` | 同上 | [1285–1312](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py) | serve 参数定义 |
| 4 | `ServeSubcommand.cmd_init()` | 同上 | [1314–1316](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py) | 子命令注册 |
| 5 | `run_server()` | `vllm/entrypoints/launchers/api_server/entry.py` | [887–902](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | 单 worker 启动 |
| 6 | `run_server_worker()` | 同上 | [904–942](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | EngineClient 上下文与 app 生命周期 |
| 7 | `build_async_engine_client_from_engine_args()` | 同上 | [738–806](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | AsyncLLM 创建与 shutdown |
| 8 | `build_and_serve()` | 同上 | [808–885](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) | app 装配与 HTTP 启动 |
| 9 | `register_api_routers()` | `vllm/entrypoints/launchers/api_server/routers.py` | [378–490](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py) | 任务能力驱动的路由注册 |
| 10 | `AsyncLLM.add_request()` | `vllm/v1/engine/async_llm.py` | [2874 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 输入处理与提交请求 |
| 11 | `AsyncLLM.generate()` | 同上 | [3438–3610](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 异步请求生命周期 |
| 12 | `AsyncLLM.abort()` | 同上 | [3826–3845](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py) | 取消与资源回收 |
| 13 | `LLM.__init__()` | `vllm/entrypoints/llm.py` | [2384–2707](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py) | 离线引擎构造 |
| 14 | `LLM.generate()` | 同上 | [2816–2927](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py) | 离线生成入口 |
| 15 | `LLM.chat()` | 同上 | [3140 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py) | 对话模板与 generate 复用 |

### 9.2 下一层需要继续跟踪的功能函数/模块

下列对象属于入口函数向引擎内部的下一跳。它们是后续专题阅读点；本篇不把未逐行核对的行号写成确定值。

| 对象 | 文件 | 在下一篇/后续专题中要回答的问题 |
|---|---|---|
| `_run_completion()` | `vllm/entrypoints/llm.py` | 离线 prompt 如何批处理、提交、收集结果？ |
| `LLMEngine.from_engine_args()` | `vllm/v1/engine/llm_engine.py` | EngineArgs 如何转成完整 V1 引擎？ |
| `build_app()` | `vllm/entrypoints/launchers/app.py` | FastAPI app 如何建立 middleware、路由和生命周期？ |
| `init_app_state()` | `vllm/entrypoints/launchers/api_server/app_state.py` | EngineClient 如何被注入 app.state，serving handler 如何创建？ |
| `register_vllm_serve_api_routers()` | `vllm/entrypoints/serve` | vLLM 原生 API 路由如何注册？ |
| OpenAI API router / serving handler | `vllm/entrypoints/openai` 及其子包 | Chat/Completion/Responses API 如何映射到 engine？ |
| `AsyncLLM.from_vllm_config()` | `vllm/v1/engine/async_llm.py` | 配置如何创建 AsyncLLM 与后台输出任务？ |
| `EngineCore.add_request_async()` | `vllm/v1/engine` | 内部请求如何跨进程进入 EngineCore？ |

---

## 10. 关键设计问题与工程理解

### 10.1 为什么保留 LLM 与 AsyncLLM 两种入口对象？

两者服务的调用环境不同：离线 API 强调批量、直接、同步的 Python 编程体验；在线 API 强调多客户端并发、请求隔离、异步流式返回和取消。用两个适配对象可以避免让一个类同时承担同步批处理和在线异步服务的全部复杂性。

### 10.2 为什么 HTTP Handler 不直接调用 Scheduler？

Scheduler 是引擎内部的调度组件。HTTP Handler 面向协议和网络生命周期，不应直接持有 Scheduler 内部状态。`EngineClient`/`AsyncLLM` 形成稳定边界：请求进入引擎时由引擎侧完成请求接收和调度；HTTP 层只消费请求级结果。

### 10.3 为什么路由注册依赖 `supported_tasks`？

模型并不一定支持所有任务。启动时先取得任务能力，再按能力注册 API，可以减少无效端点和运行期错误，也使同一 API Server 架构可以服务生成、pooling、语音等不同任务模型。

### 10.4 为什么取消必须贯穿 HTTP、AsyncLLM 和 EngineCore？

只取消 HTTP response coroutine 并不代表 GPU 侧请求停止。若引擎仍继续执行，客户端已经断开但计算资源仍被占用。因此取消必须从外部断开事件传递到 AsyncLLM，再向 OutputProcessor 和 EngineCore 发出 abort。

### 10.5 为什么服务启动使用上下文管理器？

`build_async_engine_client()` / `build_async_engine_client_from_engine_args()` 把创建和销毁放在 async context manager 的生命周期内。这样无论正常退出还是启动/服务异常，都可以在退出上下文时执行引擎 shutdown，降低进程和设备资源泄漏风险。

---

## 11. 建议的源码阅读顺序与调试断点

### 11.1 Offline 路径

1. 在 `LLM.__init__()` 入口停住，观察用户参数如何被归一化。
2. 在 `EngineArgs(...)` 后检查配置对象的字段。
3. 在 `LLMEngine.from_engine_args(...)` 观察入口到引擎的边界。
4. 在 `LLM.generate()` 检查 runner 类型和 SamplingParams 默认值。
5. 进入 `_run_completion()`，跟踪请求批次与返回对象。

### 11.2 Online 路径

1. 在 `cli.main.main()` 的 `parse_args()` 后观察 `args.subparser` 和 dispatch function。
2. 在 `ServeSubcommand.cmd()` 观察 `args.model`、`api_server_count`、`headless`、Rust frontend 与 DP LB 参数。
3. 在 `run_server_worker()` 观察 EngineClient 创建时机。
4. 在 `build_async_engine_client_from_engine_args()` 观察 `AsyncLLM.from_vllm_config()`。
5. 在 `build_and_serve()` 观察 `supported_tasks`、`model_config` 和 `app.state` 初始化。
6. 在 `register_api_routers()` 观察不同任务如何决定 API surface。
7. 在 `AsyncLLM.generate()` 观察 `add_request()`、队列消费和 `yield`。
8. 模拟客户端取消，观察 `abort()` 是否触发 EngineCore abort。

### 11.3 适合 Linux 内核工程师的类比

| vLLM 入口层概念 | 可借鉴的系统软件概念 | 类比边界 |
|---|---|---|
| CLI dispatch | 用户态程序命令分发 | 只是进程启动控制，不是内核调度 |
| FastAPI Router | socket 服务端协议分发 | 类似按协议/路径分发，不等同于内核网络栈 |
| Protocol model | 用户态输入校验与结构化消息 | 不等同于内核 copy_from_user 的安全保证 |
| EngineClient | 子系统接口/抽象层 | 隔离调用者与执行实现 |
| AsyncLLM request queue | 异步消息队列与请求状态机 | 与内核 workqueue/异步完成模型有相似性，但具体语义不同 |
| abort | 请求取消与资源回收路径 | 必须通知真正执行者，而不只是取消上层等待 |
| OutputProcessor | 完成事件处理与结果分发 | 类似异步完成队列的消费端，但还包含模型输出语义 |

---

## 12. 本篇结论：入口层的真实边界

1. `LLM` 是 Offline Python API 的同步门面；构造时把参数转成 `EngineArgs` 并创建 `LLMEngine`。
2. `LLM.generate()` 是离线生成 API；`LLM.chat()` 先做对话模板/输入转换，再复用生成路径。
3. `vllm serve` 先经过 CLI 命令注册、参数解析和 dispatch；`ServeSubcommand.cmd()` 决定具体启动拓扑。
4. API Server launcher 创建 EngineClient、FastAPI app 和 app state，最后启动 HTTP 服务。
5. `register_api_routers()` 按模型任务能力和服务配置安装 API 路由；路由注册不等于 endpoint 业务实现。
6. `AsyncLLM` 是在线 API 与 EngineCore 之间的关键异步适配层：提交请求、管理输出流、处理取消。
7. 正常输出和取消是两条方向相反、必须闭环的协作路径。
8. Offline 与 Online 共享底层推理能力，但入口对象、并发模型、响应交付和生命周期管理不同。

### 下一篇建议

下一篇按 HLD 的 `02 V1 Process Architecture` 继续，重点拆解 API Server、EngineCore、GPU Worker、DP Coordinator 的进程拓扑、启动顺序、IPC/RPC 通道、故障传播和 shutdown 顺序。这样本篇的 `run_server_worker → EngineClient → AsyncLLM` 就能自然衔接到真实多进程执行架构。

---

## 参考源码

- [LLM Python API](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py)
- [CLI main](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py)
- [CLI serve](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)
- [API Server entry](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)
- [API router registration](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py)
- [V1 AsyncLLM](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)


---

## 附录 B：原始源码走读文档（全文保留）

> 以下内容为原始代码走读正文，未以摘要替代。

---

# 01｜Entrypoints：请求入口与 API 接入

> **文档定位：子系统 HLD + LLD**  
> 本篇只研究请求如何进入 vLLM：服务启动、API Server 创建、FastAPI 应用构建、Router 注册、App State 初始化，以及 Chat Serving 如何把请求交给 Engine Client。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study) · `v0.35.0-study`

---

## 0. 本篇边界

本篇的终点是 Serving Handler 将请求交给 Engine Client，例如通过 `engine_client.generate()` 提交生成任务。输入如何经过 Chat Template、Renderer、Tokenizer 和 InputProcessor 转换为 `EngineCoreRequest`，属于下一篇 **02｜Input Processing**。

因此需要区分：

- **API 接入**：网络请求如何到达 Python Handler。
- **Serving 处理**：如何完成协议层校验、参数处理和响应组织。
- **Input Processing**：如何把用户消息转换成 Engine 输入。
- **Engine 执行**：如何调度并执行模型。

![Entrypoints 子系统架构](assets/vllm-v1-entrypoints-architecture.svg)

## 1. Entrypoints 在整体架构中的位置

```text
Client / SDK
   |
   v
HTTP Server
   |
   v
FastAPI Application
   |
   v
API Router
   |
   v
Serving Handler
   |
   +---- 参数/协议校验、请求组织、流式响应
   |
   v
Engine Client (AsyncLLM 等接口)
   |
   v
Input Processing / Engine
```

Entrypoints 主要负责“让外部请求进入系统，并把内部生成结果包装成 API 响应”。它不负责决定本轮执行哪些请求，也不直接管理 GPU KV Cache。

## 2. 服务启动：从 CLI 到 API Server

### 2.1 CLI 入口

**源码文件**：[`vllm/entrypoints/cli/serve.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py)

需要重点识别的入口/分流逻辑：

| 符号 | 职责 | 阅读重点 |
|---|---|---|
| `ServeSubcommand` | 注册 `vllm serve` 子命令及参数 | CLI 参数如何进入服务配置 |
| `cmd()` | serve 命令的主入口 | 解析参数后如何选择启动路径 |
| `run_headless()` | Headless 启动路径 | API Server 与 Engine 服务解耦的场景 |
| `run_multi_api_server()` | 多 API Server 路径 | 多前端进程如何连接 Engine |

普通服务启动路径可概括为：

```text
vllm serve
  -> ServeSubcommand.cmd()
  -> 根据配置选择启动模式
  -> API Server launcher
  -> run_server(...)
  -> 创建 Engine Client / AsyncLLM
  -> 构建 FastAPI App
  -> 启动 HTTP Server
```

这里的启动分支取决于配置和运行模式，不应把所有部署模式都简化成单个 uvicorn 进程。

### 2.2 API Server Launcher

**源码文件**：[`vllm/entrypoints/launchers/api_server/entry.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py)

重点函数：

| 函数 | 职责 | 关注点 |
|---|---|---|
| `build_async_engine_client()` | 构建异步 Engine Client 的上层入口 | Engine 初始化模式与上下文管理 |
| `build_async_engine_client_from_engine_args()` | 从 Engine 参数创建客户端 | EngineArgs 如何转成 Engine 配置 |
| `build_and_serve()` | 组合 App 构建与服务启动 | Server 生命周期和资源持有关系 |
| `run_server()` | 服务运行入口 | 单进程/多进程运行模式分流 |
| `run_server_worker()` | Server Worker 运行逻辑 | Worker 初始化与服务启动 |
| `main()` | launcher 入口 | 命令行/模块启动路径 |

**核心理解：** API Server 并不等于 Engine。API Server 通过 Engine Client 使用 Engine 能力。根据运行模式，Engine 可能与 API Server 位于同一进程，也可能通过进程/通信边界隔离。

### 2.3 AsyncLLM 与 Engine Client 的关系

`AsyncLLM` 是常见的异步 Engine 使用接口，但不要把 `AsyncLLM`、Engine Client 抽象和 Engine Core 混为一个对象：

- API / Serving 侧通过客户端接口提交请求并消费结果。
- AsyncLLM 负责异步请求提交和输出交付相关逻辑。
- Engine Core 负责核心请求状态与执行循环。

要确认具体运行模式，应沿当前配置对应的构造函数继续追踪，而不是仅凭类名推断进程位置。

## 3. FastAPI Application 构建

**源码文件**：[`vllm/entrypoints/launchers/app.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/app.py)

核心函数：`build_app()`。

它属于 Web 应用组装层，重点关注：

- FastAPI 实例创建；
- Router / 子 Router 注册；
- Middleware 注册；
- 异常处理器；
- 插件或扩展路由接入；
- 生命周期回调与 App State 的衔接。

不要将 `build_app()` 误认为模型引擎初始化函数。它构建的是 HTTP 应用容器；Engine Client 和 Serving 对象的创建/注入需要结合 launcher 与 state 初始化路径理解。

## 4. Router 注册与 URL 分发

**源码文件**：[`vllm/entrypoints/launchers/api_server/routers.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py)

关注 `register_api_routers()`：它负责将 API 路由组织到 FastAPI 应用中。不同 API 类型可能由不同模块注册。

Chat Completion 路由：

- 文件：[`vllm/entrypoints/openai/chat_completion/api_router.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py)
- 典型入口：`create_chat_completion()`
- 路由的主要工作：接收请求对象、获取 App State 中对应 Serving Handler、调用 Serving 层处理，并根据结果构造 JSON 或 Streaming Response。

Generate API 的路由注册/状态初始化位于 `vllm/entrypoints/` 下相应的 generate 模块；不要将 OpenAI Chat 路由与 Generate API 路由视为同一套接口。

## 5. App State：把 Serving 对象注入请求路径

**相关源码：**

- [`vllm/entrypoints/launchers/api_server/app_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/app_state.py)
- [`vllm/entrypoints/openai/chat_completion/serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)

重点函数：`init_app_state()`，以及 Chat Serving 对应的初始化逻辑（如 `init_generate_state()` 所在模块）。

App State 的设计价值是：

1. 在应用启动/初始化阶段创建需要长期复用的 Serving 对象；
2. 将这些对象放入应用状态；
3. 请求到达 Router 时，从 `request.app.state` 获取对应 Handler；
4. 避免每个 HTTP 请求都重新构造完整的 Serving / Engine 客户端对象。

Chat 路由通常会从 `app.state` 获取 `openai_serving_chat` 一类对象，再交由它处理请求。

## 6. Chat Serving Handler：协议适配与请求提交

**源码文件**：[`vllm/entrypoints/openai/chat_completion/serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py)

核心类：`OpenAIServingChat`。

### 6.1 Handler 的职责

Serving Handler 处于 API 协议与 Engine 能力之间，主要负责：

- 检查请求参数和模型能力；
- 处理 Chat 请求特有的参数；
- 协调 Chat Template / Renderer；
- 调用 Engine Client 提交生成请求；
- 将 Engine 输出组织成 OpenAI 兼容响应；
- 处理 Streaming 与 Non-streaming 两类响应。

### 6.2 典型函数关系

| 函数/方法 | 职责 | 本篇关注点 |
|---|---|---|
| `render_chat_request()` | 将 Chat 请求送入渲染/输入处理路径 | 这是与下一篇 Input Processing 的关键交界 |
| `_create_chat_completion()` | Chat Completion 的核心处理逻辑 | 请求校验、参数组织、提交 Engine |
| `engine_client.generate()` | 提交生成请求 | 进入异步生成接口，不等于 GPU Kernel 立即执行 |
| `chat_completion_stream_generator()` | 组织流式响应 | 增量输出如何转成 SSE 事件 |
| `chat_completion_full_generator()` | 组织非流式响应 | 收集完整结果并构造 JSON |

### 6.3 装饰器与请求调度辅助逻辑

路由/Serving 路径可能出现 `with_cancellation`、`load_aware_call` 等装饰器。

- `with_cancellation`：把客户端断开/取消等生命周期事件与正在执行的请求关联起来。
- `load_aware_call`：在调用前后结合服务负载或调度策略执行封装逻辑。

阅读装饰器时不要只看 `@decorator` 一行。应找到装饰器定义，理解它返回的 wrapper、wrapper 是否为 async、是否修改参数/返回值，以及是否在 `try/finally` 中执行清理。

## 7. HTTP 请求进入的主路径

![Chat Completion 请求接入流程](assets/vllm-v1-entrypoints-chat-request.svg)

按层理解：

1. **HTTP Server** 接收网络请求。
2. **FastAPI Router** 根据 URL / Method 选择 Chat Completion Handler。
3. **Router Function** 从 App State 获取 `OpenAIServingChat`。
4. **Serving Handler** 处理协议参数、模型能力和请求校验。
5. **render_chat_request()** 将输入交给 Renderer/Input Processing。
6. **engine_client.generate()** 提交生成请求。
7. Serving 根据输出类型组织 SSE 或完整 JSON 响应。

这条路径是逻辑主线。Streaming 场景下，HTTP 响应可能在生成过程中持续发送；Non-streaming 场景通常需要等待完整结果后再返回。

## 8. Streaming 与 Non-streaming 的差异

| 维度 | Streaming | Non-streaming |
|---|---|---|
| 返回时机 | 生成过程中分段返回 | 收集完整结果后返回 |
| HTTP 表现 | 通常为 SSE / StreamingResponse | JSON Response |
| Serving 关注点 | 异步迭代输出、事件编码、结束标志 | 聚合结果、Usage/Finish Reason 等字段 |
| 客户端体验 | 首 Token 延迟更重要 | 总完成时间和整体响应更明显 |
| 资源行为 | 连接在生成期间保持打开 | 请求完成后统一返回 |

注意：Streaming 并不意味着模型每生成一个 Token 就一定立即产生一个网络包。中间可能存在输出聚合、缓冲和调度边界。

## 9. 与下一篇 Input Processing 的边界

本篇最重要的接口边界是：

```text
OpenAIServingChat.render_chat_request()
        |
        v
OnlineRenderer / Renderer
        |
        v
EngineInput
        |
        v
InputProcessor
        |
        v
EngineCoreRequest
```

- `OpenAIServingChat` 仍处于 OpenAI API / Serving 语义中。
- `OnlineRenderer` / `Renderer` 负责把消息与模板转换成模型输入表示。
- `InputProcessor` 负责进一步规范化为 Engine Core 请求对象。

下一篇会拆解 Renderer、Tokenizer、多模态输入、EngineInput、InputProcessor 和异步输入处理。

## 10. 核心函数与源码索引

| 层次 | 符号 | 主要职责 | 源码文件 |
|---|---|---|---|
| CLI | `ServeSubcommand` | 注册 serve 命令 | [`serve.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py) |
| CLI | `cmd()` | serve 启动主入口 | [`serve.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py) |
| Launcher | `build_async_engine_client()` | 构建异步 Engine Client | [`api_server/entry.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py) |
| Launcher | `build_async_engine_client_from_engine_args()` | 从 Engine 参数构建客户端 | 同上 |
| Launcher | `build_and_serve()` / `run_server()` | 组装并启动服务 | 同上 |
| App | `build_app()` | 创建 FastAPI App | [`app.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/app.py) |
| Router | `register_api_routers()` | 注册 API 路由 | [`routers.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py) |
| State | `init_app_state()` | 初始化 App State | [`app_state.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/app_state.py) |
| Chat Router | `create_chat_completion()` | 接收 Chat Completion 请求 | [`api_router.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/api_router.py) |
| Serving | `OpenAIServingChat` | Chat API 业务处理对象 | [`serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py) |
| Serving | `render_chat_request()` | 委托输入渲染 | 同上 |
| Serving | `_create_chat_completion()` | 核心 Chat Completion 处理 | 同上 |
| Engine Client | `engine_client.generate()` | 提交生成请求 | 由实际 Engine Client 实现提供 |
| Response | `chat_completion_stream_generator()` | 组织 SSE 输出 | [`serving.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/openai/chat_completion/serving.py) |
| Response | `chat_completion_full_generator()` | 组织完整 JSON 响应 | 同上 |

> 本文不列未经当前 Blob 页面逐行复核的行号。打开链接后，以 `v0.35.0-study` 分支当前文件为准。

## 11. 建议源码阅读顺序

1. `vllm/entrypoints/cli/serve.py`：从 `vllm serve` 看启动分流。
2. `vllm/entrypoints/launchers/api_server/entry.py`：看 Engine Client 与 Server 的创建。
3. `vllm/entrypoints/launchers/app.py`：看 FastAPI App 组装。
4. `vllm/entrypoints/launchers/api_server/routers.py`：看 Router 注册。
5. `vllm/entrypoints/launchers/api_server/app_state.py`：看 Serving 对象如何注入。
6. `vllm/entrypoints/openai/chat_completion/api_router.py`：看 HTTP Handler。
7. `vllm/entrypoints/openai/chat_completion/serving.py`：看 `OpenAIServingChat` 和请求提交。
8. 跳转到 02 篇：继续追踪 Renderer / InputProcessor。

## 12. 从 Linux 网络开发视角理解 Entrypoints

| 熟悉的系统概念 | 在 Entrypoints 中的对应理解 |
|---|---|
| Socket 接入 / HTTP 服务器 | 请求进入 FastAPI / ASGI Server |
| 路由分发 | URL / Method 到 Router Handler 的映射 |
| 协议解析 | OpenAI 请求 JSON 到 Python 请求对象 |
| 连接生命周期 | Streaming Response 与客户端断开处理 |
| 服务上下文 | App State 中长期持有的 Serving / Engine Client |
| 请求取消 | HTTP 连接状态与后台生成任务的关联 |
| 控制面与数据面分离 | API Server 负责协议接入，Engine Core 负责推理控制 |

Entrypoints 与内核网络栈的相似点在于它们都处于系统边界，负责接入、解析、分发和生命周期管理；但 vLLM API Server 是用户态应用层服务，不是内核协议栈实现。

## 13. 本篇总结

Entrypoints 建立了外部 API 与推理 Runtime 之间的边界。需要牢牢记住：

- CLI / Launcher 负责启动和组装服务；
- FastAPI App / Router 负责 HTTP 应用与路径分发；
- App State 负责提供长期持有的 Serving 对象；
- `OpenAIServingChat` 负责 OpenAI Chat 协议层处理；
- `render_chat_request()` 是通往 Input Processing 的关键入口；
- `engine_client.generate()` 是请求进入异步生成接口的边界，不等于模型已经开始执行。

下一篇：**02｜Input Processing：输入处理系统**。
