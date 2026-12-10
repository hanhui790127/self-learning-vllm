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
