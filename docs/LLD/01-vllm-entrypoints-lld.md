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
- `class LLM`： [约第 2160 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2160)
- `LLM.__init__()`： [第 2384 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2384)
- `LLM.generate()`： [第 2816 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2816)
- `LLM.chat()`： [第 3140 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L3140)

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

- `LLM.__init()` 参数与入口： [第 2384–2476 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2384-L2476)
- 配置归一化与校验： [第 2478–2605 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2478-L2605)
- 构造 `EngineArgs`： [第 2607–2688 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2607-L2688)
- 创建 `LLMEngine`： [第 2690–2707 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2690-L2707)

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

已核验源码： [`LLM.generate()` 第 2816–2927 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2816-L2927)。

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

源码明确说明 `chat()` 将 conversation 转换为 text prompt，并调用 `LLM.generate()`：[`LLM.chat()` 第 3140 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L3140)。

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

源码入口：[`cli/main.py` 第 465–606 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py#L465-L606)。

这段代码的关键不是“调用 serve”，而是实现了一个可扩展的命令注册/分发框架。新增子命令通常通过命令模块的 `cmd_init()` 加入，而不是把所有命令逻辑塞进一个巨大 `main()`。

### 3.3 `ServeSubcommand` 如何接管 `serve`

`vllm/entrypoints/cli/serve.py` 中：

- `ServeSubcommand.name = "serve"` 声明命令名称。
- `ServeSubcommand.subparser_init()` 创建 `serve` 参数解析器，并调用 `make_arg_parser()` 注册大量模型、并行、前端、网络和服务参数。
- `cmd_init()` 返回 `ServeSubcommand()`，供 CLI 主入口注册。
- `ServeSubcommand.validate()` 调用 `validate_parsed_serve_args(args)` 做参数校验。
- `ServeSubcommand.cmd(args)` 才是 `vllm serve` 的主要分发逻辑。

已核验源码：

- `ServeSubcommand` 与 `cmd()`：[`serve.py` 第 1102–1284 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py#L1102-L1284)
- `subparser_init()`、`cmd_init()`：[`serve.py` 第 1285–1316 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py#L1285-L1316)

### 3.4 `ServeSubcommand.cmd()` 的启动分支

`cmd()` 不是无条件启动一个 uvicorn。它先根据参数决定部署模式：

1. 如果命令行位置参数给出 `model_tag`，它覆盖 `args.model`。
2. 如果指定 gRPC，转交 `serve_grpc()`。
3. 检查 Rust frontend 配置。
4. 如果 `--headless`，不启动 HTTP API Server，而是启动 Engine/Core 侧进程。
5. 根据 DP external LB、hybrid LB、multi-port 等参数确定 API Server 数量和进程布局。
6. 按条件进入 `run_dp_supervisor()`、`run_headless()`、`run_multi_api_server()` 或单 API Server 路径 `uvloop.run(run_server(args))`。

源码分支位置：[`ServeSubcommand.cmd()` 第 1110–1284 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py#L1110-L1284)。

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
| `main()` | [`entry.py` 第 944–985 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L944-L985) | 独立 API Server CLI 入口：环境初始化、参数解析、日志和参数校验、启动 event loop |
| `run_server()` | [`entry.py` 第 887–902 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L887-L902) | 单 worker 服务启动：创建监听 socket，进入 worker 生命周期 |
| `run_server_worker()` | [`entry.py` 第 904–942 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L904-L942) | 在上下文管理器中取得 EngineClient，构建 app，等待服务退出并关闭 socket |
| `build_async_engine_client()` | [`entry.py` 第 683 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L683) | 根据 args 取得异步引擎客户端上下文 |
| `build_async_engine_client_from_engine_args()` | [`entry.py` 第 738 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L738) | 从 AsyncEngineArgs 创建 AsyncLLM，并在退出时 shutdown |
| `build_and_serve()` | [`entry.py` 第 808–885 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L808-L885) | 创建 FastAPI app、初始化状态并启动 HTTP serving |

### 4.3 `EngineClient` 为什么是重要抽象

服务端不应该把 HTTP handler 与某个具体引擎实现强耦合。`EngineClient` 抽象了服务端所需的引擎操作，使上层 serving 逻辑可以通过统一接口查询任务能力、提交请求、取消请求、读取输出等。

在当前源码中，`build_async_engine_client_from_engine_args()` 通过 `AsyncLLM.from_vllm_config(...)` 创建异步引擎对象，并将其作为 EngineClient 使用；函数文档也说明客户端可能是进程内 AsyncLLM，也可能走多进程 RPC 路径。

关键代码：[`entry.py` 第 750–806 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L750-L806)。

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

源码：[`entry.py` 第 808–885 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L808-L885)。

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

已核验入口：[`routers.py` 第 378–490 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py#L378-L490)。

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

源码：[`routers.py` 第 434–480 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py#L434-L480)。

---

## 6. `AsyncLLM`：在线请求进入 EngineCore 的关键适配层

### 6.1 为什么 Online 入口使用 AsyncLLM

在线服务必须同时面对大量并发 HTTP 请求、请求取消、客户端断开、流式 token 返回和引擎异步执行。同步地等待每条请求全部结束，会阻塞服务协作并降低并发能力。

`AsyncLLM` 通过异步请求提交和 per-request 输出流，将 API Server 的请求生命周期与 EngineCore 的执行生命周期连接起来。

源码：[`vllm/v1/engine/async_llm.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py)

- `class AsyncLLM`： [第 2344 行附近](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L2344)
- `add_request()`： [第 2874 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L2874)
- `_add_request()`： [第 3165 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3165)
- `generate()`： [第 3438–3610 行附近](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3438-L3610)
- `abort()`： [第 3826 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3826)

### 6.2 `AsyncLLM.generate()` 的职责

源码 docstring 将其描述为 API Server 启动请求的主要函数，并列出关键动作：

1. 创建与请求对应的 AsyncStream/collector。
2. 处理输入。
3. 将请求加入输出处理体系。
4. 将请求提交到独立进程中的 EngineCore。
5. 后台 `output_handler` 持续从 EngineCore 拉取输出，放入该请求自己的异步队列。
6. 调用方迭代 `generate()` 返回的 async generator，逐项拿到 `RequestOutput`。

源码：[`AsyncLLM.generate()` 第 3438–3571 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3438-L3571)。

注意：`generate()` 的返回值不是一个已经生成完毕的 list，而是异步生成器。调用方通过 `async for` 消费输出。请求完成标志 `out.finished` 控制迭代终止。

### 6.3 `add_request()` 与 `_add_request()` 的分工

`generate()` 本身把请求生命周期串起来，真正的输入处理与请求入队委托给 `add_request()`。

从源码可确认的协作动作包括：

- `add_request()` 接收 request id、prompt、sampling/pooling 参数、LoRA、优先级、tokenization kwargs、trace headers 等上下文。
- 输入处理器把用户输入归一化为内部请求表示。
- 输出处理器登记请求，建立 request 与输出队列之间的映射。
- `engine_core.add_request_async(...)` 将内部请求异步提交到 EngineCore。
- 如果提交过程异常，会触发 abort 清理。

关键调用位置：`add_request()` 中向 EngineCore 提交请求的代码见 [`async_llm.py` 第 3149–3161 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3149-L3161)；内部 `_add_request()` 位于 [第 3165 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3165)。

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

- 输出 handler 创建与后台任务：[`async_llm.py` 第 3696–3824 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3696-L3824)
- 取消处理：[`async_llm.py` 第 3572–3588 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3572-L3588)
- `abort()`：[`async_llm.py` 第 3826–3845 行](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3826-L3845)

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
| 1 | `main()` | `vllm/entrypoints/cli/main.py` | [465–606](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/main.py#L465-L606) | CLI 注册与 dispatch |
| 2 | `ServeSubcommand.cmd()` | `vllm/entrypoints/cli/serve.py` | [1110–1284](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py#L1110-L1284) | 启动模式选择 |
| 3 | `ServeSubcommand.subparser_init()` | 同上 | [1285–1312](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py#L1285-L1312) | serve 参数定义 |
| 4 | `ServeSubcommand.cmd_init()` | 同上 | [1314–1316](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/cli/serve.py#L1314-L1316) | 子命令注册 |
| 5 | `run_server()` | `vllm/entrypoints/launchers/api_server/entry.py` | [887–902](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L887-L902) | 单 worker 启动 |
| 6 | `run_server_worker()` | 同上 | [904–942](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L904-L942) | EngineClient 上下文与 app 生命周期 |
| 7 | `build_async_engine_client_from_engine_args()` | 同上 | [738–806](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L738-L806) | AsyncLLM 创建与 shutdown |
| 8 | `build_and_serve()` | 同上 | [808–885](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/entry.py#L808-L885) | app 装配与 HTTP 启动 |
| 9 | `register_api_routers()` | `vllm/entrypoints/launchers/api_server/routers.py` | [378–490](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/launchers/api_server/routers.py#L378-L490) | 任务能力驱动的路由注册 |
| 10 | `AsyncLLM.add_request()` | `vllm/v1/engine/async_llm.py` | [2874 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L2874) | 输入处理与提交请求 |
| 11 | `AsyncLLM.generate()` | 同上 | [3438–3610](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3438-L3610) | 异步请求生命周期 |
| 12 | `AsyncLLM.abort()` | 同上 | [3826–3845](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/async_llm.py#L3826-L3845) | 取消与资源回收 |
| 13 | `LLM.__init__()` | `vllm/entrypoints/llm.py` | [2384–2707](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2384-L2707) | 离线引擎构造 |
| 14 | `LLM.generate()` | 同上 | [2816–2927](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L2816-L2927) | 离线生成入口 |
| 15 | `LLM.chat()` | 同上 | [3140 行起](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/entrypoints/llm.py#L3140) | 对话模板与 generate 复用 |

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
