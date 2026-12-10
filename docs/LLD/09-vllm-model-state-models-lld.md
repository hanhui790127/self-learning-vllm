# vLLM V1：Model Executor / Models：ModelState、模型接口与 Forward 协作（详细设计 LLD）

> 对应 HLD：`09-model-state-models.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

解释模型如何加载成实例，ModelState 如何承载模型特定的请求状态/输入准备，模型 forward 如何与 Model Runner、Attention 协作。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![Model Executor / Models：ModelState、模型接口与 Forward 协作架构边界](assets/09-model-state-models-architecture.svg)

解释模型如何加载成实例，ModelState 如何承载模型特定的请求状态/输入准备，模型 forward 如何与 Model Runner、Attention 协作。

### 1.1 主要源码入口

- [`vllm/model_executor/model_loader/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/model_loader/)
- [`vllm/model_executor/models/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models/)
- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [`vllm/v1/worker/gpu/model_states/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/)
- [`vllm/model_executor/models/interfaces.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/models/interfaces.py)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| Model | 实际神经网络模块及参数 |
| ModelState | 模型特定运行时状态适配层，不是 EngineCore 请求队列 |
| Model interfaces | 模型能力声明/协议，帮助 Runner 判断支持能力 |
| Encoder cache | 多模态/encoder-decoder 相关缓存状态 |
| IntermediateTensors | PP stage 之间的模型中间激活 |
| model_inputs | 由 Runner/State 组合的 forward 参数集合 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `load_model()` | 1 | 以固定分支源码定义/调用点为准 |
| `init_model_state()` | 2 | 以固定分支源码定义/调用点为准 |
| `get_model_state_cls()` | 3 | 以固定分支源码定义/调用点为准 |
| `ModelState.add_request()` | 4 | 以固定分支源码定义/调用点为准 |
| `ModelState.remove_request()` | 5 | 以固定分支源码定义/调用点为准 |
| `ModelState.preprocess_state()` | 6 | 以固定分支源码定义/调用点为准 |
| `ModelState.prepare_inputs()` | 7 | 以固定分支源码定义/调用点为准 |
| `ModelState.prepare_inputs_embeds()` | 8 | 以固定分支源码定义/调用点为准 |
| `ModelState.prepare_attn()` | 9 | 以固定分支源码定义/调用点为准 |
| `ModelState.postprocess_state()` | 10 | 以固定分支源码定义/调用点为准 |
| `model(**model_inputs)` | 11 | 以固定分支源码定义/调用点为准 |
| `compute_logits()` | 12 | 以固定分支源码定义/调用点为准 |
| `custom_sampler()` | 13 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![Model Executor / Models：ModelState、模型接口与 Forward 协作核心生命周期](assets/09-model-state-models-lifecycle.svg)

1. GPU Worker 调用 load_model()，Model Loader 根据配置/架构选择加载实现
2. 权重与模型结构构造为模型实例，执行设备/并行适配
3. Model Runner 根据模型能力选择 ModelState class
4. init_model_state() 注入 config、model、encoder cache、device 等依赖
5. 请求进入/更新/结束时，ModelState 接收 add/remove/preprocess/postprocess 生命周期事件
6. 每轮执行中 ModelState 协助准备模型特定输入、embedding、attention 或 hybrid state
7. Model Runner 设置 forward context 并调用 model(**model_inputs)
8. 模型返回 hidden states / logits 或 IntermediateTensors
9. compute_logits/custom_sampler 等模型能力接口参与输出路径

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. Model Loader ↔ Worker：把 checkpoint/config 转为设备上的模型实例
2. Model Runner ↔ ModelState：Runner 负责通用执行编排，State 负责模型特定准备
3. ModelState ↔ Model：通过模型能力/结构读取必要状态或调用模型特定方法
4. Model ↔ Attention Backend：模型层统一调用 Attention 接口，后端实现具体 attention
5. Model ↔ Sampler：logits 与模型可选的自定义采样能力协作

### 5.1 协作时序的理解原则

这条链路不是必然的单线程同步调用栈。跨模块箭头表示逻辑依赖或数据交接；真实时序可能由 asyncio task、EngineCore process、Executor Future、Worker process、CUDA stream、NCCL collective 或 KV transfer completion 共同决定。遇到异步路径，应分别画出提交路径和完成回传路径。

## 6. 并发、状态与资源生命周期

本子系统需要重点核验的边界：

| 维度 | 要确认的问题 |
|---|---|
| 请求/对象状态 | 谁是状态 owner？是否存在前端与执行侧两份状态？如何避免 stale update？ |
| 协程/线程 | `async` 是否只提供协程接口，还是显式提交 Executor？任务在哪个线程执行？ |
| 进程/IPC | 是否跨 EngineCore/Worker process？消息如何关联、失败如何传播？ |
| GPU | Tensor/Kernel/Stream/Event 的创建、使用和同步边界在哪里？ |
| 缓存/内存 | 分配、引用、回收和复用由谁负责？何时允许释放？ |
| 分布式 | rank/group 的语义是什么？是否必须所有 rank 参与 collective？ |

## 7. 异常、取消与回收

以下情况需要沿源码分别追踪，不能只看 happy path：

- ModelState 不等于 Model，也不等于 Model Runner
- 能力声明不等于某个模型必然启用对应功能，仍需配置和运行时条件
- 多模态 encoder cache、Mamba/hybrid state 与 decoder KV cache 生命周期不同
- 模型 forward 可能返回中间 Tensor、hidden states 或模型特定结构，不应统一假定为 logits
- 模型加载成功不等于 KV cache / graph warmup 已完成

进一步检查：

- 初始化中途失败：已创建的子对象、进程、设备资源是否逐项清理？
- 执行期间失败：Future/消息队列是否能返回异常？上层是否收到 failure callback？
- 请求取消：前端状态、调度状态、缓存资源和执行中的工作如何协调？
- 正常完成：输出是否已消费后才释放状态？是否存在延迟完成事件？
- 重复/过期事件：是否通过 request ID、step ID、rank 或 generation 做校验？

## 8. 性能分析与可观测性

| 观察层 | 建议拆分的指标 | 常见误判 |
|---|---|---|
| 接入/提交 | 请求排队、输入准备、提交耗时 | 把前端延迟都归为模型计算 |
| 本层核心 | 函数耗时、队列长度、状态迁移次数 | 只看平均值，忽略长尾 |
| 下游执行 | dispatch、设备执行、同步等待、结果聚合 | 把 Future wait 全算作 GPU kernel 时间 |
| 资源 | 分配失败、回收、缓存命中/淘汰、峰值占用 | 把逻辑资源数量当成实际物理内存 |
| 并发/通信 | IPC、collective、网络传输、队列等待 | 把所有通信开销归为 NCCL 或网络 |

建议按一次请求 ID 建立 trace：入口时间、输入完成、Engine 接纳、调度 step、执行提交、执行完成、状态更新、首 token、末 token、资源释放。分布式路径还需附上 DP/TP/PP/EP rank 标识。

## 9. 从 Linux 内核/系统软件视角理解

本专题适合用系统软件方法分析：对象所有权、状态机、队列、异步完成、资源分配、故障传播和 teardown。类比只用于帮助建立思维模型，不代表实现等价：vLLM Scheduler 不是 Linux CFS；KV block 不是 CPU page；CUDA stream 不是 CPU thread；NCCL collective 也不等于普通 socket RPC。

## 10. 源码阅读与验证路线

### 10.1 推荐阅读顺序

1. [`vllm/model_executor/model_loader/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/model_loader/)
2. [`vllm/model_executor/models/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/model_executor/models/)
3. [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
4. [`vllm/v1/worker/gpu/model_states/`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_states/)
5. [`vllm/model_executor/models/interfaces.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/model_executor/models/interfaces.py)

### 10.2 本地检索命令

1. `rg -n "def load_model|class .*ModelLoader" vllm/model_executor/model_loader`
2. `rg -n "def init_model_state|get_model_state_cls|class .*ModelState" vllm/v1/worker`
3. `查看 model interfaces 的能力协议及具体模型实现`
4. `从 ModelRunner 调用 model(**model_inputs) 反向追踪模型 forward 与 Attention 层`

### 10.3 验证记录建议

| 验证项 | 记录内容 |
|---|---|
| 定义位置 | 类/函数的真实定义文件与行号 |
| 调用点 | 直接调用者、条件分支、间接 dispatch |
| 输入输出 | 参数类型、字段、返回对象、side effect |
| 状态所有权 | 哪个对象/进程/设备拥有状态 |
| 测试 | 对应 unit/integration test 和覆盖分支 |
| 未确认项 | 明确标注待核验，不以推测补齐 |

## 11. 本篇核心结论

解释模型如何加载成实例，ModelState 如何承载模型特定的请求状态/输入准备，模型 forward 如何与 Model Runner、Attention 协作。

必须牢牢记住：

- ModelState 不等于 Model，也不等于 Model Runner
- 能力声明不等于某个模型必然启用对应功能，仍需配置和运行时条件
- 多模态 encoder cache、Mamba/hybrid state 与 decoder KV cache 生命周期不同
- 模型 forward 可能返回中间 Tensor、hidden states 或模型特定结构，不应统一假定为 logits

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. 为什么 Model Runner 需要 ModelState
- 1.1 三个核心角色
- 1.2 与 Executor 的区别
- 2. Model Loader：从配置到模型实例
- 2.1 为什么模型加载不直接写在 GPU Worker 里？
- 2.2 模型加载后的工作
- 3. ModelState：模型特定逻辑的接口层
- 3.1 `init_model_state()`：选择具体 State
- 3.2 为什么 model 可以声明自己的 State？
- 4. ModelState 的生命周期
- 4.1 初始化阶段
- 4.2 每轮执行阶段
- 4.3 请求结束阶段
- 5. Model Architecture：真正的神经网络在哪里
- 5.1 `model(**model_inputs)`
- 5.2 Model Forward 的输出
- 6. ModelState 与 Attention Backend 的边界
- 7. ModelState 与多模态输入
- 7.1 Encoder Cache
- 7.2 `prepare_inputs_embeds()`
- 7.3 为什么多模态需要独立 State？
- 8. ModelState 与 Hybrid / Mamba
- 9. 自定义 Sampler 与模型输出语义
- 10. Model Interfaces：模型能力声明
- 10.1 能力声明与实际实现
- 11. 从 Linux 内核 / 系统软件角度理解 ModelState
- 12. 性能与正确性观察点
- 13. 源码阅读路线
- 13.1 关键函数入口索引
- 14. 本篇总结

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `load_model()` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/model_executor/model_loader/` |
| 2 | `init_model_state()` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/model_executor/models/` |
| 3 | `get_model_state_cls()` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/model_runner.py` |
| 4 | `ModelState.add_request()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/model_states/` |
| 5 | `ModelState.remove_request()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 6 | `ModelState.preprocess_state()` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 7 | `ModelState.prepare_inputs()` | 对应主流程第 7 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 8 | `ModelState.prepare_inputs_embeds()` | 对应主流程第 8 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 9 | `ModelState.prepare_attn()` | 对应主流程第 9 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 10 | `ModelState.postprocess_state()` | 对应主流程第 10 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 11 | `model(**model_inputs)` | 对应主流程第 11 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 12 | `compute_logits()` | 对应主流程第 12 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |
| 13 | `custom_sampler()` | 对应主流程第 13 阶段，详见第 3/4 节 | `vllm/model_executor/models/interfaces.py` |

## 附录 B：配套 SVG 资源

- `assets/09-model-state-models-architecture.svg`：子系统架构边界图。
- `assets/09-model-state-models-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
