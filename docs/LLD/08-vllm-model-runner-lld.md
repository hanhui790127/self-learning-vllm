# vLLM V1：Model Runner：SchedulerOutput 到模型输入、Forward 与输出（详细设计 LLD）

> 对应 HLD：`08-model-runner.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

将调度结果转成 GPU batch、输入 Tensor、位置/序列元数据、KV slot 与 Attention Metadata，驱动 forward 和 sampling。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![Model Runner：SchedulerOutput 到模型输入、Forward 与输出架构边界](assets/08-model-runner-architecture.svg)

将调度结果转成 GPU batch、输入 Tensor、位置/序列元数据、KV slot 与 Attention Metadata，驱动 forward 和 sampling。

### 1.1 主要源码入口

- [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
- [`vllm/v1/worker/gpu/input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py)
- [`vllm/v1/worker/gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)
- [`vllm/v1/outputs.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)
- [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| RequestState | Worker 侧请求状态，记录 token、位置、采样和批次信息 |
| InputBatch | 把多个 RequestState 组织成可执行 batch |
| InputBuffers | 复用的输入 Tensor/buffer，减少每轮分配 |
| query_start_loc | 变长序列在 packed batch 中的边界 |
| BlockTables | 逻辑请求到 KV block 的索引结构 |
| slot_mapping | 当前 token 写入 KV cache 的物理 slot 映射 |
| AttentionMetadata | Attention backend/kernel 执行所需的批次元数据 |
| IntermediateTensors | PP stage 间传递的中间激活 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `GPUModelRunner.execute_model()` | 1 | 以固定分支源码定义/调用点为准 |
| `finish_requests()` | 2 | 以固定分支源码定义/调用点为准 |
| `add_requests()` | 3 | 以固定分支源码定义/调用点为准 |
| `update_requests()` | 4 | 以固定分支源码定义/调用点为准 |
| `gather_batch_req_state()` | 5 | 以固定分支源码定义/调用点为准 |
| `dispatch_cg_and_sync_dp()` | 6 | 以固定分支源码定义/调用点为准 |
| `prepare_inputs()` | 7 | 以固定分支源码定义/调用点为准 |
| `prepare_attn()` | 8 | 以固定分支源码定义/调用点为准 |
| `set_forward_context()` | 9 | 以固定分支源码定义/调用点为准 |
| `sample_tokens()` | 10 | 以固定分支源码定义/调用点为准 |
| `compute_sample_logits()` | 11 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![Model Runner：SchedulerOutput 到模型输入、Forward 与输出核心生命周期](assets/08-model-runner-lifecycle.svg)

1. execute_model() 接收 SchedulerOutput
2. 同步 Worker 侧 RequestState：先 finish/free，再 add/update，保持状态一致
3. gather_batch_req_state() 把请求状态整理成稳定 batch 视图
4. dispatch 选择 Eager / CUDA Graph / uBatch，并处理 DP 同步描述
5. prepare_inputs() 生成 token IDs、positions、query_start_loc 等输入 buffer
6. prepare_attn() 构造 block table、slot mapping 和 attention metadata
7. 组装 model inputs / IntermediateTensors，并设置 forward context
8. 按 PP stage 和执行模式运行 model forward
9. last PP rank 计算 logits 并进入 sampling；非 last rank 传递中间 Tensor
10. AsyncOutput / ModelRunnerOutput 将结果交回 Executor / EngineCore

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. SchedulerOutput → RequestState：控制面计划变成 Worker 本地状态
2. RequestState/InputBatch → prepare_inputs：构造 Tensor 输入
3. BlockTables/slot_mapping → Attention Metadata：把 KV 逻辑映射转为 kernel 可消费描述
4. ModelState/model forward → ModelRunner：模型计算与 runner 编排分层
5. ModelRunnerOutput → EngineCore：执行结果回到调度状态机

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

- 请求状态同步顺序 finish/free then add/update，避免旧状态占用或新状态覆盖冲突
- 零 token step 不代表一定无状态工作，需结合 scheduler output 分支理解
- Prefill 与 Decode 输入形状不同，query_start_loc 等元数据决定变长 batch 解释
- Full CUDA Graph、Piecewise Graph、Eager、uBatch 是不同执行路径，不是不同模型
- PP last rank 与非 last rank 输出合同不同
- AsyncOutput 可能延后真实数据可用时间，不能只看 Python 返回点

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

1. [`vllm/v1/worker/gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)
2. [`vllm/v1/worker/gpu/input_batch.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/input_batch.py)
3. [`vllm/v1/worker/gpu/block_table.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/block_table.py)
4. [`vllm/v1/outputs.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/outputs.py)
5. [`vllm/v1/attention/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/v1/attention/)

### 10.2 本地检索命令

1. `rg -n "def execute_model|def gather_batch_req_state|def prepare_inputs|def prepare_attn|def sample_tokens" vllm/v1/worker/gpu/model_runner.py`
2. `查看 InputBatch / RequestState 定义及增删改入口`
3. `对照 AttentionMetadataBuilder 的输入，追踪 block table 与 slot mapping`
4. `分别检查 eager、full graph、piecewise graph 和 uBatch 分支`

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

将调度结果转成 GPU batch、输入 Tensor、位置/序列元数据、KV slot 与 Attention Metadata，驱动 forward 和 sampling。

必须牢牢记住：

- 请求状态同步顺序 finish/free then add/update，避免旧状态占用或新状态覆盖冲突
- 零 token step 不代表一定无状态工作，需结合 scheduler output 分支理解
- Prefill 与 Decode 输入形状不同，query_start_loc 等元数据决定变长 batch 解释
- Full CUDA Graph、Piecewise Graph、Eager、uBatch 是不同执行路径，不是不同模型

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. Model Runner 在系统中的位置
- 1.1 与前面各层的关系
- 2. GPUModelRunner 的初始化状态
- 2.1 为什么需要 RequestState？
- 2.2 为什么需要 InputBuffers？
- 3. `execute_model()`：Model Runner 主入口
- 3.1 第一步：同步 Worker 侧请求状态
- 3.2 为什么先 finish/free，再 add/update？
- 3.3 零 token step
- 4. Gather Batch Request State：将调度计划转为批次视图
- 4.1 为什么要排序 Request IDs？
- 4.2 Prefill 与 Decode 的分类
- 5. Dispatch：选择 Eager / CUDA Graph / uBatch
- 5.1 为什么需要 BatchExecutionDescriptor？
- 5.2 DP 同步
- 6. `prepare_inputs()`：将请求状态变成模型输入 Tensor
- 6.1 Request Index Mapping
- 6.2 `query_start_loc`
- 6.3 Prefill 输入
- 6.4 Decode 输入
- 6.5 InputBatch 是统一执行结构
- 7. `prepare_attn()`：Block Table、Slot Mapping 与 Attention Metadata
- 7.1 Block Table
- 7.2 Slot Mapping
- 7.3 Attention Metadata
- 8. 构造 Model Inputs 与 Forward Context
- 8.1 `inputs_embeds`
- 8.2 Pipeline Parallel 中间 Tensor
- 8.3 `set_forward_context()`
- 9. Model Forward：Eager、Piecewise Graph、Full Graph

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `GPUModelRunner.execute_model()` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/model_runner.py` |
| 2 | `finish_requests()` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/input_batch.py` |
| 3 | `add_requests()` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/worker/gpu/block_table.py` |
| 4 | `update_requests()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/outputs.py` |
| 5 | `gather_batch_req_state()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 6 | `dispatch_cg_and_sync_dp()` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 7 | `prepare_inputs()` | 对应主流程第 7 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 8 | `prepare_attn()` | 对应主流程第 8 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 9 | `set_forward_context()` | 对应主流程第 9 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 10 | `sample_tokens()` | 对应主流程第 10 阶段，详见第 3/4 节 | `vllm/v1/attention/` |
| 11 | `compute_sample_logits()` | 对应主流程第 11 阶段，详见第 3/4 节 | `vllm/v1/attention/` |

## 附录 B：配套 SVG 资源

- `assets/08-model-runner-architecture.svg`：子系统架构边界图。
- `assets/08-model-runner-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
