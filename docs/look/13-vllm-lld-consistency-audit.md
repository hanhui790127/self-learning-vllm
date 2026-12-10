# vLLM V1：13 篇 LLD 一致性审查与源码深化计划

> 审查对象：`LLD/00`–`LLD/12` 共 13 篇详细设计文档，以及当前 `LLD/assets/` 配套 SVG。
>
> HLD 对照基线：已提供的 `03-engine-core.md` 至 `12-distributed.md`；00–02 以当前 LLD 文档自身的架构衔接关系进行结构审查。
>
> 源码基线：`hanhui790127/vllm-v0.35.0-study`，分支 `v0.35.0-study`。
>
> **审查边界：** 本轮完成的是文档结构、章节覆盖、跨文档接口衔接和资源引用审查。当前工作目录没有该 Git 仓库的源码 checkout，因此本报告不会把尚未实际打开源码定义/调用点的函数签名、行号或调用方向标记为“源码已验证”。后续源码深化必须以该分支的真实文件为依据。

## 0. 本轮增量源码审计状态（2026-12-10）

> 本报告最初形成于尚未进行逐文件源码核验的阶段。以下增量审计记录覆盖了本轮实际读取的固定分支源码，并以各章节新增的 `*-source-audit-validation.json` 作为范围清单。原报告中“本轮未作源码认证”的历史结论不再适用于下表明确列出的函数和代码范围；但也不能将局部审计扩大解释为整个子系统的全部实现均已核验。

| 文档 | 本轮增量审计范围 | 状态说明 |
|---|---|---|
| 00 整体架构 | 修正 EngineCore / AsyncLLM 的历史行号与文件定位，保留系统级控制、数据、执行关系 | 增量核验；全局跨章节调用关系待最终复核 |
| 01 Entrypoints | 请求入口、API 接入、异步请求提交与返回 | 已有源码审计部署包；以 01 validation JSON 为准 |
| 02 Input Processing | 输入处理、Renderer / Processor 与 EngineCore 输入合同 | 已有源码审计部署包；已修复相对交叉引用 |
| 03 Engine Core | ADD 预处理线程边界、busy loop、step / batch queue、输出 socket 与 AsyncLLM 回传 | 已增量核验；旧附录中未核验的历史锚点降级为参考 |
| 04 Scheduler | schedule 主控制流、队列与状态反馈、token budget / 抢占关键路径 | 已有局部源码审计；完整 Worker 字段消费不在本章范围 |
| 05 KV Cache Manager | Coordinator、SingleTypeManager、BlockPool、refcount、free queue、prefix hash、CoW、hybrid hit 收敛 | 已扩展内部算法审计；各专用 Manager 仍有未穷举分支 |
| 06 Executor | 抽象合同、UniProc / Multiproc、Worker 启动、RPC、Future、结果聚合、失败与 shutdown | 已增量核验；SchedulerOutput 全字段消费交由 07/08 |
| 07 GPU Worker | Wrapper / WorkerBase / GPU Worker 生命周期、设备初始化、模型加载、KV 初始化、warmup、PP 执行 | 已增量核验；ModelRunner 内部细节交由 08 |
| 08 Model Runner | RequestState、InputBatch、BlockTables、slot mapping、Attention metadata、forward mode、sample_tokens | 已增量核验；backend/kernel 深入由 10/11 |
| 09 ModelState / Models | ModelState 分派、接口、Default / MambaHybrid 特化状态 | 已增量核验；所有模型类未逐一穷举 |
| 10 Attention Backend | Backend capability、selector、AttentionGroup、metadata builder、KV binding | 已增量核验；具体 Impl→kernel 由 11 |
| 11 CUDA / C++ Kernel | 仓库内 Triton Paged Attention：Impl、wrapper、JIT kernel、2D/3D split-KV、online softmax / reduce | 已核验代表性 Triton Paged Attention read path 与 C++/CUDA `reshape_and_cache_flash` KV write path；其他 native kernel 未逐一穷举 |
| 12 Distributed | WORLD / TP/PP/PCP/DCP/DP group、GroupCoordinator、TP collective、P2P tensor dict、异步 buffer 生命周期 | 已增量核验；NCCL/XCCL 设备通信器、EP all-to-all 与 KV Connector 协议未穷举 |

### 0.1 本轮审计证据与边界

- 所有源码定位固定为 `hanhui790127/vllm-v0.35.0-study@v0.35.0-study`。
- 新增精确行号只用于本轮实际打开并核验的函数定义或调用区间；未核实关系不画成已证实调用边。
- 每章 `*-source-audit-validation.json` 记录了核验文件、函数区间、图表和未覆盖范围。
- 01、02、04、05 使用原 Session 已生成的源码审计部署包；03、06–12 在本轮工作副本上增量更新。
- 原始 LLD / Code Walkthrough 正文保留用于历史对照；其中未重新核验的旧行号不再作为当前源码导航的权威依据。
- 本轮尚未完成最终 00–13 跨章节一致性审计、所有链接逐项在线检查、MkDocs 构建验证和最终 ZIP 解压复验，因此不能标记最终部署包验收通过。

---

![13 篇 LLD 一致性审查与源码深化路径](assets/13-lld-audit-workflow.svg)

## 1. 审查结论

当前 13 篇文档已经形成完整的主题目录，00–02 篇的入口与输入处理说明相对具体；03–12 篇有清晰的子系统边界、主流程提纲和配图，但**尚不能视为完成了源码级详细设计**。

主要原因不是章节数量不足，而是 03–12 篇存在明显的模板化内容：多个关键章节逐字重复，函数表中的“阅读重点”没有解释函数真实职责，主流程多数仍是概念步骤，没有展开到函数内部调用、字段变化、状态迁移和返回值消费方。

因此本轮结论为：

- 文档目录和主题映射：**基本通过**。
- Markdown 图片引用与 SVG 文件存在性：**通过**。
- 03–12 的源码级调用链深度：**未通过，需深化**。
- 13 篇之间的数据对象与状态 owner 一致性：**待源码逐项核验**。
- 函数签名、调用点和行号准确性：**本轮未作源码认证，不得视为已核验**。

## 2. 自动化结构检查结果

### 2.1 文档与图片资源

| 项目 | 检查结果 |
|---|---:|
| LLD Markdown | 13 篇正文 + 1 篇 README |
| `assets/` SVG | 38 个 |
| Markdown 图片引用 | 39 处 |
| 图片引用缺失 | 0 处 |
| 03–12 每篇配图 | 目前均为 2 张 SVG |

所有 Markdown 图片相对路径均能在当前目录中找到对应文件。此项只证明文件引用完整，不代表图中每条箭头都已由源码调用点验证。

### 2.2 03–12 的重复模板

对 03–12 共 10 篇逐段比较，以下五个章节的正文完全相同，均为 10/10 篇重复：

1. `1.2 上下游合同`
2. `2.1 对象生命周期追踪方法`
3. `3.1 入口函数的阅读模板`
4. `4.1 主流程中的关键分界`
5. `5.1 协作时序的理解原则`

这些段落可以作为全系列统一规范，但不应占据每篇详细设计的核心篇幅。每篇应把这些通用原则替换为本子系统特有的输入输出合同、状态 owner、异步边界和异常路径。

### 2.3 关键函数表的具体性不足

03–12 的函数表虽然列出了若干候选 API，但“阅读重点”一列统一写成“以固定分支源码定义/调用点为准”。这句话是核验声明，不是函数功能说明。

详细设计表格至少应给出：

- 函数定义所在文件和类/模块归属；
- 谁调用它、它调用哪些关键下游函数；
- 输入参数中真正影响行为的字段；
- 返回对象及其消费者；
- 主要分支条件和状态副作用；
- 异常/取消/资源释放路径；
- 源码链接（行号仅在实际核验后提供）。

尤其 11 CUDA / C++ Kernel 篇的表格目前以 `torch.ops.vllm.*`、`CUDA kernel launch wrappers` 等类别性占位项为主，尚未列出具体算子注册名、C++ wrapper 和 kernel 实现入口，不能满足“关键入口函数、功能函数”的要求。

### 2.4 第一轮固定分支源码抽样核验（EngineCore / Scheduler / KV Cache）

本轮进一步打开了 `v0.35.0-study` 分支的三个 GitHub 源码文件，对端到端主链做了第一批真实源码抽样核验：

- [`EngineCore.add_request()` 与 `abort_requests()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L520-L566)：`add_request()` 接收的是 `Request` 对象，检查 `request_id` 类型，并检查 pooling task、KV/EC connector 可用性，随后调用 `self.scheduler.add_request(request)`；`abort_immediately` 会触发 abort 路径。
- [`EngineCore.step()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L656-L684)：主迭代先检查 `scheduler.has_requests()`，再 `scheduler.schedule(...)`；当 `total_num_scheduled_tokens > 0` 时提交 `model_executor.execute_model(..., non_block=True)`，通过 `_wait_for_output(future)` 获取结果；若返回 `None`，再调用 `sample_tokens(grammar_output)`；随后处理 abort queue，调用 `scheduler.update_from_output(scheduler_output, model_output)`，最后附加 iteration details / weight version 并返回。
- [`EngineCore._wait_for_output()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py#L693-L696)：它会先调用 `_handle_inputs_while_waiting(future)`，再 `future.result()`。因此不能把它简化成纯粹的 Future 阻塞等待；等待期间存在处理输入的扩展点。
- [`Scheduler.schedule()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449-L3553)：源码注释明确说明调度器并非简单地在 Prefill/Decode 两个阶段间二选一，而是围绕 `num_computed_tokens` 与 `num_tokens_with_spec` 为请求分配本轮 token；初始化 `token_budget` 和 `input_budget`，并考虑 pause、PP microbatch cap、encoder budget、speculative decode 等因素。
- [`KVCacheManager.allocate_slots()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L391-L690)：参数不止 `num_new_tokens`，还包括 prefix-computed blocks、lookahead tokens、external computed tokens、delay caching、encoder tokens、full-sequence admission、reserved blocks、是否已有 scheduled requests，以及跳过 zeroing 的 group IDs。详细设计必须逐项解释这些参数如何影响分配和安全性。

**这批源码证据带来两项文档修订要求：**

1. 03 Engine Core 的主流程必须把 `sample_tokens()` 的条件分支和 abort queue 的处理位置写出来，不能只写成“等待输出后更新 Scheduler”。
2. 04 Scheduler 与 05 KV Cache Manager 必须把双预算、speculative/encoder/KV connector 参数以及 `reserved_blocks` 的保护语义纳入流程，而不能只用“token budget + KV slots”概括。

以上行号均来自当前指定分支打开的源码页面；其他章节尚未抽样核验的函数不能沿用这些核验结论。

## 3. 分篇审查意见

| 篇章 | 当前主题覆盖 | 首要深化任务 |
|---|---|---|
| 00 Overall Architecture | 系统分层、控制/数据/执行流 | 将全局主链的每个边界与 01–12 的具体函数入口建立双向索引；区分逻辑依赖、直接调用和异步消息交接 |
| 01 Entrypoints | Offline/Online、CLI、HTTP、AsyncLLM | 复核 `LLM`、CLI、API Server、Handler、AsyncLLM 的实际装配路径；明确不同 API 路径的分支，不把所有请求合并成一条调用栈 |
| 02 Input Processing | Renderer、Template、Tokenizer、多模态、InputProcessor | 把 `EngineInput` 到 `EngineCoreRequest` 的字段映射具体化；拆分同步/异步、多模态和流式分支 |
| 03 Engine Core | EngineCore、EngineCoreProc、step 主循环 | 展开 `add_request → step → schedule → execute → update → outputs`；确认 Core 与 CoreProc 的进程/算法边界、Future 和输出回传机制 |
| 04 Scheduler | RUNNING/WAITING、预算、抢占、SchedulerOutput | 深入 `schedule()` 的循环顺序、token/input budget、KV 分配失败、抢占回滚、`_update_after_schedule()` 和 stale output 防护 |
| 05 KV Cache Manager | Block、Prefix Cache、Block Pool | 展开 `get_computed_blocks()`、`allocate_slots()`、free/ref count/eviction；追踪 block hash、watermark、reserved blocks、sliding window 和 speculative rollback |
| 06 Executor | execute_model、单/多进程、PP batch queue | 明确 Executor 抽象与具体实现类；展开 `non_block`、Future、RPC、Worker fan-out、结果聚合和 batch queue/deferred step |
| 07 GPU Worker | Worker 初始化、设备、模型和 KV 初始化 | 把 Worker 构造、设备绑定、分布式初始化、load model、KV cache init、warmup、execute_model 的先后依赖画成真实时序 |
| 08 Model Runner | RequestState、InputBatch、prepare inputs/attention、forward | 追踪 SchedulerOutput 字段到 GPU buffer/Tensor 的映射；补齐 request index、query_start_loc、block table、slot mapping、metadata 和 CUDA Graph 分支 |
| 09 Model State / Models | ModelLoader、ModelState、模型 forward | 区分 ModelState 接口与具体模型类；确认模型加载、状态选择、请求状态更新、`model(**model_inputs)`、logits/sampler 的真实调用边界 |
| 10 Attention Backend | Backend/Impl/Builder、Metadata、Paged KV | 把 backend capability 筛选、backend 实例化、metadata builder、Attention layer、Impl.forward 和 KV 写入/读取连成可验证链路 |
| 11 CUDA / C++ Kernels | Extension、CUDA/Triton、执行模型 | 选定代表性算子（至少覆盖 Attention/KV 写入或读取）；追踪 Python 调用、custom-op 注册、C++ wrapper、dispatch、kernel launch、设备实现与测试 |
| 12 Distributed | TP/PP/DP、rank/group、collective、KV transfer | 区分进程拓扑初始化、TP collective、PP send/recv、DP 调度/同步、EP 和 KV Connector；每种通信分别给出调用端、接收端和同步语义 |

## 4. 跨文档必须统一的数据合同

以下对象会跨越多个子系统。后续应建立统一的数据合同表，不能在不同篇章中仅凭概念名称推断字段或所有权。

| 对象 | 至少需要对齐的章节 | 必须回答的问题 |
|---|---|---|
| `EngineCoreRequest` | 02、03、04 | 谁构造？哪些字段在 EngineCore 中被读取/修改？如何关联 Request ID？ |
| `Request` | 03、04、05、08 | Engine/Scheduler/ModelRunner 是否各有不同状态表示？状态 owner 是谁？ |
| `SchedulerOutput` | 04、06、07、08 | 谁构造？包含哪些请求/token/KV 映射？Executor 和 Worker 如何消费？ |
| `ModelRunnerOutput` | 03、04、06、08 | 哪些字段由 GPUModelRunner 产生？谁负责聚合和回写？ |
| `EngineCoreOutputs` | 01、03、04 | 如何从执行结果形成？如何经过输出通道到 OutputProcessor/Serving？ |
| KV block / block table / slot mapping | 04、05、07、08、10、11 | 逻辑 block ID、物理 block、slot 和 Tensor 地址如何映射？谁分配、谁消费、何时释放？ |
| `IntermediateTensors` | 06、07、08、12 | PP stage 边界由谁构造/发送/接收？生命周期和同步点在哪里？ |
| Attention metadata | 08、09、10、11 | 谁构建、谁持有、何时更新？Builder 输出如何传给 AttentionImpl/kernel？ |
| rank / process group | 06、07、08、12 | global/local/group rank 各自作用域；哪个进程创建 group；哪些调用必须 collective 对齐？ |

## 5. 必须明确区分的四类关系

每篇图中所有箭头都应标注关系类型，避免把“同一业务流程”误画成“直接函数调用”。

1. **直接调用（Call）**：A 函数体内直接调用 B，或通过明确可追踪的包装层调用 B。
2. **异步提交/完成（Submit / Completion）**：A 提交任务并返回，B 在线程、进程、设备 stream 或后台 task 中稍后完成。
3. **消息/数据交接（Message / Data Handoff）**：通过队列、IPC、RPC、共享内存、Tensor 或通信 buffer 传递数据。
4. **状态反馈（State Update）**：某个结果被另一组件消费并更新其状态；不一定存在反向直接调用。

尤其 EngineCore ↔ Executor ↔ Worker、AsyncLLM ↔ EngineCore、Scheduler ↔ KVCacheManager、ModelRunner ↔ Attention Backend、TP/PP collective 等关系，必须按真实机制分别画图。

## 6. 修订优先级与顺序

### P0：先修正会影响整套学习路径的接口事实

1. 统一 `EngineCoreRequest → EngineCore → SchedulerOutput → Executor → Worker → ModelRunner` 的数据流。
2. 统一 `ModelRunnerOutput → Scheduler.update_from_output → EngineCoreOutputs → OutputProcessor/Serving` 的回传路径。
3. 明确请求状态、KV block、GPU buffer、模型状态的 owner 与释放时机。
4. 区分直接调用、异步 Future、IPC/RPC、CUDA stream 和 collective。

### P1：补齐 03–12 的真实函数级详细设计

按 03 → 12 顺序逐篇修订。每篇至少包含：

- 入口 API 与调用者；
- 关键功能函数逐个拆解；
- 主要输入字段和返回对象；
- 主流程分支和内部调用链；
- 协作时序（提交路径与完成路径分开）；
- 关键对象生命周期/状态机；
- 异常、取消、资源释放；
- 源码入口索引与测试定位。

### P2：补齐 00–02 的跨篇索引

在 00 中增加 13 篇章节入口地图；在 01/02 中增加到 EngineCore 的接口合同，并链接到 03 的对应小节。保持现有正文技术内容，不做无依据的删改。

## 7. 源码核验工作记录模板

后续每一个关键 API 使用以下表格记录，未核验字段明确写“待核验”，不能推测填充。

| 字段 | 记录内容 |
|---|---|
| Symbol | 函数/类/方法的精确名称 |
| Definition | 定义文件与行号 |
| Caller | 直接调用者及调用位置 |
| Callees | 关键下游调用及调用位置 |
| Inputs | 关键参数、字段、对象来源 |
| Outputs | 返回值、Future、消息或状态变化 |
| Side effects | 队列、状态、KV、Tensor、进程/设备资源变化 |
| Concurrency | asyncio、thread、process、IPC、CUDA stream、collective |
| Error path | 异常传播、取消、重试、清理 |
| Evidence | 固定分支源码链接、测试用例或运行日志 |

## 8. 本轮最终结论

当前 LLD 可以作为**主题框架和学习导航的初稿**，但 03–12 尚需完成源码级展开。最重要的改进不是继续增加通用章节，而是把每个表格中的“待核验”真正变成有证据的函数职责、调用关系、字段映射和状态变化。

后续修订必须坚持：源码未打开不写行号；调用点未确认不画直接调用箭头；数据字段未确认不补造结构；跨进程/设备的异步完成不能简化成同步函数返回。
