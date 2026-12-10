# 04｜Scheduler：请求调度、Token Budget 与 Continuous Batching

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **核心源码：** [`vllm/v1/core/sched/scheduler.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)  
> **相关结构：** [`vllm/v1/core/sched/output.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py)、[`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)

本篇只讨论 Scheduler 如何决定“这一轮让哪些请求执行、每个请求处理多少 token、需要哪些 KV 资源，以及如何把执行计划交给下游”。KV block 的物理组织、prefix cache 的完整算法将在第 05 篇展开；GPU Worker、Model Runner 和 Attention Kernel 的执行细节分别留给后续篇章。

---

## 1. Scheduler 在 V1 架构中的位置

Scheduler 是 EngineCore 每轮执行的调度决策核心。它不负责执行 Transformer，也不负责计算 Attention；它维护请求调度状态，决定本轮执行工作集，并把计划编码为 `SchedulerOutput`。

![Scheduler 上下游结构](assets/scheduler-architecture.svg)

### 1.1 上游输入

Scheduler 所依据的信息主要来自：

- **请求状态：** `Request` 中的 prompt/output token、已计算 token 数、状态、优先级、到达时间、采样参数等。
- **运行队列：** 已进入 RUNNING 的请求，可能正在 Prefill，也可能处于 Decode。
- **等待队列：** 尚未准入的请求，以及因资源不足而被重新排队的请求。
- **缓存资源状态：** `KVCacheManager` 能否为请求分配所需 KV slots，是否存在可复用 prefix。
- **配置与运行约束：** `max_num_batched_tokens`、`max_num_seqs`、`max_num_scheduled_tokens`、chunked prefill、调度策略、并行执行 cadence 等。
- **上一轮执行反馈：** `ModelRunnerOutput`，用于推进请求状态、处理采样结果、结束请求或修正 speculative decoding 相关计数。

### 1.2 下游输出

Scheduler 生成 `SchedulerOutput`，核心语义是“本轮执行计划”，其中包括：

- 新进入本轮执行集合的请求及其必要输入信息；
- 已在运行请求的增量输入信息；
- 每个请求本轮要处理的 token 数；
- speculative decoding 相关 token 信息；
- 本轮被抢占或已结束的请求 ID；
- KV cache / connector / encoder 等需要交给执行侧的元数据。

**重要边界：** `SchedulerOutput` 是 Scheduler 与 Model Executor 之间的数据合同，不是 GPU kernel 参数的简单别名。后续执行层会把它进一步转换为 Model Runner 所需的输入和执行元数据。

---

## 2. 核心调度模型：不是 Prefill 阶段与 Decode 阶段二选一

`Scheduler.schedule()` 的源码注释明确指出：Scheduler 内部没有独立的“Prefill phase”或“Decoding phase”。调度器关注的是每个请求：

- `num_computed_tokens`：已经完成计算的 token 位置；
- `num_tokens_with_spec`：当前需要覆盖的 token 目标位置，考虑 prompt、output 和 speculative token；
- `num_output_placeholders`：异步调度场景下，对尚未返回的输出所做的占位记账。

调度器的目标是：为每个请求分配本轮 token，使其计算进度逐步追上当前 token 目标。

这套抽象能统一覆盖：

1. 普通 Prefill；
2. 普通 Decode；
3. Chunked Prefill；
4. Prefix Cache 命中后从部分计算位置继续；
5. Speculative Decoding；
6. 异步执行和多个 in-flight step；
7. 某些模型特有的 token 对齐与 checkpoint 约束。

### 2.1 用一个简化例子理解

假设请求 A 的 prompt 有 4,000 tokens，当前还没有计算；请求 B 已完成 Prefill，进入 Decode。

在同一轮调度中，Scheduler 可能：

- 为 A 安排 1,024 个 prompt tokens；
- 为 B 安排 1 个新 token；
- 如果剩余 token budget 允许，再为请求 C 准入并安排一段 Prefill。

因此，“Prefill”和“Decode”描述的是请求当前需要完成的工作类型，而不是 Scheduler 每轮只能选择其中一种的全局模式。

---

## 3. 关键数据结构与状态

### 3.1 Request：单个请求的调度状态载体

`Request` 是 Scheduler 决策的基本对象。阅读时尤其要区分以下概念：

| 字段 / 概念 | 含义 | 调度中的用途 |
|---|---|---|
| `request_id` | 请求标识 | 关联队列、KV blocks、输出 |
| `status` | 请求状态 | WAITING / RUNNING / PREEMPTED 等状态迁移 |
| `num_tokens` | 当前请求 token 长度视图 | 判断是否仍有 token 需要计算 |
| `num_tokens_with_spec` | 含 speculative token 的目标 token 数 | 计算本轮待处理量 |
| `num_computed_tokens` | 已计算 token 数 | 计算进度位置 |
| `num_output_placeholders` | 尚未返回的输出占位 | 异步调度时避免重复或越界调度 |
| `priority` | 优先级 | PRIORITY 策略选择 victim |
| `arrival_time` | 到达时间 | 优先级相同时辅助排序 |

注意：不同状态字段并不等价。`num_computed_tokens` 是计算进度，不是输出 token 数；`num_output_placeholders` 也不是已确认生成的 token。

### 3.2 两类预算：Token 预算与请求槽位

Scheduler 初始化和 `schedule()` 中存在多种约束，不能把它们混为一个“batch size”。

| 约束 | 代码概念 | 主要限制对象 |
|---|---|---|
| 单轮 token 工作量 | `max_num_scheduled_tokens` / `token_budget` | 本轮计划处理的 token 总量 |
| 输入 token 预算 | `max_num_batched_tokens` / `input_budget` | 本轮输入侧可容纳的 token 工作量；还需为 draft slots 留空间 |
| 同时运行请求数 | `max_num_seqs` → `max_num_running_reqs` | Model Runner 可承载的运行请求槽位 |
| 活跃请求准入数 | `max_num_active_seqs` → `max_num_active_reqs`（若配置） | 准入 RUNNING 的请求数量上限 |
| Encoder 输入预算 | `max_num_encoder_input_tokens` | 多模态 / Encoder 输入计算量 |
| 单请求模型长度 | `max_model_len` | 防止 token 位置越过模型最大上下文 |

源码中 `max_num_scheduled_tokens` 若显式配置则使用该值，否则回退到 `max_num_batched_tokens`。这两个概念有关联，但不能假设所有配置场景下它们始终相等。

### 3.3 `token_budget` 与 `input_budget` 为什么同时存在？

`token_budget` 是本轮调度总 token 工作量的主预算。`input_budget` 来自 `max_num_batched_tokens`，在 speculative decoding 场景下还要扣除 `draft_slots`，因此代码在计算每个请求本轮 token 数时会同时受两者限制。

可把它理解为：

```text
本请求本轮 token 数
    <= 当前请求尚待计算的 token 数
    <= token_budget 剩余额度
    <= input_budget - draft_slots
    <= max_model_len 允许的剩余位置
```

实际实现还会经过 encoder 输入预算、Mamba block 对齐、prefill lookahead 等额外裁剪，因此这只是理解主干的上界关系，不是完整的可执行公式。

---

## 4. `schedule()`：每一轮如何形成执行计划

源码入口：[`Scheduler.schedule()`，scheduler.py#L3449](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449)

![schedule 决策流程](assets/scheduler-schedule-flow.svg)

### 4.1 初始化本轮状态

每轮开始，Scheduler 准备：

- `scheduled_new_reqs`：本轮新准入的请求；
- `scheduled_running_reqs`：本轮安排执行的既有运行请求；
- `preempted_reqs`：本轮因资源约束而被抢占的请求；
- `req_to_new_blocks`：请求与新分配 KV blocks 的关联；
- `num_scheduled_tokens`：request ID 到本轮 token 数的映射；
- `token_budget`：本轮最大 scheduled token 数；
- `input_budget`：本轮输入 token 预算；
- speculative decoding、encoder 输入和统计相关状态。

若 Scheduler 处于 `PAUSED_ALL`，token budget 被置为 0，本轮不安排请求。若配置了 PP microbatch cap，还会进一步限制预算。

### 4.2 先处理 RUNNING 队列

源码在 `schedule()` 中明确先遍历 `self.running`。

对每个 running request，调度器会检查：

1. 是否已经确定不需要再安排额外 step；
2. 是否满足 pipeline parallel + async scheduling 的 decode cadence；
3. 是否因为 DP prefill balancing 而暂缓当前 prefill chunk；
4. 是否存在尚未完成的 encoder-cache transfer；
5. 计算当前尚待处理的 token 数；
6. 依照 token/input budget、最大模型长度和其他约束裁剪本轮 token 数。

这说明 running 请求并不意味着每一轮都必然被执行。一个请求可能因 cadence、传输等待或预算等条件在本轮被跳过。

### 4.3 长 Prefill 的公平性与 Chunked Prefill

当启用 chunked prefill 且存在多个 eligible requests 时，Scheduler 可以启用 `long_prefill_token_threshold`，避免单个长 Prefill 消耗掉几乎全部 token budget。

若 adaptive threshold 开启，源码还会根据 eligible request 数量计算一个公平份额下限，避免阈值把单个请求切得过小。

对一个长 Prompt，可能形成如下过程：

```text
Prompt:  [--------------------------------------]

Step 1:  [##########..............................]
Step 2:  [..........##########....................]
Step 3:  [....................##########..........]
Step 4:  [..............................##########]
```

每个 chunk 都是独立调度迭代的一部分。请求在多个 step 中逐渐完成 Prefill，而不是必须在一个巨大 batch 中一次性完成。

### 4.4 预算裁剪与模型长度限制

running request 的待处理 token 数，核心上由目标 token 数减去已计算 token 数得到；随后依次受以下条件约束：

- 长 Prefill 阈值；
- 当前 `token_budget`；
- `input_budget - draft_slots`；
- `max_model_len` 剩余位置；
- 特定模型所需的 Mamba block alignment；
- Encoder 输入调度预算；
- 多模块 MTP prefill lookahead。

当裁剪结果为 0 时，源码选择跳过当前请求并继续遍历后续请求，而不是总是直接终止本轮遍历。这意味着调度行为不必严格等价于“遇到第一个无法调度的请求就停止”的简单 FCFS。

### 4.5 KV slots 分配：资源可用性决定是否能真正调度

token 预算允许，并不代表请求一定能执行。Scheduler 还要调用：

```python
new_blocks = self.kv_cache_manager.allocate_slots(
    request,
    num_new_tokens,
    num_lookahead_tokens=self.num_lookahead_tokens,
)
```

这一步是 Scheduler 与 KV Cache Manager 的关键边界：

- Scheduler 决定“我希望本轮给这个请求安排多少 token”；
- KV Cache Manager 判断“为了这些 token，是否能提供足够的 KV cache slots”；
- 分配成功，Scheduler 才能把该请求纳入本轮执行计划；
- 分配失败，则可能触发抢占逻辑，或因为异步 connector 的 pending block frees 而暂时无法立即处理。

本篇不展开 block pool、prefix hash、block refcount、copy-on-write 等机制；这些属于第 05 篇。

### 4.6 分配失败与 Preemption

如果 `allocate_slots()` 失败，Scheduler 会尝试选择一个 victim：

- `SchedulingPolicy.PRIORITY`：按 `(priority, arrival_time)` 选择最差优先级请求；
- 其他策略：从 `running` 队列尾部选择请求。

源码随后检查该请求的 blocks 是否能够安全释放。如果不能立即释放（例如 deferred free 等约束），本轮可能无法继续通过抢占获得空间。

若 victim 已经在本轮被安排过，Scheduler 必须撤销其本轮安排，并恢复对应 token/input budget 与相关临时数据；否则本轮计划会留下不一致的资源记账。

若 victim 尚未在本轮执行，则通过 `_preempt_request()` 将其转为 `PREEMPTED`，释放其 KV / encoder 资源，并重新放回 waiting 队列。被抢占请求之后会重新经历准入与计算过程。

**重要：** Preemption 不是简单地把请求从 GPU batch 中删除。它涉及请求状态、KV block 生命周期、异步 in-flight 输出、encoder cache、speculative token 状态以及队列顺序等多个方面。

### 4.7 再处理 WAITING 队列

在运行请求完成本轮处理后，Scheduler 会继续尝试从 waiting 队列准入新请求。准入需要同时满足：

- 活跃请求数限制；
- 本轮 token/input budget；
- KV cache 分配成功；
- 相关 encoder / connector 条件；
- pause、throttle 或其他运行约束。

新请求通常需要先建立 prefix-cache 命中与计算起点等信息，再申请本轮需要的 KV slots。只有满足调度条件，才会进入本轮 `scheduled_new_reqs` 和 `num_scheduled_tokens`。

注意 running 与 waiting 的处理顺序体现了连续批处理的关键：先尽量推进已有运行请求，再利用剩余资源接纳新请求；但具体准入策略还受到调度策略与配置影响。

### 4.8 构造 `SchedulerOutput`

调度决策完成后，Scheduler 组装 `SchedulerOutput`。从系统职责上看，它把 Scheduler 内部的队列和资源状态转化成执行侧可消费的计划。

重点理解以下字段族（以本分支 `output.py` 的实际 dataclass 定义为准）：

| 字段族 | 作用 |
|---|---|
| `scheduled_new_reqs` | 本轮新请求的完整/必要输入描述 |
| `scheduled_cached_reqs` | 已运行请求本轮的增量描述 |
| `num_scheduled_tokens` | 每个请求本轮需要处理的 token 数 |
| `total_num_scheduled_tokens` | 本轮 token 总数 |
| `scheduled_spec_decode_tokens` | speculative decoding 的 token 计划 |
| `preempted_req_ids` | 本轮被抢占请求 ID |
| `finished_req_ids` | 在两轮之间已结束的请求 ID |
| encoder / KV connector metadata | 多模态输入、远端 KV、缓存传输等执行侧元数据 |

不同配置下，输出还可能携带 KV block copies、Mamba prefill checkpoints、结构化输出标志、异步 KV 状态等字段。不要把这些可选字段误认为每个请求、每轮都会存在。

### 4.9 `_update_after_schedule()`：先登记已安排工作

源码在返回 `SchedulerOutput` 前会调用 `_update_after_schedule()`。

该步骤的重要作用是推进调度侧的计算进度记账，并增加 in-flight token 计数。为什么要在模型执行完成之前更新？

因为在异步调度中，Scheduler 可能在上一轮结果尚未完全回传时继续安排后续工作。它必须知道哪些 token 已经被放进 in-flight 执行，避免重复调度同一段输入。

因此需要区分：

- **已安排（scheduled）**：本轮工作已经进入执行计划；
- **已执行完成（completed）**：下游计算已经完成；
- **已采样输出（sampled）**：模型执行后产生并回传的 token。

这三个时间点在同步单轮执行时看起来很接近，在 async / PP 场景下则可能明显分离。

---

## 5. `update_from_output()`：执行结果如何反馈给 Scheduler

`update_from_output(scheduler_output, model_runner_output)` 是 Scheduler 的反馈入口。它把本轮 Model Runner 的输出重新合并到请求生命周期状态中。

主要工作包括：

1. 读取 sampled token IDs、logprobs、pooler output 等模型结果；
2. 处理 KV connector 接收失败、无效 block 等情况；
3. 处理异步执行下的 stale output 和 in-flight token 计数；
4. 将本轮输出与 request ID 对齐；
5. 更新请求生成 token；
6. 检查 stop token、stop string、max_tokens、max_model_len 等结束条件；
7. 完成请求时释放或安排释放相关资源；
8. 对仍需继续执行的请求保留运行状态；
9. 生成 EngineCore 可继续向上游返回的输出结构。

### 5.1 为什么输出要按 request ID 对齐？

执行侧的 batch 是本轮计划的结果，而请求可能在执行期间被取消、结束或抢占。Scheduler 不能简单假设“当前请求队列下标”和“模型输出下标”永远相同。

因此实现中会根据 `model_runner_output.req_ids` 建立 request index 映射，再按本轮 `num_scheduled_tokens` 处理各请求结果。这样可以在请求状态已经变化时正确识别输出归属。

### 5.2 Stale Output：异步执行下的旧结果

当请求被抢占或重置时，可能仍有已经提交给执行侧、但尚未返回的 in-flight 工作。

Scheduler 需要识别这些输出是否已经过期：

- 某些 stale output 仍需被消费，以保持 speculative decoding 等计数的一致性；
- 某些 drop-mode stale output 必须直接丢弃，避免旧结果污染请求新的计算进度；
- `num_stale_output_tokens` 等记账确保异步返回结果不会被错误地当作当前有效进度。

这也是为什么 Preemption 不只是队列操作：它必须和异步执行边界协调。

---

## 6. Continuous Batching：动态批处理的真实含义

![Continuous Batching 时间轴](assets/scheduler-continuous-batching.svg)

Continuous Batching 的核心不是“batch 中的请求始终固定”，而是：

- 每一轮都重新执行调度；
- 已完成请求可以退出；
- 新请求可以在后续 step 加入；
- 正在 Prefill 的请求可以被切分为多个 chunk；
- Decode 请求通常每轮只需处理很少的新增 token；
- 每轮参与执行的请求集合和每个请求的 token 数都可能不同。

### 6.1 与静态 Batch 的区别

| 静态 Batch 思路 | Continuous Batching 思路 |
|---|---|
| 等待一组请求凑齐 | 请求到达后按资源准入 |
| 一个 batch 的生命周期相对固定 | 每轮重新组织执行集合 |
| 慢请求可能拖住整批请求 | 完成请求可退出，空出的资源可被新请求使用 |
| Prefill/Decode 工作量可能差异很大 | Scheduler 按 token 预算混合安排不同工作 |

### 6.2 一个请求的典型状态变化

```text
WAITING
   │  准入成功：token budget + KV slots 等条件满足
   ▼
RUNNING
   │  Prefill 尚未完成：下一轮继续安排 chunk
   │  Prefill 完成：进入持续 Decode
   │  生成停止条件满足：FINISHED
   │  资源不足：PREEMPTED
   ▼
FINISHED / PREEMPTED
                 │
                 └── PREEMPTED 请求释放资源并回到 waiting，等待重新准入
```

这是概念状态图。实际状态枚举和状态更新条件应以 `vllm/v1/request.py` 与 Scheduler 实现为准。

### 6.3 Chunked Prefill 对吞吐和延迟的意义

长 Prompt 若一次性占用大量 token budget，会让其他 Decode 请求等待更久。Chunked Prefill 将长 Prompt 切成多段，使 Scheduler 有机会在不同 step 中穿插其他请求。

它带来的权衡：

- **优势：** 降低长 Prefill 对其他请求的阻塞；改善 Decode 请求的调度机会；提升混合负载下资源利用率。
- **代价：** 请求需要跨多个 step 保存进度；每轮要重新调度；chunk 边界可能受 KV block 对齐、prefix cache 和模型特性限制。
- **注意：** Chunked Prefill 并不意味着 Prefill 和 Decode 使用两个独立 GPU 执行器。

---

## 7. 调度策略与公平性

### 7.1 FCFS 与 Priority 的边界

Scheduler 支持不同调度策略。源码中当 KV allocation 失败需要抢占时，victim 选择会根据 `SchedulingPolicy` 分支：

- Priority 策略：优先级与到达时间共同决定 victim；
- 非 Priority 路径：从 running 队列尾部选择 victim。

这不应被简化成“整个 Scheduler 只有一个全局排序规则”。运行队列遍历、waiting 队列排序、优先级抢占以及某些跳过请求的分支，需要结合各自实现理解。

### 7.2 为什么会跳过队首请求？

例如某个请求因 encoder cache 不足、Mamba block alignment 或 prefill lookahead 限制，本轮可安排 token 数为 0。源码在这类路径中会继续遍历其他请求，让后续可运行请求利用剩余预算。

这提高了资源利用率，但也意味着不能仅凭队列顺序推断每轮执行顺序。

---

## 8. 并发、异步与执行边界

### 8.1 同步路径的直观时序

```text
EngineCore
  ├─ Scheduler.schedule()
  ├─ Model Executor 执行 SchedulerOutput
  └─ Scheduler.update_from_output()
       └─ 更新 Request 状态并产生 EngineCoreOutputs
```

### 8.2 Async / Pipeline Parallel 下的差异

多个 step 可能处于 in-flight 状态。Scheduler 的调度进度可能领先于执行结果回传，因此会使用：

- `num_output_placeholders`：记录尚未回来的输出占位；
- `num_in_flight_tokens`：记录已调度但尚未完成回传的 token；
- `next_decode_eligible_step`：约束某些 PP + async decode 的调度 cadence；
- stale output 相关计数：区分旧执行结果和当前有效输出；
- deferred block free：避免正在执行的 step 仍读写 KV block 时，该 block 被过早复用。

这与 Linux 内核中的异步 I/O / DMA 生命周期有相似之处：提交工作、设备执行完成、完成事件回收资源是不同阶段；不能在提交时就把资源视为已经安全回收。

### 8.3 KV Connector 与 Scheduler 的关系

启用 KV Connector 时，Scheduler 还需协调远端 KV 的加载、保存与本地 block 生命周期。调度器可能因为远端 KV load 状态而暂缓请求，也可能在 connector 结果返回后调整计算进度。

但 Scheduler 并不负责网络传输本身。它组织 connector metadata 和调度时机；具体传输与 Worker 侧行为属于 connector / executor 边界。

---

## 9. 从 Linux 内核开发视角理解 Scheduler

| vLLM Scheduler 概念 | 可类比的系统软件概念 | 类比边界 |
|---|---|---|
| running / waiting 队列 | runnable / wait queue | 请求调度不是 CPU 线程调度 |
| token budget | 每轮工作配额 / quota | token 不是 CPU 时间片 |
| KV allocation | 页框 / 内存资源申请 | KV block 具有模型层和序列生命周期语义 |
| preemption | 任务抢占 / 资源回收 | 被抢占请求可能需要重新计算 KV |
| SchedulerOutput | 提交给执行后端的 work descriptor | 不等于硬件命令队列 |
| update_from_output | completion path / completion processing | 还要处理采样和请求协议语义 |
| deferred block free | 延迟释放 / RCU-like lifetime discipline | 具体同步机制不同，不能视为 RCU 实现 |

建议重点关注三个系统问题：

1. **资源所有权：** 一个 KV block 什么时候分配、什么时候可被复用？
2. **异步生命周期：** 请求被取消或抢占时，已提交执行的工作如何处理？
3. **调度公平性：** 如何在长 Prefill、短 Decode 和新请求之间分配有限 token 与 KV 容量？

---

## 10. 性能分析：应该观察什么

| 指标 / 现象 | 可能说明的问题 | 进一步检查 |
|---|---|---|
| 每轮 scheduled tokens 很低 | token budget 未用满，或请求被资源/状态条件阻塞 | waiting/running 数、KV blocks、connector 状态 |
| waiting 长队列持续增长 | 准入速度低于请求到达速度 | max active seqs、KV 容量、prefill 配额 |
| preemption 频繁 | KV 容量不足或请求工作集过大 | block 分配失败、请求长度分布 |
| 长 Prefill 持续切块 | chunked prefill 正在发挥作用，也可能阈值偏小 | threshold、batch token budget、吞吐/TTFT |
| Decode 延迟抖动 | 长 Prefill、PP cadence、KV transfer 或调度预算竞争 | 每轮调度明细、step latency |
| 大量请求处于 KV fetch wait | 远端 KV 传输成为瓶颈 | connector load stage、传输带宽与完成时间 |
| Scheduler CPU 时间偏高 | 每轮遍历与元数据组装成本可能过高 | 请求数、`num_scheduled_tokens` 数量、profile |

Scheduler 的性能不是只看 GPU 利用率。它决定 GPU 每轮收到怎样的工作集，因此 token budget 使用率、waiting 队列长度、KV 分配失败和调度耗时都值得一起观察。

---

## 11. 源码阅读路线

建议按以下顺序阅读固定分支源码：

1. [`Scheduler.__init__()` 与调度约束初始化](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：看队列、budget、KV manager、policy 和配置如何建立。
2. [`Scheduler.schedule()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449)：主调度算法入口。
3. [`Scheduler._preempt_request()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：理解抢占、释放和回队。
4. [`Scheduler._update_after_schedule()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：理解已调度 token 与 in-flight 状态记账。
5. [`Scheduler.update_from_output()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)：理解执行结果回流、输出 token 更新和结束处理。
6. [`sched/output.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py)：逐字段理解 SchedulerOutput 数据合同。
7. [`kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：只先追 `allocate_slots()`、`get_computed_blocks()`、block free 等 Scheduler 调用边界；完整机制见第 05 篇。
8. [`request_queue.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/request_queue.py)：理解队列和调度策略的具体实现。
9. [`request.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/request.py)：核对请求状态和 token 记账字段。

### 11.1 关键函数入口索引

| 函数 / 结构 | 本篇阅读目的 | 源码 |
|---|---|---|
| `Scheduler.__init__` | 初始化配置、预算、队列、KV manager、connector | [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py) |
| `Scheduler.schedule` | 每轮调度主入口 | [scheduler.py#L3449](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py#L3449) |
| `KVCacheManager.allocate_slots` | 检查并申请 KV slots | [kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py) |
| `Scheduler._preempt_request` | 抢占请求并放回 waiting | [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py) |
| `Scheduler._update_after_schedule` | 推进 scheduled / in-flight token 记账 | [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py) |
| `Scheduler.update_from_output` | 处理执行结果并推进请求生命周期 | [scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py) |
| `SchedulerOutput` | Scheduler 到执行侧的数据合同 | [output.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/output.py) |
| `RequestQueue` / `SchedulingPolicy` | 队列与策略 | [request_queue.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/request_queue.py) |

> 行号策略：本篇只对已通过目标分支 GitHub Blob 页面确认的 `schedule()` 入口标注行号。其他函数仅提供固定分支文件链接，避免因页面渲染、分支更新或文件行号变化而给出未经核实的行号。

---

## 12. 本篇总结

Scheduler 的核心任务不是“把请求放进一个 batch”，而是每轮根据请求进度、token 配额、KV cache 可用性和执行约束，动态构造一个可执行的工作集合。

把主链记成：

```text
Request queues + Request state
          │
          ▼
Scheduler.schedule()
          │
          ├─ running requests
          ├─ waiting admission
          ├─ token/input budget
          ├─ KV slot allocation
          ├─ preemption / requeue
          ▼
SchedulerOutput
          │
          ▼
Model Executor / Workers
          │
          ▼
ModelRunnerOutput
          │
          ▼
Scheduler.update_from_output()
          │
          └─ Request state / output / resource lifecycle
```

对于 Linux 内核开发者，最值得深入的不是把它类比成某种“CPU 调度器”，而是理解它如何在异步执行环境下维护**请求状态、资源所有权、执行计划与完成反馈**的一致性。

**下一篇：05｜KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理。**
