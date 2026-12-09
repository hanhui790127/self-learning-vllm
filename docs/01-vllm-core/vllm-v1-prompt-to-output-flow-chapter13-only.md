## 13. 以同一个请求贯穿 21 步：数据如何从用户文本变成 GPU 计算，再回到文本

> **本章与前文的关系**：本章是对第 2.2 节 21 步流程的补充展开，不替换、不修订前文任何章节。前文的函数说明、源码链接、行号、表格和 SVG 引用均保持原样。本章继续使用固定源码版本 `hanhui790127/vllm-v0.35.0-study` / `v0.35.0-study`。
>
> **贯穿示例**：用户发送的核心问题是“我从 Linux 内核开发转向 AI Infra 开发”。为便于展示，下面假设 Chat 请求中包含这句话。真实请求通常还包含 system message、历史对话、模型参数和 Chat Template 控制标记。
>
> **重要说明**：下文中的 Token ID、张量维度和 Embedding 数值均为解释数据流而构造的示意，不代表某个具体模型或 tokenizer 对这句话的真实编码结果。真实 Token 数量、Token ID、隐藏维度、层数、KV Head 数量和数据类型由模型、Tokenizer、配置及输入内容决定。

### 13.1 先建立一条完整的数据转换链

在理解 21 个步骤之前，先把五种不同的数据形态分开。它们不是同一个东西，也不是由同一个组件完成转换。

| 数据阶段 | 数据形态 | 示例（示意） | 主要负责组件 / 阶段 | 关键区别 |
|---|---|---|---|---|
| ① HTTP 请求 | JSON / Python 请求对象 | `messages=[{role:"user", content:"我从 Linux 内核开发转向 AI Infra 开发"}]` | API Router、Chat Serving | 这是 API 协议层的数据，不是模型张量 |
| ② Chat Template 渲染 | 拼接后的模型上下文文本 / 多模态结构 | `...<user>我从 Linux 内核开发转向 AI Infra 开发...<assistant>` | Renderer / Chat Template | 负责角色、消息边界、控制标记和上下文组织 |
| ③ Tokenization | 整数序列 Token IDs | `[t0, t1, t2, ..., tn]` | Tokenizer（由 Renderer / 输入处理路径调用或协调） | 文本被切分并映射为词表中的整数 ID；不是向量 |
| ④ Embedding | 浮点向量 / 张量 | `X ∈ R^(S×H)` | 模型 Embedding 层，属于 Transformer 前向计算 | 把 Token ID 映射到模型隐藏空间；不是 Tokenizer 的工作 |
| ⑤ Transformer / KV | Hidden States、Q/K/V、KV Cache 张量 | `H_l`、`K_l`、`V_l` | 模型前向、Attention、KV Cache 机制 | GPU 上执行的数值计算与跨 Decode 轮次复用的状态 |
| ⑥ Sampling | 新生成的 Token ID | `t_(n+1)` | Sampler | 从模型输出的 logits 按采样策略选择 Token ID |
| ⑦ Detokenization | 文本片段 | `“建议先从……”` | Detokenizer | 将 Token ID 序列转换为可读文本；不是 Embedding 的逆运算 |
| ⑧ HTTP 输出 | JSON 或 SSE 事件 | `choices[].delta.content` | Chat Serving、Router | 将请求级生成结果组织成 OpenAI 兼容响应 |

**必须记住的三组边界：**

1. **Chat Template ≠ Tokenizer**：Template 负责组织对话结构；Tokenizer 负责把文本映射为 Token ID。
2. **Tokenizer ≠ Embedding**：Tokenizer 的输出是整数 ID；Embedding 层把整数 ID 查表 / 映射成浮点向量。
3. **Detokenizer ≠ Embedding 反向计算**：Detokenizer 根据 Tokenizer 的词表规则把 Token ID 解码为文本，不会把隐藏向量“反算”为原始文字。

### 13.2 贯穿示例的抽象输入

为了追踪同一个请求，假设客户端发出如下逻辑请求（仅展示与本例相关的字段）：

```json
{
  "model": "<served-model>",
  "messages": [
    {
      "role": "user",
      "content": "我从 Linux 内核开发转向 AI Infra 开发"
    }
  ],
  "stream": true,
  "temperature": 0.7,
  "max_tokens": 256
}
```

服务端可能还会加入默认 system prompt、模型要求的消息结束标记、assistant generation prompt 等。因此，真正送入 Tokenizer 的字符串通常不是单独那句用户文本，而是经过 Chat Template 组织后的完整上下文。下面用符号表示，不假定所有模型使用同一种模板：

```text
<CHAT_TEMPLATE_PREFIX>
<USER_MESSAGE_START>
我从 Linux 内核开发转向 AI Infra 开发
<USER_MESSAGE_END>
<ASSISTANT_TURN_START>
```

其中尖括号内的占位符代表模型模板中的实际特殊 Token / 文本标记，具体形式取决于模型。不要把这里的占位符当成 vLLM 固定写死的字符串。

### 13.3 21 步逐步追踪：每一步的输入、处理、输出和数据变化

下表严格沿用前文 21 步编号和主要函数链。为避免误解，“数据变化”描述的是该步骤对请求数据、状态或执行计划造成的变化；并非每一步都会改变 Prompt 的 Token 内容。

| 步骤 | 主要入口 / 节点 | 输入 | 内部处理 | 输出 / 数据变化 |
|---:|---|---|---|---|
| 01 | HTTP Router：`create_chat_completion()` | HTTP POST、JSON 请求体 | 路由匹配、请求体解析、依赖注入，将请求交给 Chat Serving | 形成服务端请求对象；原始用户文本仍是字符串，没有进入模型计算 |
| 02 | Chat Serving：`create_chat_completion()` / `render_chat_request()` | Chat 请求对象、messages、采样参数 | 校验请求、确定流式或非流式路径、准备渲染和生成上下文 | 得到可继续处理的消息结构及请求配置；尚未产生模型输出 Token |
| 03 | Renderer：`OnlineRenderer.render_chat()` | 带 role 的消息列表 | 应用模型对应 Chat Template，组织消息边界、角色、控制标记；协调文本与多模态输入的渲染 / Token 化路径 | 得到 Engine 可消费的渲染后输入；典型文本路径最终包含 Token IDs，而非仅有原始 JSON |
| 04 | Serving 调用 `engine_client.generate()` | 渲染后输入、SamplingParams、请求标识 | 将模型输入和生成参数交给 Engine Client，建立一次生成请求 | 请求进入引擎前端；生成结果以异步消费接口交还 Serving |
| 05 | `AsyncLLM.generate()` | EngineInput、采样参数、请求 ID | 建立异步生成协程 / 迭代器语义，协调请求登记和后续输出消费 | 调用方获得可逐步消费的生成结果；不会在此处同步完成整个推理 |
| 06 | `AsyncLLM.add_request()` / `InputProcessor.process_inputs()` | EngineInput、请求元数据 | 规范化输入表示，处理输入长度、LoRA / 多模态等相关元信息和请求配置（具体分支依配置） | 形成 Engine Core 侧可处理的内部请求输入；请求数据具备统一表示 |
| 07 | `AsyncLLM._add_request()` | 已处理的请求输入 | 将请求提交给 Engine Core 客户端 / 传输通道，并关联请求级状态 | 请求进入 Engine Core 接入路径；请求 ID 成为跨组件关联依据 |
| 08 | `EngineCore.add_request()` | 请求消息、Token IDs / 输入数据、请求参数 | 创建或登记 Engine Core 内部 Request 状态 | Engine Core 中出现一个待调度请求；记录 Prompt 长度、生成配置和请求状态 |
| 09 | `EngineCoreProc.run_busy_loop()` | Engine Core 的运行状态 | 驱动核心循环，协调输入处理、调度、执行和结果处理 | Engine Core 进入持续运行状态；不是每个 HTTP 请求独占一个 Engine Core 循环 |
| 10 | `_process_input_queue()` | 客户端输入队列中的消息 | 从队列取出已到达的请求 / 控制消息，交给分发逻辑 | 输入消息由待处理队列转移到对应处理路径；体现生产者—消费者模式 |
| 11 | `_handle_client_request()` | 一条客户端请求消息 | 根据消息类型分派请求添加、取消等操作 | 对本例而言，添加请求操作被交给 Scheduler；消息被转化为引擎内部状态变更 |
| 12 | `Scheduler.add_request()` | Engine Core 内部 Request | 把请求加入调度器管理的数据结构，维护 waiting / running 等状态 | 请求成为 Scheduler 可见的候选任务；此时“已登记”不等于“已经占用 GPU 执行” |
| 13 | `Scheduler.schedule()` → `KVCacheManager.allocate_slots()` | 等待 / 运行请求、Token 预算、KV 可用资源 | 选择本轮可运行请求，计算本轮每个请求需要处理的 Token 数；为需要的 KV Cache Block / Slot 申请空间 | 生成本轮 SchedulerOutput / 执行计划；请求的 KV 资源映射与调度元数据得到更新 |
| 14 | `EngineCore.step()` | Scheduler 产生的执行计划 | 驱动一次 Engine Step，调用执行器 / Worker 完成本轮计算，并收集执行结果 | 得到本轮模型执行相关输出；若请求未结束，后续还会有新的 Engine Step |
| 15 | `GPUModelRunner.execute_model()` | 调度计划、Token IDs、位置 / 序列元数据、KV Block 映射 | 整理本轮批次输入、构造张量和 Attention 元数据、准备模型执行所需状态 | GPU 可执行的 Batch 输入与元数据；Prefill / Decode 的本轮计算形态由调度结果决定 |
| 16 | Transformer Forward（包含 Embedding、Attention、MLP 等） | Token IDs、位置编码信息、历史 KV Cache（Decode 时） | Token ID 经 Embedding 变成向量；逐层执行模型计算；Attention 读写 KV Cache；产生最后位置或相关位置的 Hidden States / logits | 模型产生用于采样的 logits；Prefill 会为 Prompt 位置建立 KV 状态，Decode 会读取历史 KV 并写入当前新 Token 的 KV |
| 17 | `GPUModelRunner.sample_tokens()` → `Sampler.__call__()` | logits、采样参数、约束 / 停止条件等 | 应用温度、Top-k / Top-p、惩罚项、约束等策略（按配置），选择下一个 Token | 产生新 Token ID；例如示意 `t_(n+1)`。这仍是整数 ID，不是最终文本 |
| 18 | `Scheduler.update_from_output()` | 模型执行 / 采样结果、请求状态 | 更新已处理 Token 数、已生成 Token 数、完成状态等；决定请求是否继续参与后续调度 | 请求状态推进；未完成请求仍可进入下一轮 Decode，完成请求则走结束处理 |
| 19 | `_process_engine_step()` | Engine Step 结果、请求标识、完成状态 | 将本轮执行结果转换 / 分发为 Engine Core 对外输出，并协调请求状态与输出交付 | 产生可被 AsyncLLM 输出处理路径消费的请求级结果；Engine Core 可继续下一轮工作 |
| 20 | `AsyncLLM._run_output_handler()` → `OutputProcessor.process_outputs()` → `Detokenizer.update()` | Engine Core 输出中的 Token IDs、请求状态、增量解码上下文 | 按请求 ID 找到对应输出状态；更新生成 Token；执行增量 Detokenization；把文本和完成状态放入请求级 Collector | Token ID 序列被逐步转换为文本片段；请求级输出队列获得可消费的增量结果 |
| 21 | `AsyncLLM.generate()` → Chat Serving Generator → HTTP Response | Collector 中的请求输出、文本增量、完成状态 | AsyncLLM 向上层 yield；Serving 组织 OpenAI Chat Completion Chunk / 完整响应；Router 构造 HTTP 响应 | 客户端收到 SSE 文本增量或最终 JSON；同一请求的生成过程完成 |

#### 13.3.1 第 1—4 步：从 HTTP 文本到模型输入表示

**步骤 1：HTTP 层看到的是 JSON，不是 Tensor。**

客户端提交的 `messages` 是结构化数据。`content` 中的中文和英文文本仍是字符串。Router 不会把字符串直接放进 GPU，也不会在 HTTP 路由函数中执行 Transformer。

**步骤 2：Serving 负责请求语义和参数。**

Serving 需要理解这是 Chat Completion 请求，校验消息与参数，并选择流式或非流式响应组织方式。`temperature=0.7`、`max_tokens=256` 这类参数是生成配置，不是 Prompt 文本，也不是 Token ID。

**步骤 3：Chat Template 先组织对话。**

Renderer 把 role / content 等结构组织成模型约定的上下文。假设模板逻辑上形成：

```text
<模板前缀><用户消息开始>我从 Linux 内核开发转向 AI Infra 开发<用户消息结束><Assistant 开始生成>
```

模板标记可能本身对应特殊 Token，也可能由模板文本和 tokenizer 一起处理。关键是：模型必须知道哪些内容属于 user、哪些属于 assistant，以及当前是否应该开始生成。

**Tokenizer 再把渲染后的文本编码为 Token IDs。**

可以把它理解为词表编码过程。示意地表示：

```text
渲染后的文本：
  <模板标记> 我 从 Linux 内核 开发 转向 AI Infra 开发 <assistant 起始标记>

Tokenizer 输出：
  [t0, t1, t2, t3, t4, ..., tN]
```

这里的 `t0 ... tN` 是词表索引整数。Tokenizer 不保证按“一个汉字一个 Token”或“一个英文单词一个 Token”切分；可能出现子词、字节级片段、空格与标点等不同切分。中文、英文、数字和特殊标记的具体切分完全依赖 tokenizer。

**步骤 4：引擎接收的是已准备好的输入和生成配置。**

经过 Renderer / 输入处理路径后，Engine 侧处理的是规范化输入。对普通文本请求，核心内容通常是 Token ID 序列及其元信息。请求 ID 用于后续把调度结果、生成 Token 和文本输出关联回同一个请求。

#### 13.3.2 第 5—14 步：异步请求、队列、调度和 KV 资源准备

这部分可以用系统软件工程师熟悉的控制面结构理解：API 层提交任务，Engine Core 接收消息，Scheduler 管理任务集合，资源管理器为任务申请执行所需的缓存资源，Engine Step 驱动实际执行。

- `AsyncLLM` 更像面向上层的异步任务接口和请求生命周期协调器。它不等于一个 Linux 线程池，也不意味着一个请求固定绑定一个线程。
- Engine Core 输入队列体现生产者—消费者关系：前端提交请求是生产行为，Engine Core 循环消费消息并改变内部状态。
- Scheduler 维护的是“推理请求 / Token 计算工作”的调度状态，不是 Linux 内核中的线程调度器。它不负责把 CPU 线程分配到核心，而是决定哪些序列参与当前模型执行、各自处理多少 Token，以及本轮资源是否允许执行。
- `KVCacheManager` 负责 KV Cache Block / Slot 的资源分配与释放等管理。它更接近一个面向 GPU 推理状态的动态缓存池 / 显存资源管理器，而不是普通的 Python 字典。
- `EngineCore.step()` 是一次执行推进边界。它把 Scheduler 的计划交给执行路径，并把本轮结果带回 Engine Core。

**本例的状态变化可以抽象为：**

```text
HTTP 请求已解析
   ↓
AsyncLLM：请求已登记 / 提交
   ↓
Engine Core：请求已接收
   ↓
输入队列：消息待消费 → 已消费
   ↓
Scheduler：waiting → 本轮选中 / running
   ↓
KV Cache Manager：为本轮需要的序列位置分配 Block / Slot
   ↓
Engine Step：获得本轮执行计划
```

注意，等待队列中的请求可能暂时没有 KV Block，也可能因为资源、调度预算或其他限制而不能在当前轮执行。**请求被接收、进入 waiting、被调度、获得 KV 空间、真正执行，是不同的状态。**

#### 13.3.3 第 15—18 步：GPU 执行、Embedding、Prefill / Decode 和采样

这一段是从系统控制流进入模型数值计算的关键边界。

#### Token ID 如何变成 Embedding 向量

假设 Tokenizer 输出长度为 `S` 的 Token ID 序列：

```text
Token IDs: [t0, t1, t2, ..., t(S-1)]
```

模型有一个 Embedding 权重矩阵：

```text
E ∈ R^(V × H)
```

其中：

- `V` 是词表大小；
- `H` 是模型隐藏维度；
- `E[i]` 表示 Token ID 为 `i` 对应的 Embedding 向量。

Embedding 查表后得到：

```text
X = [E[t0], E[t1], ..., E[t(S-1)]]
X ∈ R^(S × H)
```

因此，数据形态变化是：

```text
整数 Token IDs  →  Embedding 查表 / 映射  →  浮点向量张量
```

Embedding 是模型前向计算的一部分。它不是 Tokenizer 的输出，也不是 Scheduler 把文本转成向量。对常见 Transformer 模型，Embedding 后还会结合位置编码 / RoPE 等位置信息，再进入各层 Transformer Block。

#### Prefill：首次处理 Prompt 的模型前向

对本例，假设完整 Prompt 经模板和 Tokenizer 后得到 `S` 个输入 Token。Prefill 的核心任务是让模型处理这段已有上下文。

```text
Prompt Token IDs（长度 S）
       ↓
Embedding（S 个向量）
       ↓
Transformer Layers
       ↓
每层 Attention 计算 Q / K / V
       ↓
将 Prompt 对应的 K / V 写入 KV Cache
       ↓
得到用于生成首个新 Token 的 logits
       ↓
Sampler 选择第一个生成 Token ID
```

Prefill 并不是“把 Prompt 复制到 KV Cache”。模型需要对 Prompt 执行真实的前向计算，在每一层 Attention 中产生对应的 Key / Value，并按请求的 KV Block 映射写入缓存。KV Cache 保存的是各层 Attention 所需的 K/V 状态，不是完整的 Prompt 文本，也不是所有 Transformer 中间激活的简单备份。

在普通完整 Prefill 的概念模型中，Prompt 的多个 Token 可以作为一个序列批量参与前向计算；在实际 vLLM 调度中，受 Chunked Prefill、Token budget、批处理和资源限制影响，Prompt 也可能分块处理。因此，不应把“Prefill 一定在单个 Engine Step 中完成”当作所有配置下的绝对规则。

#### Decode：后续逐步生成 Token 的模型前向

Prefill 产生第一个新 Token 后，若请求没有结束，后续进入 Decode。每轮 Decode 通常把上一步生成的 Token 作为当前输入，并利用历史 KV Cache，避免重新计算整个 Prompt 的 K/V。

```text
历史 Prompt + 已生成 Token 的 KV Cache
                 │
                 ├── 读取历史 K / V
                 │
新生成的 Token ID ─→ Embedding / 当前位置信息
                 │
                 ↓
        Transformer Decode Forward
                 ↓
     当前 Token 的 K / V 写入 KV Cache
                 ↓
              logits
                 ↓
              Sampler
                 ↓
        下一个 Token ID
```

例如：

- Prefill 处理原始 Prompt，得到 `KV(prompt)`，并采样出 `tS`；
- 第一次 Decode 以 `tS` 为当前输入，读取 `KV(prompt)`，计算当前 Token 的 K/V 并追加到缓存，采样出 `tS+1`；
- 第二次 Decode 以 `tS+1` 为当前输入，读取 `KV(prompt + tS)`，追加当前 K/V，采样出 `tS+2`；
- 如此循环，直到 EOS、停止词、长度限制或其他结束条件满足。

**KV Cache 的核心价值是复用历史上下文的 Attention Key / Value。** 没有 KV Cache 时，朴素生成路径可能在每一步重新计算此前上下文的 K/V；使用 KV Cache 后，Decode 主要计算新增 Token 的状态，并读取历史缓存。它降低重复计算，但需要持续占用 GPU 显存，并由 KV Cache Manager 管理 Block / Slot 的生命周期。

#### Sampling：logits 变成 Token ID

Transformer 前向得到的 logits 是词表各 Token 的未归一化分数，形状通常与词表维度相关。Sampler 根据采样参数和约束处理 logits，再选择下一个 Token ID。

```text
logits
  ↓ temperature / penalties / top-k / top-p / constraints（按配置）
处理后的分布或候选集合
  ↓ sampling / greedy selection
next_token_id
```

采样输出仍然是 Token ID。此时还没有生成最终的 UTF-8 文本片段，也还没有形成 OpenAI API 的 JSON / SSE 响应。

#### 第 18 步：为什么采样之后还要更新 Scheduler

采样只是产生了新 Token，并不自动意味着请求完成。Scheduler / Engine Core 还需要更新请求的 Token 进度、完成条件、下一轮是否继续执行等状态。未结束请求会再次参与调度；结束请求则进入释放资源和输出收尾等路径。具体资源释放时机和状态更新细节以本版本实现及执行配置为准。

#### 13.3.4 第 19—21 步：Token ID 如何重新变成文本并返回客户端

#### Detokenizer：Token ID → 文本

假设模型已经生成：

```text
Generated Token IDs: [g0, g1, g2, ..., gm]
```

Detokenizer 使用与模型匹配的 Tokenizer 解码规则，把这些整数 ID 转成文本：

```text
[g0, g1, g2, ..., gm]
          ↓
      Detokenizer
          ↓
“建议先从……”
```

实际流式输出中，vLLM 可以逐步处理新到达的 Token ID，并结合增量解码状态生成当前可安全输出的文本片段。某些 Token 可能暂时不能独立构成完整字符或文本片段，因此增量 Detokenizer 需要维护状态；不能简单假设“每产生一个 Token，就一定能立即得到一个完整可见字符”。

**Detokenizer 不是 Embedding 的数学逆运算。** Embedding 把 Token ID 映射到模型向量空间；Detokenizer 则用词表编码规则把 Token ID 还原为文本。模型内部的 Hidden State 并不会直接送入 Detokenizer 变成文字。

#### 请求级 Collector 和异步输出任务

`AsyncLLM._run_output_handler()` 是后台输出处理路径。它接收 Engine Core 的输出，`OutputProcessor` 根据 request ID 更新请求状态，`Detokenizer` 生成增量文本，再把请求级结果写入相应 Collector。

这可以类比为多个生产者 / 消费者阶段：

- Engine Core / GPU 执行路径产生 Token 输出；
- 后台 Output Handler 消费 Engine 输出并完成请求级转换；
- `RequestOutputCollector` 暂存对应请求的可读结果；
- `AsyncLLM.generate()` 作为请求级异步迭代接口，把结果 yield 给 Serving。

这些阶段可以并发重叠。不能把它们理解成 GPU 必须等待 HTTP 客户端读完一个 Token 后才继续计算，也不能认为所有请求共用一个单独的输出队列而不区分请求状态。

#### Serving 和 Router 组织最终响应

流式模式下，Serving Generator 将增量输出组织为符合 OpenAI Chat Completions 约定的 Chunk，再由 Router 通过 `StreamingResponse` 输出 SSE 数据。非流式模式下，Serving 等待完整结果并构造完整响应对象，Router 以 `JSONResponse` 返回。

最终客户端收到的是文本内容和协议字段，而不是 Token ID、Embedding 向量、KV Cache 张量或 GPU logits。

### 13.4 把 21 步放进 Prefill / Decode 两个计算阶段

前文的 21 步描述的是完整服务请求生命周期；Prefill / Decode 则是模型计算层面的两个阶段。两者不是互斥的两条 HTTP 链路，而是嵌在同一条 21 步流程的 GPU 执行部分，并可能在不同 Engine Step 中反复出现。

| 21 步范围 | 所属层次 | 与 Prefill / Decode 的关系 |
|---|---|---|
| 01—04 | HTTP / Serving / Renderer | 接收请求、渲染上下文、准备 Token 输入；通常在模型 Prefill 前完成 |
| 05—12 | AsyncLLM / Engine Core / Scheduler 接入 | 请求登记、队列消费和调度状态建立；尚不等于模型已经完成 Prefill |
| 13 | Scheduler + KV Cache Manager | 决定本轮执行工作量并准备 KV 资源；可能为 Prefill Token 或 Decode Token 分配空间 |
| 14—16 | Engine Step + GPU Model Runner + Transformer | **Prefill 或 Decode 的实际模型计算发生在这里**；具体类型由本轮调度计划和请求进度决定 |
| 17 | Sampler | 根据本轮 logits 选择新 Token；Prefill 结束时可产生首个输出 Token，Decode 轮次产生后续 Token |
| 18—19 | Scheduler / Engine Core 状态更新 | 记录本轮进度，判断继续 Decode 还是结束请求 |
| 20—21 | Output Processor / Detokenizer / Serving | 将生成 Token ID 转为文本并返回；可能与下一轮 Decode 并发重叠 |

#### 13.4.1 Prefill 和 Decode 的对照

| 比较维度 | Prefill | Decode |
|---|---|---|
| 输入 | 初始 Prompt 的 Token 序列（可能分块） | 通常是上一轮新生成的 Token，以及历史上下文 KV Cache |
| 主要目的 | 建立 Prompt 上下文的模型状态，并为首个生成 Token 提供 logits | 每轮增量生成下一个 Token |
| Token 计算量 | 通常一次涉及多个 Prompt Token；也可能被 Chunked Prefill 切分 | 通常每个序列每轮处理一个或少量新 Token，具体受执行模式影响 |
| KV Cache | 为 Prompt 对应位置计算并写入各层 K/V | 读取历史 K/V，并写入当前新 Token 的 K/V |
| 输出 | logits，随后采样得到首个生成 Token | logits，随后采样得到下一个 Token |
| 性能特征 | 通常更偏计算密集，受 Prompt 长度和算力影响 | 通常更容易受显存带宽、KV 读取和逐 Token 延迟影响 |
| 调度关系 | 可与其他请求的 Decode 工作共同组成批次（取决于调度策略） | 可与其他请求的 Prefill / Decode 工作共同组成批次 |

#### 13.4.2 为什么 Prefill 和 Decode 可以混合调度

在线服务同时面对不同请求：有些请求刚进入系统，需要 Prefill；有些请求已经完成 Prefill，正在逐 Token Decode；还有些请求即将结束。Continuous Batching 的目标之一，就是让调度器在每轮重新考虑可运行请求，而不是让一个固定 Batch 必须整体开始、整体结束。

因此同一个 Engine Step 的工作集合可能包含不同请求的不同阶段（实际组合受调度策略、模型执行路径、Chunked Prefill 和配置限制）。Scheduler 需要综合考虑：

- 本轮 Token budget；
- 每个请求还需要处理多少 Prompt Token 或 Decode Token；
- KV Cache 是否有足够 Block / Slot；
- 请求是否已经结束或被取消；
- 当前执行配置允许的批处理形态。

这也是为什么不能把 vLLM Scheduler 简化成“FIFO 队列取一个请求执行到底”。它持续对请求集合进行批处理决策，并与 KV Cache Manager 协作管理显存资源。

### 13.5 面向 Linux 内核 / 系统软件工程师的概念映射

下面的对照用于建立直觉，不表示两套系统在实现上完全相同。

| vLLM 组件 / 机制 | 可类比的系统软件概念 | 相似点 | 不能混淆的地方 |
|---|---|---|---|
| HTTP Router / Serving | 网络服务入口、协议栈上层服务 | 接收外部请求、校验协议、组织响应 | 不负责底层 GPU 推理 |
| `AsyncLLM.generate()` | 异步 API / Future / 协程任务 | 调用方可以异步等待或逐步消费结果 | Python async 不是创建一个 Linux 内核线程；协程调度与线程调度不同 |
| Engine Core 输入队列 | 消息队列、工作队列 | 生产者提交消息，消费者循环处理 | 队列消息不等于已经开始模型计算 |
| `run_busy_loop()` | 事件循环 / Worker 主循环 | 持续推进系统状态、消费输入、触发工作 | 不是每个请求独占的线程主函数 |
| Scheduler | 面向推理请求的工作调度器 | 选择本轮工作集合、控制预算、维护状态 | 不是 Linux CFS，也不是 CPU 线程到 CPU 核的调度 |
| Token budget | 批处理配额 / 工作量预算 | 限制单轮处理量，平衡吞吐与延迟 | 不是简单的 CPU 时间片 |
| KV Cache Manager | 内存池 / 页块分配器 / 缓存资源管理 | 管理块、映射、分配与释放 | 管理的是模型 Attention 的 K/V 缓存，不是普通进程虚拟内存页表 |
| KV Cache Block | 固定粒度资源块 | 便于按块分配、复用和管理碎片 | Block 的逻辑映射与 GPU 物理存储布局由 vLLM 实现和模型配置决定 |
| `GPUModelRunner` | 设备执行后端 / 驱动执行封装 | 将上层工作转换为设备可执行输入并发起执行 | 它不是 GPU 驱动本身，也不是模型算法本身 |
| Transformer Forward | 数值计算内核流水 | 由一系列算子组成，执行矩阵乘、Attention 等 | 与操作系统调度循环是不同层次的问题 |
| CUDA / GPU Kernel | 设备侧并行计算任务 | 在 GPU 上执行具体并行算子 | Python 函数调用不等于 GPU Kernel 已同步执行完成；存在异步提交和同步边界 |
| `Sampler` | 决策 / 选择阶段 | 根据计算结果和策略选择下一项 | 不是模型前向本身；logits 先产生，Token 再被选择 |
| Output Handler | 后台消费者 / 完成回调处理 | 消费执行结果、更新请求状态、通知等待方 | 与 Engine Core 执行路径可并发，不应假定严格串行 |
| `RequestOutputCollector` | 请求级消息缓冲 / Future 结果通道 | 把结果关联到对应请求并供调用方消费 | 它不是整个系统唯一的全局执行队列 |
| Detokenizer | 协议 / 数据格式解码器 | 将内部编码表示转成外部可读表示 | 不是 Embedding 的逆矩阵运算 |

#### 13.5.1 三种“异步”不要混为一谈

1. **Python 协程异步**：例如 `async def`、`await`、异步生成器，描述协程如何挂起和恢复。它不必然意味着创建新线程。
2. **后台任务 / 并发消费者**：例如 AsyncLLM 的输出处理任务，负责在后台持续处理 Engine Core 输出。它与请求级协程之间通过队列 / Collector 等机制协作。
3. **GPU 异步执行**：CPU 侧可能把工作提交到 GPU Stream，GPU 之后执行 Kernel；CPU 与 GPU 的同步点由具体执行路径决定。Python 代码从某个调用返回，不应被直接等同为 GPU 所有计算都已经完成。

同样，Future 表示一个尚未完成或已完成的异步结果句柄 / 状态抽象；它不等同于 Linux 线程本身。线程是执行资源，协程是可挂起的执行单元，Future 是异步结果的表示与协调机制。

#### 13.5.2 三条并行观察线

阅读代码时，建议始终把同一请求拆成三条相互关联的线：

```text
控制流（谁推进状态）
HTTP → Serving → AsyncLLM → Engine Core → Scheduler → Engine Step

数据流（数据变成什么）
JSON → Messages → Template Text → Token IDs → Embedding / Hidden States
     → logits → Token IDs → Text → SSE / JSON

资源流（资源如何申请和释放）
请求进入 → Scheduler 选择 → KV Block 分配 / 映射 → GPU 读写 KV
         → 请求完成 / 取消 → KV 资源回收（具体时机依实现路径）
```

只跟控制流容易忽略 Token 和 Tensor 的形态变化；只看模型计算容易忽略请求队列、调度与资源生命周期；只看 KV Cache 则容易忽略它必须与请求进度、Token 位置和模型执行计划保持一致。

### 13.6 本章的关键结论

1. 一个 Chat 请求不是“字符串直接送进 GPU”。它先经过 HTTP 解析、消息渲染和 Tokenization，形成 Token ID 及相关元数据。
2. Tokenizer 输出的是整数 Token ID；Embedding 层在模型前向中把 Token ID 映射为向量。两者分属不同阶段。
3. Prefill 是对初始 Prompt（可能分块）执行模型前向，并建立 Prompt 对应的 KV Cache；Decode 是后续逐步处理新 Token、读取历史 KV 并追加当前 K/V 的过程。
4. Sampler 根据 logits 选择新 Token ID；Detokenizer 再把 Token ID 转成文本。文本不是从 Embedding 向量直接逆变换出来的。
5. Scheduler 管理请求和 Token 工作量；KV Cache Manager 管理 Attention K/V 的缓存资源；GPU Model Runner 组织设备执行；Output Handler 异步消费结果。这些模块的职责不能混为一谈。
6. 前文 21 步是端到端逻辑主链，不意味着单线程严格串行执行。请求级异步生成、Engine Core 调度执行和后台输出处理之间存在并发与流水化关系。

**最终记忆图：**

```text
用户文本
  ↓ HTTP JSON
Chat messages
  ↓ Chat Template / Renderer
模板化上下文
  ↓ Tokenizer
Token IDs（整数序列）
  ↓ Embedding（模型前向的一部分）
Embedding Vectors（浮点张量）
  ↓ Prefill：Transformer 处理 Prompt，写入 KV Cache
logits
  ↓ Sampler
第一个生成 Token ID
  ↓ Decode 循环：读取历史 KV、计算新 Token、追加 KV、采样下一个 Token
更多 Token IDs
  ↓ Detokenizer
增量文本
  ↓ AsyncLLM / Serving / Router
SSE 流式响应或 JSON 完整响应
  ↓
客户端
```

> 说明：本章为概念与数据流解释，具体函数内部调用、张量布局、并行执行方式和资源释放时机仍应以固定版本源码为准。不要把示意 Token ID、张量形状或简化流程图当成代码中的字面变量或所有配置下都成立的唯一执行路径。
