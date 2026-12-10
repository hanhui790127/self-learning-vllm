# vLLM V1：KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理（详细设计 LLD · 深化修订版）

> 对应 HLD：`05-kv-cache-manager.md`。本版以原 HLD 为主题基线，针对旧版 03–12 过度模板化的问题，重新展开入口 API、功能函数、数据合同、主流程、协作闭环、异常边界与源码验证路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 行号策略：本版链接固定分支的真实源码文件；没有逐行确认的符号不伪造 `#Lx` 行号。代码结构可能随分支提交变化，阅读时以该分支当前文件为准。

## 0. 本篇目标、范围与阅读方法

**本篇要解决的问题：** 把逻辑 token 前缀映射到可复用的物理 KV blocks，并在请求并发、抢占、滑窗和异步传输中保证引用与回收安全。

阅读时始终区分四种关系：

1. **直接调用**：函数体内真实调用另一个函数；需要从调用点确认。
2. **数据依赖**：一个模块产生对象，另一个模块消费；不一定是同步调用。
3. **控制依赖**：某个状态/条件决定另一条路径是否执行。
4. **时间/完成依赖**：Future、队列、IPC、CUDA stream、collective 或 connector completion 决定何时可以继续。

![KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理架构图](assets/05-01-architecture.svg)

## 1. 子系统边界与上下游合同

### 1.1 源码入口地图

- [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
- [vllm/v1/core/kv_cache_coordinator.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)
- [vllm/v1/core/kv_cache_utils.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)
- [vllm/v1/core/single_type_kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py)
- [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)

### 1.2 输入、内部状态与输出

| 边界 | 内容 | 需要核验的所有权 |
|---|---|---|
| 上游输入 | ['KVCacheBlocks', 'KVCacheBlock', 'block_id'] | 谁创建、谁校验、谁持有可变状态 |
| 本层状态 | KVCacheBlocks；KVCacheBlock；block_id；block_hash；ref_cnt；free queue；KVCacheGroup；KVCacheCoordinator；FullAttentionManager；MambaManager；watermark；reserved_blocks；shared_prefix_boundary | 状态 owner、更新点、并发访问边界 |
| 下游输出 | 本轮执行描述、状态事件、结果对象或资源句柄 | 谁消费、何时确认完成、何时释放 |

本层不应越界承担相邻层职责。例如控制层形成执行计划但不实现 GPU kernel；Worker 负责设备执行但不重新决定请求优先级；Attention backend 负责算子实现选择但不管理 HTTP 请求生命周期。

## 2. 核心对象与数据合同

| 对象/字段 | 语义 | 生命周期/注意点 |
|---|---|---|
| `KVCacheBlocks` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVCacheBlock` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `block_id` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `block_hash` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `ref_cnt` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `free queue` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVCacheGroup` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `KVCacheCoordinator` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `FullAttentionManager` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `MambaManager` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `watermark` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `reserved_blocks` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |
| `shared_prefix_boundary` | 本篇链路中的关键对象/状态字段 | 追踪构造、写入、消费、完成/释放四个位置 |

### 2.1 数据合同检查法

对每个跨模块对象，必须回答：

- **谁构造？** 是 API 层、EngineCore、Scheduler、Worker 还是 Model Runner？
- **谁修改？** 哪些字段会在 step 间变化？是否有 CPU/GPU 两份状态？
- **谁消费？** 下游按 request ID、index、block ID、rank 还是 Tensor shape 对齐？
- **何时失效？** 请求完成、抢占、取消、异常、graph replay 或 connector transfer 完成后，哪些引用要释放？
- **是否跨边界？** 进程间传递是否序列化；设备间传递是否通过 Tensor/IPC/collective；跨节点是否依赖 transport。

## 3. 关键入口 API 与功能函数：逐函数拆解

下表按运行时逻辑顺序排列。它是阅读路线，不意味着所有分支都形成单一同步调用栈。

| 顺序 | API / 功能函数 | 职责与输入输出 | 源码入口 |
|---:|---|---|---|
| 1 | `KVCacheManager.get_computed_blocks()` | 请求级 prefix lookup；返回命中 block 集合、本地已计算 token 数和共享前缀边界等信息。 | 见 §1.1 源码入口地图 |
| 2 | `KVCacheManager.allocate_slots()` | 计算本轮需要的 slots，处理 computed blocks、lookahead、external tokens、watermark 与 reserved blocks。 | 见 §1.1 源码入口地图 |
| 3 | `KVCacheCoordinator.get_num_blocks_to_allocate()` | 按 cache group/spec 计算各组实际 block 需求。 | 见 §1.1 源码入口地图 |
| 4 | `KVCacheBlockPool` 的物理 block 获取路径（沿 coordinator 调用追踪） | 从 free pool 取得物理 block；具体方法以对应 pool 实现为准。 | [vllm/v1/core/single_type_kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py) |
| 5 | `KVCacheManager.cache_blocks()` | 将已完成计算的完整 block 关联到 hash，供后续 prefix lookup。 | 见 §1.1 源码入口地图 |
| 6 | `KVCacheManager.free() / free_request()` | 释放请求持有的 block 引用；命中缓存的 block 可继续驻留。 | 见 §1.1 源码入口地图 |
| 7 | `KVCacheManager.remove_skipped_blocks()` | 对 sliding-window 等不再需要的历史范围进行安全回收。 | 见 §1.1 源码入口地图 |
| 8 | `KVCacheManager.reset_prefix_cache()` | 清理 prefix cache 状态，受引用与正在使用资源约束。 | 见 §1.1 源码入口地图 |

### 3.1 入口函数的统一阅读模板

对表中每个函数，在本地源码逐项记录：

1. 函数定义、调用者和调用条件；
2. 参数类型、关键字段与默认值；
3. 前置状态/资源条件；
4. 主要分支与下游调用；
5. 返回对象、side effect 与状态更新；
6. 异常、取消、资源不足或超时路径；
7. 同步/异步语义以及完成通知来源。

### 3.2 本篇最关键的调用链

```text
请求 prefix lookup -> 按 group 计算命中 -> 构造 KVCacheBlocks -> 计算本轮 slot 需求 -> BlockPool 分配/淘汰 -> 写入与 cache commit -> free/refcount 回收
```

此图描述逻辑阶段。真实代码中可能存在 wrapper、RPC、Future、queue、rank fan-out/fan-in 或设备异步执行；不能把阶段图直接当成 Python 栈回溯。

## 4. 主要流程：按阶段理解运行原理

![KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理主流程图](assets/05-02-main-flow.svg)

### 4.1 为什么要有 Block Pool
如果每个请求直接申请一块连续的大 KV Tensor，动态 batch、不同 prompt 长度和请求完成时间会产生大量内部碎片与搬迁成本。Block Pool 把 KV 容量切成固定粒度物理块，调度器只需管理 block ID 列表；Model Runner/Attention 通过 block table 把逻辑 token 位置映射到物理块。它与操作系统页框管理有相似之处，但 KV block 的生命周期还受模型层、请求、prefix cache、异步 step 和 connector 影响。

### 4.2 Prefix Cache 的关键不变量
Prefix cache 复用的是已经计算出的完整 token block 对应的 KV 内容。block hash 必须包含足以区分上下文的前缀信息；只对完整 block 建立可复用边界，避免不同长度尾块因后续追加 token 而产生不稳定 key。lookup 得到命中后，不是“复制一份 KV”，而是请求持有对已有物理 block 的引用；因此 refcount、缓存淘汰与请求释放必须协调。

### 4.3 最后一个 token 的边界
命中前缀的 KV 表示这些 token 已经作为 attention 输入完成计算。生成下一个 token 需要最后一个位置的 logits；如果命中边界刚好覆盖整个 prompt，不能简单假设已经有可直接使用的 next-token logits。因此实现会保留需要重新计算/推进的边界 token，防止把 KV 命中误解为“连下一 token 的 logits 也缓存了”。

### 4.4 allocate_slots 的三段思路
先算本次需要覆盖到的 token 位置（包含本轮新 token、lookahead、external computed tokens 等）；再让 coordinator 按 KV group 算每组 block 需求并处理可跳过/可复用区间；最后向 Block Pool 申请真实 block，必要时淘汰可回收缓存。`None` 是容量条件不满足的正常调度反馈，Scheduler 可据此 preempt/延后，而不是直接当成 fatal error。

### 4.5 引用、淘汰与安全回收
一个 block 即使已从某请求的活动序列中移除，也可能仍被其他请求或 prefix cache 引用。只有不再被请求/in-flight 工作引用的块才能回到 free queue；cache hit 也不等于永远 pin 住，内存压力下可淘汰缓存索引，但不能释放仍被活动请求持有的物理块。reserved blocks 与 in-flight token 边界是避免过早复用的保护机制。

### 4.6 Hybrid group 的协调
Full Attention、Sliding Window、Mamba/SSM 等 cache 组的 block 粒度和可复用语义可能不同。Coordinator 负责把 per-group manager 的结果组合成统一的 KVCacheBlocks，并确定所有组共同认可的可复用前缀边界；不能只看 full-attention 的命中数就认定所有 cache group 都有同样深度的状态。

### 4.7 主流程逐阶段检查表

| 阶段 | 入口/动作 | 产生的数据 | 成功条件 | 失败/延迟时的行为 |
|---|---|---|---|---|
| 1 | 请求 prefix lookup | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 2 | 按 group 计算命中 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 3 | 构造 KVCacheBlocks | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 4 | 计算本轮 slot 需求 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 5 | BlockPool 分配/淘汰 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 6 | 写入与 cache commit | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |
| 7 | free/refcount 回收 | 对应本阶段状态/输出 | 状态与下游合同一致 | 记录异常、资源不足或异步等待，不越过提交边界 |

## 5. 协作流程与跨模块闭环

![KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理协作闭环](assets/05-03-collaboration.svg)

### 5.1 与相邻子系统的协作

| 协作者 | 交互内容 | 需要明确的边界 |
|---|---|---|
| 上游子系统 | 请求/状态/执行计划输入 | 不重复承担上游职责；确认数据已经规范化 |
| 本层 | 核心算法、状态维护与执行协调 | 明确唯一状态 owner 和提交点 |
| 下游子系统 | 执行、通信、存储或结果处理 | 明确异步完成、错误传播和资源归还 |
| 可观测性/测试 | 事件、计数器、trace、断言 | 指标应能关联 request/step/rank/device |

### 5.2 提交路径与完成路径必须分开画

提交路径回答“工作何时被接受并派发”；完成路径回答“工作何时真正结束并允许状态推进/资源复用”。如果存在 Future、IPC、GPU stream、NCCL collective 或 KV transfer，至少要画出提交、执行、完成通知三个时点。

## 6. 状态机、并发与资源生命周期

### 6.1 状态 owner

本篇重点对象：`KVCacheBlocks；KVCacheBlock；block_id；block_hash；ref_cnt；free queue；KVCacheGroup；KVCacheCoordinator；FullAttentionManager；MambaManager；watermark；reserved_blocks；shared_prefix_boundary`。不要仅凭字段名称推断所有权；要从构造和修改点确认哪个对象是权威状态，哪些是缓存副本/设备侧镜像。

### 6.2 并发边界

- **asyncio**：协程让出控制权的位置与同步 CPU 工作的位置不同；
- **线程池**：只有显式 executor/thread dispatch 才能说明工作转移到线程；
- **进程/IPC**：消息提交与 worker 实际执行分离；
- **GPU**：kernel launch、stream dependency、event/synchronize 与 CPU 返回时点不同；
- **分布式**：collective 必须满足 group 成员和调用顺序一致；
- **资源**：任何 block/buffer 复用都必须晚于最后一个消费者完成。

### 6.3 资源生命周期表

| 资源 | 创建/分配 | 使用者 | 释放条件 | 过早释放风险 |
|---|---|---|---|---|
| 请求状态 | 请求接纳 | Engine/Scheduler/Worker | finish/abort/异常清理完成 | stale request/index 复用 |
| 执行对象 | 调度/派发 | Executor/Worker | Future/执行完成 | 丢失异常或覆盖在途结果 |
| 设备 buffer/cache | 初始化/分配 | GPU kernel/模型层 | stream 完成且无引用 | use-after-free/数据污染 |
| 通信资源 | group/process 初始化 | rank/worker | 所有相关调用结束 | collective hang/进程泄漏 |

## 7. 异常、取消、抢占与回收

本篇需要逐条沿源码验证的故障场景：

1. 初始化中途失败：已创建的 worker、process group、buffer 是否清理；
2. 执行阶段抛异常：异常如何从 Worker/Executor 传播到 EngineCore/前端；
3. 请求取消：前端取消是否只停止输出，还是进一步触发 Engine abort 和资源释放；
4. 资源不足：是可恢复的延后/抢占，还是请求级错误；
5. 乱序/重复结果：是否存在 request ID、step ID 或 rank 对齐保护；
6. shutdown：是否等待 in-flight 工作完成，如何关闭队列/进程/通信组。

## 8. 性能分析与可观测性

| 维度 | 需要采集 | 诊断目标 |
|---|---|---|
| 延迟 | queue wait、prepare、dispatch、execution、wait、postprocess | 区分排队、CPU、GPU 与通信时间 |
| 吞吐 | requests/s、tokens/s、batch tokens、active requests | 判断预算/批处理是否充分 |
| 资源 | block free/used、cache hit/evict、显存、buffer occupancy | 识别容量瓶颈与碎片/回收问题 |
| 并发 | Future pending、queue depth、in-flight batch、rank skew | 识别背压与慢 rank |
| 正确性 | stale output、abort、preempt、allocation failure、kernel error | 识别状态错乱和边界竞态 |

**常见误判：** 把 Future wait 全部算作 GPU kernel 时间；把 cache hit 当成无计算成本；把 block 数当作实际显存字节数；把所有通信都归因于 RDMA/NCCL。

## 9. 从 Linux 内核/系统软件视角理解

可用内核开发经验理解对象所有权、状态机、队列、资源池、引用计数、异步完成、故障传播与 teardown。但类比只帮助建立思维模型：vLLM Scheduler 不是 CFS；KV block 不是 CPU page；CUDA stream 不是 CPU thread；NCCL collective 不是普通 socket RPC。需要从 vLLM 实际代码确认每个语义。

## 10. 源码阅读与验证路线

### 10.1 推荐阅读顺序

1. [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
2. [vllm/v1/core/kv_cache_coordinator.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)
3. [vllm/v1/core/kv_cache_utils.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)
4. [vllm/v1/core/single_type_kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py)
5. [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)

### 10.2 本地检索命令

```bash
rg -n "get_computed_blocks|allocate_slots|get_num_blocks_to_allocate|get_new_blocks|cache_blocks" vllm/
rg -n "class .*|def .*" vllm/v1/core/kv_cache_manager.py vllm/v1/core/kv_cache_coordinator.py vllm/v1/core/kv_cache_utils.py vllm/v1/core/single_type_kv_cache_manager.py vllm/v1/core/sched/scheduler.py
```

### 10.3 建议验证场景

验证冷启动 miss、完全/部分 prefix hit、并发共享 prefix、refcount 递增递减、cache eviction、allocation failure、sliding window、spec decode rollback 和 delayed connector commit。

## 11. 关键设计取舍与意义

| 设计 | 解决的问题 | 代价/复杂度 | 何时值得关注 |
|---|---|---|---|
| 分层抽象 | 降低模块耦合，允许执行后端/模型结构变化 | 接口与对象数量增加 | 追踪跨层调用时 |
| 显式数据合同 | 避免隐式共享状态 | 需要维护字段和生命周期 | debug 错误 batch/请求错配 |
| 异步提交/完成分离 | 提高重叠执行和吞吐 | stale state、回调和回收更复杂 | 长尾延迟、乱序结果 |
| 资源池/缓存 | 降低重复分配和计算 | 引用、淘汰和一致性复杂 | 显存压力与 cache hit |

## 12. 本篇总结

把逻辑 token 前缀映射到可复用的物理 KV blocks，并在请求并发、抢占、滑窗和异步传输中保证引用与回收安全。

本篇必须掌握的三个问题：

1. 入口 API 把什么对象交给本层？
2. 哪个功能函数真正改变核心状态/形成执行动作？
3. 完成/异常/取消如何回到上游并释放资源？


## 源码行级定位：本轮已核验的定义入口

以下行号来自固定分支 `v0.35.0-study` 的 GitHub 源码页面；它们只标记已实际定位的函数定义，不代表所有间接调用点。

| 符号 | 固定分支源码位置 | 核验说明 |
|---|---|---|
| `KVCacheManager.get_computed_blocks()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L2685) | 请求级本地 prefix cache lookup。 |
| `KVCacheManager.allocate_slots()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L2866) | 完整参数契约与分配主逻辑。 |
| `KVCacheManager.free()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L3323) | 请求 block 释放入口。 |
| `KVCacheManager.remove_skipped_blocks()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L3338) | 滑窗等不再需要 block 的安全移除入口。 |
| `KVCacheManager.cache_blocks()` | [源码定义](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py#L3565) | 将已计算 block 提交到 prefix cache。 |

## 附录 A：函数入口索引

| API | 作用 | 源码文件 |
|---|---|---|
| `KVCacheManager.get_computed_blocks()` | 请求级 prefix lookup；返回命中 block 集合、本地已计算 token 数和共享前缀边界等信息。 | 见 §1.1 源码入口地图 |
| `KVCacheManager.allocate_slots()` | 计算本轮需要的 slots，处理 computed blocks、lookahead、external tokens、watermark 与 reserved blocks。 | 见 §1.1 源码入口地图 |
| `KVCacheCoordinator.get_num_blocks_to_allocate()` | 按 cache group/spec 计算各组实际 block 需求。 | 见 §1.1 源码入口地图 |
| `KVCacheBlockPool` 的物理 block 获取路径（沿 coordinator 调用追踪） | 从 free pool 取得物理 block；具体方法以对应 pool 实现为准。 | [vllm/v1/core/single_type_kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py) |
| `KVCacheManager.cache_blocks()` | 将已完成计算的完整 block 关联到 hash，供后续 prefix lookup。 | 见 §1.1 源码入口地图 |
| `KVCacheManager.free() / free_request()` | 释放请求持有的 block 引用；命中缓存的 block 可继续驻留。 | 见 §1.1 源码入口地图 |
| `KVCacheManager.remove_skipped_blocks()` | 对 sliding-window 等不再需要的历史范围进行安全回收。 | 见 §1.1 源码入口地图 |
| `KVCacheManager.reset_prefix_cache()` | 清理 prefix cache 状态，受引用与正在使用资源约束。 | 见 §1.1 源码入口地图 |

## 附录 B：配套图文件

- `assets/05-01-architecture.svg`：架构边界与状态归属。
- `assets/05-02-main-flow.svg`：主流程阶段图。
- `assets/05-03-collaboration.svg`：跨模块协作闭环。

## 附录 C：原 HLD 主题与内容基线（保留）

以下完整保留原 HLD 内容，便于逐节对照概要设计，避免深化时丢失原有术语、组织方式和主题边界。

---

# 05｜KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理

> **源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，分支 / Tag：`v0.35.0-study`。  
> **核心源码：** [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)  
> **协作实现：** [`kv_cache_coordinator.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)、[`single_type_kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py)、[`kv_cache_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)

本篇从 Scheduler 的 `allocate_slots()` 调用继续向下，解释 vLLM V1 如何把“请求还要处理多少 token”转化为“需要哪些 KV blocks”，以及如何在请求结束、Prefix Cache 命中、抢占和滑动窗口等场景下维护 block 生命周期。

**本篇核心边界：** KV Cache Manager 管理的是 KV cache 的 block 元数据、分配关系、缓存复用和生命周期；GPU 上真正存放 K/V 数值的 tensor 由执行侧按 block mapping 访问。不要把 Manager、Block Pool 和 KV tensor 当成同一个对象。

---

## 1. 为什么需要 KV Cache Manager

自回归推理过程中，每个请求会不断生成 token。Transformer 的历史 token 对应的 Key / Value 不应在每个 Decode step 中全部重新计算，因此需要把历史 KV 保存下来。

如果直接按每个请求创建一块连续、独占的 KV tensor，会遇到：

- 请求长度不同，内存预留和实际使用不匹配；
- 请求结束时间不同，连续内存难以灵活回收；
- 多个请求可能有相同 Prompt 前缀，独立存储会重复占用显存；
- 长请求和短请求混合时，静态分配容易产生碎片；
- 抢占、异步执行、远端 KV 传输会让资源生命周期更加复杂。

vLLM V1 使用 block 化的 KV cache 管理方式。请求的 token 位置通过 block table 映射到物理 KV cache blocks。Manager 负责维护这些映射与资源状态，使 Scheduler 能以请求为单位申请和释放 KV 资源。


---

## 2. 系统分层：从 Manager 到实际 KV Tensor

### 2.1 `KVCacheManager`

`KVCacheManager` 是 Scheduler 面向 KV cache 的主要接口。其职责包括：

- 创建 KV cache coordinator；
- 对请求执行 prefix cache lookup；
- 计算并分配新 slots；
- 释放请求持有的 blocks；
- 移除滑动窗口之外不再需要的 blocks；
- 暴露 request 的 block IDs；
- 维护 cache stats、events、block copies 等附加状态。

它尽量把底层多 group、不同 attention 类型和 block pool 细节隐藏起来。

### 2.2 `KVCacheBlocks`

`KVCacheBlocks` 是 `KVCacheManager` 与 Scheduler 之间的结果封装。源码注释明确说明，它用于隐藏 Manager 内部数据结构。

它的 `blocks` 外层维度是 KV cache group，内层是该 group 的 `KVCacheBlock` 序列。不能把它想象成简单的 `list[block]`：多 group 场景下，不同 group 的 block size 或管理方式可能不同。

`get_block_ids()` 将对象引用转换为按 group 组织的 block ID 列表，供 SchedulerOutput 等执行侧合同使用。

### 2.3 `KVCacheCoordinator`

Coordinator 负责把多个 KV cache group 的操作统一协调起来，例如：

- 在各个 group 中查找可复用的 prefix；
- 计算各 group 需要新增多少 blocks；
- 统一分配新 blocks；
- 处理缓存提交、释放和滑动窗口回收；
- 对 hybrid 模型协调不同 KV 管理策略。

### 2.4 Single-type Manager 与 Block Pool

底层不是一个所有模型都完全相同的 block 管理器。当前分支中，`KVCacheManager` 从 `single_type_kv_cache_manager.py` 引入多种管理器，例如：

- `FullAttentionManager`
- `MambaManager`
- `CrossAttentionManager`

这些管理器处理不同 KV cache 类型的布局与生命周期约束。Coordinator 组合它们，Block Pool 则提供物理 block 元数据和空闲资源管理。

### 2.5 KV Cache Tensor

真正的 K/V 数值位于执行侧分配的 GPU KV cache tensor 中。Manager 中的 `KVCacheBlock` 是管理元数据，不是 K/V 张量数据本身。

---

## 3. 核心对象与概念

| 对象 / 概念 | 作用 | 不应误解为 |
|---|---|---|
| `KVCacheBlock` | 单个 block 的元数据对象 | 一个完整 KV tensor |
| `block_id` | 物理 block 的编号 | token ID 或 request ID |
| `block_hash` | 完整 prefix block 的缓存查找标识 | KV 内容本身 |
| `ref_cnt` | block 当前被请求等引用的计数语义 | GPU tensor 的引用计数 |
| `KVCacheBlocks` | 按 group 封装的 block 引用集合 | 仅包含单一 group 的列表 |
| `BlockPool` | 管理 block 元数据、空闲块和缓存查找 | GPU 显存分配器本身 |
| `KVCacheCoordinator` | 多 group 资源操作的协调层 | Scheduler |
| `KVCacheManager` | Scheduler-facing KV 管理 API | Attention backend |

### 3.1 为什么要按 KV Cache Group 组织？

一个模型可能包含不同类型的层或缓存布局。若所有层都强行使用一个相同的 block table 假设，混合架构会受到限制。

因此 `KVCacheBlocks.blocks[i]` 表示第 i 个 KV cache group 的 block 序列。外层按 group 组织，可以容纳不同 group 使用不同 block size 或管理策略的演进。

---

## 4. Prefix Cache：请求如何复用已有计算结果

Prefix Cache 的核心思想是：如果两个请求的前缀 token 内容和相关计算配置相同，那么前一个请求已经计算并缓存的完整 KV blocks 可以被后一个请求复用。


### 4.1 Prefix Cache lookup 的入口

`KVCacheManager.get_computed_blocks(request, max_cache_hit_length)` 是请求级 lookup 入口。

它首先检查：

- 是否启用了 caching；
- 当前 request 是否允许 prefix cache lookup；
- 请求的 cache hit 上限；
- 请求是否需要跳过 cache read，例如某些 prompt logprobs 或 pooling 场景。

随后由 Coordinator 的 `find_longest_cache_hit()` 查找最长可复用前缀，返回：

1. 命中的 block 集合；
2. 新发现的本地已计算 token 数；
3. `shared_prefix_boundary`。

### 4.2 为什么最后一个 token 必须重新计算？

源码明确说明：即使所有 prompt tokens 都命中缓存，仍然需要重新计算最后一个 token，以得到该位置对应的 logits。

因此 lookup 的最大命中长度会被限制在请求 token 长度之前。由于 `allocate_slots()` 要求计算位置满足 block-size 对齐，这可能导致不仅最后一个 token、而是最后一个 block 的部分 token 需要重新计算。

这是一个很重要的正确性约束：**KV 命中不代表可以跳过获取下一 token 所需 logits 的计算。**

### 4.3 Block hash 的基本思路

Prefix Cache 的查找键建立在 token prefix block 的 hash 上。逻辑上可以理解为：

```text
Block 0 hash = H(seed, prefix tokens in block 0)
Block 1 hash = H(Block 0 hash, prefix tokens in block 1)
Block 2 hash = H(Block 1 hash, prefix tokens in block 2)
...
```

这是理解链式 prefix identity 的示意，不应把它当成某个固定 hash 函数的逐行实现。真实 hash 输入还会受到 cache salt、hash 算法、lookahead、multimodal metadata 等实现因素影响。

### 4.4 为什么只缓存完整 block？

完整 block 才有稳定、可复用的 prefix 边界。一个还没有填满的尾部 block 可能在后续追加 token，因此不能像已经完成的 prefix block 那样直接作为稳定缓存项复用。

源码中 `get_computed_blocks()` 的文档也明确指出返回的 computed blocks 必须是 full blocks。

### 4.5 Cache hit 与 block 引用

新请求命中已有 block 后，需要将它纳入新请求的 block bookkeeping，并维护对应引用关系。多个请求可以引用相同的缓存 block，而不是复制一份 KV tensor。

当请求结束时，释放的是该请求持有的引用。若 block 仍被其他请求引用，或者仍作为可复用缓存保留，它不会因此立即变成可分配空闲块。

---

## 5. `allocate_slots()`：核心资源分配算法

源码入口：[`KVCacheManager.allocate_slots()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)


这是本篇最重要的函数。Scheduler 提供本轮请求需要新增计算的 token 数，Manager 将其转换成所需 blocks，并判断当前资源池能否满足。

### 5.1 参数含义

| 参数 | 含义 |
|---|---|
| `request` | 需要分配 KV 的请求 |
| `num_new_tokens` | 本轮新增并要计算的 token 数 |
| `num_new_computed_tokens` | 新命中的本地 prefix cache token 数 |
| `new_computed_blocks` | 上述本地命中对应的 blocks，按 group 组织 |
| `num_lookahead_tokens` | speculative decoding 可能需要的 lookahead slots |
| `num_external_computed_tokens` | 由 KV connector 提供的外部已计算 token 数 |
| `delay_cache_blocks` | 是否延迟提交缓存，常见于远端 KV 接收尚未完成的场景 |
| `num_encoder_tokens` | Encoder-Decoder 模型的 encoder KV 需求 |
| `full_sequence_must_fit` | 是否要求完整序列容量一次性满足 |
| `reserved_blocks` | 为其他 in-flight 请求预留的 blocks |
| `has_scheduled_reqs` | 本轮是否已经有请求被安排，影响 watermark |
| `skip_zeroing_group_ids` | 外部异步写入的 group，避免与 zeroing 冲突 |

这些参数反映了 V1 KV 管理并不只是“算 token 数除以 block size”。它需要同时考虑本地缓存、远端缓存、异步写入、speculative lookahead、encoder cache 和多种 group 语义。

### 5.2 三段式处理逻辑

`allocate_slots()` 的 docstring 将分配过程归纳为三个阶段。

**阶段 A：处理已计算区域与容量检查**

- 根据当前已计算 token、prefix hit 和外部 hit 确定计算进度；
- 对 sliding window 等场景，移除已经不需要保留的 blocks；
- 计算新 token 和 lookahead token 对应的 slot 需求；
- 计算 watermark 和 reserved blocks；
- 如果可用 block 不足，尝试 reclaim hook；仍然不足则返回 `None`。

**阶段 B：接纳 Prefix Cache / External KV 区域**

- 将本地 prefix hit 对应的 computed blocks 接入请求 bookkeeping；
- 对 connector 提供的 external computed tokens，按需为本地执行窗口分配 blocks；
- 处理特定 group 的保留策略；
- 避免异步加载中的 block 被错误地 zeroing。

**阶段 C：分配本轮要计算的新增 token**

- 由 Coordinator 根据各 group 的策略分配新 blocks；
- 如果 `delay_cache_blocks=True`，返回 blocks，但暂不提交 cache；
- 否则只缓存已经 finalized、可提交的 token 范围；
- 最后把新 blocks 封装成 `KVCacheBlocks` 返回给 Scheduler。

### 5.3 `num_tokens_need_slot` 与 lookahead

代码将本轮 main model token 进度与 lookahead token 数合并，形成需要 slot 的 token 范围，并限制在 `max_model_len` 内。

Speculative decoding 可能先为 draft tokens 预留空间，但 draft tokens 并非都一定会被接受。因此源码在提交缓存时，会将可缓存 token 数限制到 `request.num_tokens`，避免把尚未确认的 draft token 当成稳定 prefix cache。

### 5.4 Watermark：为什么不把空闲块全部用光？

Manager 支持 watermark，初始化时将比例转换为 block 数：

```python
self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
```

watermark 的目的，是在接纳 waiting / preempted 请求时保留一定空闲 block headroom，降低资源耗尽后频繁抢占的概率。

当前实现中，watermark 只在特定条件下应用：本轮已经有请求 scheduled，且当前 request 状态属于 WAITING 或 PREEMPTED。不能简单理解为所有分配请求都固定预留 watermark。

### 5.5 `reserved_blocks`：保护 in-flight 请求

异步执行时，某个已在运行的 Prefill 可能还需要后续 KV blocks 才能完成。若新准入请求一次性消耗所有空闲 blocks，就可能使已在途请求无法继续推进。

因此 `reserved_blocks` 会从当前 free blocks 中扣除，作为其他 in-flight sequence 的容量保护。它与 watermark 的语义不同：

- watermark：给 waiting / preempted 准入保留 headroom；
- reserved_blocks：为已在途工作保留容量，避免异步执行死锁或停滞。

### 5.6 为什么 `allocate_slots()` 返回 `None`？

`None` 表示当前资源条件下无法完成本次分配，并不代表程序异常。

Scheduler 收到 `None` 后，可以尝试抢占低优先级/队尾请求释放 KV blocks，再重新尝试；若不能安全释放或存在 pending async frees，也可能推迟该请求。

---

## 6. Block Pool：空闲块、缓存与淘汰

Block Pool 是物理 block 元数据的集中管理层。它与单请求 block table 不同：请求持有 block 的映射关系，而 Pool 管理可分配 blocks、缓存索引和空闲队列。

### 6.1 Free Block Queue

源码 `kv_cache_utils.py` 中定义了 `FreeKVCacheBlockQueue`。其设计使用 block 对象自身的前后指针维护双向链表，支持在 O(1) 时间从队列中间移除 block。

为什么不简单使用 Python `deque`？

因为缓存命中时，某个 block 可能仍在 free queue 中等待淘汰，但它刚刚被新请求命中，需要从可淘汰队列中移除或更新其位置。支持 O(1) 的中间移除可以避免线性查找。

队列的淘汰顺序以 LRU 为基础；相同最近访问时间时，还会考虑 block hash 链尾等因素。具体排序细节以 `kv_cache_utils.py` 实现为准。

### 6.2 Ref Count 与可回收性

需要区分两个状态：

- 请求不再需要某个 block；
- 该 block 已经可以重新分配给其他请求。

多个请求可能共享同一 prefix block。释放其中一个请求的引用，并不意味着其他请求也不再使用它。

因此引用计数归零、缓存是否保留、是否进入可淘汰队列，以及最终是否返回 free pool，是不同层次的判断。

### 6.3 LRU 淘汰与 Prefix Cache

当 block 没有活跃请求引用时，它仍可能保留在 prefix cache 中供未来请求复用。资源压力增加时，Pool 才需要淘汰缓存项，把物理 block 重新变成可分配资源。

因此：

```text
Request releases block
        │
        ▼
No active request reference?
        │
        ├─ No → block remains shared / referenced
        │
        └─ Yes → may remain cached
                    │
                    └─ eviction → free pool
```

这也解释了为什么“请求结束释放 KV”不等于“所有 block 立即从缓存中清空”。

---

## 7. Sliding Window 与不再需要的 KV Blocks

对于 Sliding Window Attention，模型每一步只需要读取有限范围内的历史 token。超过窗口范围的旧 KV blocks 在满足安全条件后可以被释放。

`KVCacheManager.remove_skipped_blocks()` 将该操作委托给 Coordinator。

### 7.1 为什么不能按 optimistic progress 立即释放？

异步执行时，Scheduler 的 `num_computed_tokens` 可能已经提前推进，但早先提交的 GPU step 仍可能需要读取旧窗口内的 KV blocks。

因此源码强调按 processed-token basis 回收：释放边界必须考虑 `num_in_flight_tokens`，不能只使用乐观的已调度进度。

### 7.2 Speculative token 回滚

Speculative decoding 中，draft tokens 可能被拒绝。若在尚未确认前就把对应 block 当成不可逆的已完成状态，后续回滚会遇到不一致。

因此 block 回收与 cache commit 都需要区分：

- 已计算；
- 已调度但 in-flight；
- 已确认可提交；
- speculative、可能回滚的 token。

---

## 8. Hybrid KV Cache：为什么不是一个统一 block 策略

当前分支的 `KVCacheManager` 明确通过 Coordinator 和 `single_type_kv_cache_manager.py` 支持多种管理器。不同 KV 类型的资源需求不同：

| 类型 | 管理关注点 |
|---|---|
| Full Attention | 历史 KV 按 block 持续增长，prefix cache 可复用 |
| Sliding Window | 只保留窗口及额外需要的历史范围，旧 blocks 可回收 |
| Mamba / SSM | 需要管理状态与可缓存边界，不等同于普通 Attention KV |
| Cross Attention | Encoder KV 生命周期与 Decoder token 进度不同 |

### 8.1 Coordinator 的价值

Coordinator 将各个 group 的需求汇总起来，避免 Scheduler 自己分别计算每一层、每一类 KV block。

例如，同一请求可能在不同 group 中具有不同的 cache hit 深度。Coordinator 需要处理各 group 的命中边界，并在 hybrid 场景下决定一个可安全继续计算的统一位置。

### 8.2 `shared_prefix_boundary`

当前 `get_computed_blocks()` 除了返回 blocks 和 computed token 数，还返回 `shared_prefix_boundary`。它用于表达 sparse-retention group（例如 Mamba / sliding window）尚未缓存、但其他 group 已经形成共享前缀的边界。

这个边界的意义是：避免稀疏保留策略过早丢弃一个对后续 sibling requests 复用有价值的共享前缀 junction。

不要将 `shared_prefix_boundary` 与普通的 cache hit token 数混为一谈。

---

## 9. KV Connector：本地缓存与远端 KV 的衔接

在 P/D disaggregation 或 KV offload 等场景中，KV 不一定只存在于当前 Worker 的本地 GPU cache。KV Connector 可以提供外部已计算 token 的 KV 数据。

`allocate_slots()` 因此包含：

- `num_external_computed_tokens`；
- `delay_cache_blocks`；
- `reserved_blocks`；
- `skip_zeroing_group_ids`。

### 9.1 本地命中与外部命中

可把请求前缀分为：

```text
[本地已计算 / 本地 cache hit]
[connector 提供的 external computed tokens]
[本轮需要新计算的 tokens]
[speculative lookahead slots]
```

这几段的资源语义不同：

- 本地 hit：本地已有对应 blocks；
- external hit：逻辑上已计算，但本地可能还需要为加载或执行窗口准备 blocks；
- new tokens：本轮需要模型真正计算；
- lookahead：为 speculative decoding 预留，不一定最终成为有效 token。

### 9.2 延迟 cache commit

远端 KV 接收尚未完成时，不能把尚未真正写入的内容当成本地可复用缓存。因此 `delay_cache_blocks` 会让 Manager 暂缓提交缓存状态，待传输完成后再完成相应生命周期管理。

### 9.3 资源安全

远端 KV 的异步写入与本地 GPU 计算可能并发进行。若一个 block 同时被清零、写入或复用，可能造成数据破坏。

因此 `skip_zeroing_group_ids`、deferred block free 和 connector metadata 都属于资源生命周期正确性的一部分。

---

## 10. Block Copy / Copy-on-Write 与 Mamba Checkpoint

KV Cache Manager 不只处理 allocate/free，还会向 Scheduler 提供一些需要在执行侧完成的 block 操作。

例如 `take_kv_cache_block_copies()` 会收集各 single-type manager 的 pending COW copies，并将源/目标 block 转换为 `KVCacheBlockCopy` 结构。

它的语义是：执行侧需要在对应 step 中完成 block copy，Manager 需要暂时保留相关 endpoints，直到执行安全完成。

Mamba prefill checkpoint 和 boundary state offload 则用于特定模型状态的缓存与跨请求复用。它们不是普通 Attention KV block 的简单副本。

这些机制说明，KV cache 生命周期不只是 Python 对象增删；某些元数据操作必须与 GPU step 的执行完成边界同步。

---

## 11. KV Cache Events 与可观测性

Manager 提供 prefix cache stats、KV cache events 和 usage 等接口。

| 接口 | 作用 |
|---|---|
| `usage` | 返回当前 block pool 使用率 |
| `make_prefix_cache_stats()` | 获取并重置 prefix cache 统计 |
| `take_events()` | 取出 block pool 产生的 KV cache events，并补充 group 语义元数据 |
| `get_blocks()` | 查询某请求持有的 KVCacheBlocks |
| `get_block_ids()` | 获取请求按 group 组织的 block IDs |
| `estimate_cached_tokens()` | 估计请求已有缓存覆盖的 token 数 |
| `reset_prefix_cache()` | 清空 prefix cache 状态，受 Coordinator 是否允许 reset 约束 |

### 11.1 性能排查指标

| 现象 | 可能原因 |
|---|---|
| KV usage 长时间接近 100% | 并发请求 / 上下文长度过大，或 cache 保留与淘汰压力高 |
| Prefix cache hit 低 | 请求前缀差异大、cache lookup 被禁用、block 对齐或 hash 条件不匹配 |
| `allocate_slots()` 经常返回 None | 可用 blocks 不足、watermark / reservation 限制、in-flight 资源未释放 |
| Preemption 频繁 | KV 容量无法承载当前并发工作集 |
| 远端 KV 请求停留时间长 | connector transfer / admission gating 成为瓶颈 |
| Cache hit 很高但 Prefill 仍有计算 | 最后 token 重算、block 对齐、group hit divergence 或模型状态边界限制 |

---

## 12. 从 Linux 内核视角理解 KV Cache 生命周期

| vLLM 概念 | 系统软件类比 | 需要注意的差异 |
|---|---|---|
| Block Pool | 页面帧池 / slab 管理池 | KV block 是模型缓存资源，不是 CPU 页帧 |
| Block ID | 物理页框编号 | 由执行侧解释为 KV tensor 对应位置 |
| Request block table | 进程页表式映射 | 不是 CPU MMU 页表 |
| `ref_cnt` | 共享对象引用计数 | 还需考虑 cache 保留与 in-flight GPU 使用 |
| Prefix Cache | 内容寻址缓存 | hash 命中仍需满足模型和 cache 语义约束 |
| LRU eviction | 页缓存淘汰 | block 还受请求引用、group 与执行状态约束 |
| Deferred free | 延迟回收 | 必须等 GPU / connector 等异步使用安全结束 |

对内核工程师最值得关注的主线是：

1. **对象所有权：** 请求、缓存、Pool 分别持有什么引用？
2. **并发安全：** GPU 仍可能访问时，谁负责阻止 block 被复用？
3. **资源回收：** 哪些 token 已真正 processed，哪些只是 scheduled？
4. **跨层协议：** Scheduler、Manager、Coordinator、Worker 如何交换 block ID 和执行元数据？

---

## 13. 源码阅读路线

按固定分支阅读：

1. [`KVCacheBlocks`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：理解 group 维度与 block ID 转换。
2. [`KVCacheManager.__init__()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：理解 Coordinator、block pool、watermark 初始化。
3. [`get_computed_blocks()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：理解 prefix lookup 和最后 token 重算约束。
4. [`allocate_slots()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：本篇核心，逐段跟踪三阶段分配。
5. [`free()` / `remove_skipped_blocks()`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)：理解释放与 sliding window 回收。
6. [`kv_cache_coordinator.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)：理解多 group 协调。
7. [`single_type_kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py)：理解 Full Attention、Mamba、Cross Attention 等策略。
8. [`kv_cache_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)：理解 `KVCacheBlock`、hash、Free Block Queue 和 pool 的底层机制。

### 13.1 函数入口索引

| 函数 / 类型 | 阅读目标 | 源码 |
|---|---|---|
| `KVCacheBlocks` | Scheduler-facing block 集合封装 | 见 §1.1 源码入口地图 |
| `KVCacheManager.__init__` | 初始化 Coordinator / Pool / watermark | 见 §1.1 源码入口地图 |
| `prefix_cache_lookup_enabled` | 判断请求能否 lookup prefix | 见 §1.1 源码入口地图 |
| `get_num_cached_tokens` | 只探测命中量，不持有 block 引用 | 见 §1.1 源码入口地图 |
| `get_computed_blocks` | 获取本地命中 blocks | 见 §1.1 源码入口地图 |
| `get_computed_blocks_for_connector` | Hybrid + KV connector 命中协调 | 见 §1.1 源码入口地图 |
| `allocate_slots` | 分配请求所需 KV blocks | 见 §1.1 源码入口地图 |
| `free` | 释放请求持有的 blocks | 见 §1.1 源码入口地图 |
| `remove_skipped_blocks` | 回收滑动窗口之外的 blocks | 见 §1.1 源码入口地图 |
| `take_kv_cache_block_copies` | 取出 pending COW copies | 见 §1.1 源码入口地图 |
| `FreeKVCacheBlockQueue` | 空闲块队列与淘汰顺序 | 见 §1.1 源码入口地图 |
| `get_kv_cache_coordinator` | 创建协调器 | 见 §1.1 源码入口地图 |

> 行号策略：本篇通过固定分支 Raw 源码核对了 `kv_cache_manager.py` 的关键实现，文档使用固定分支文件链接而非未经 GitHub Blob 页面复核的行号。后续如需逐函数行号，应以该分支 Blob 页面显示为准。

---

## 14. 本篇总结

KV Cache Manager 的主链可以记成：

```text
Scheduler decides token work
          │
          ▼
KVCacheManager.allocate_slots()
          │
          ├─ merge local / external computed prefix
          ├─ compute required slots
          ├─ release safe skipped blocks
          ├─ check free capacity / watermark / reservation
          ├─ Coordinator allocates blocks by KV groups
          └─ cache finalized prefix blocks
          │
          ▼
KVCacheBlocks → SchedulerOutput → Executor / Worker
          │
          ▼
request completion / preemption / sliding-window eviction
          │
          ▼
Coordinator / BlockPool release and cache lifecycle
```

请牢牢记住三个结论：

1. **KVCacheManager 管理 block 元数据与生命周期，不是 KV tensor 本体。**
2. **Prefix Cache 复用的是已计算前缀对应的 KV blocks；命中后仍可能需要重算最后 token 或对齐边界。**
3. **scheduled、processed、in-flight、cacheable 是不同状态；异步执行下不能提前释放仍可能被 GPU 访问的 blocks。**

**下一篇：06｜Executor：执行编排、SchedulerOutput 消费与 Worker 调度。**

