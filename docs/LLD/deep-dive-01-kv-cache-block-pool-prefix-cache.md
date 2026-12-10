# 专题深入分析一：KV Cache Manager——Block Pool 与 Prefix Cache

> 独立专题深入分析。本文不替代 03–12 对应 LLD，而是解释背景知识、设计动机、运行原理、收益与代价，并给出可复现的源码阅读路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)。未逐行核验的位置只链接文件，不虚构行号。

## 0. 核心问题

为什么 vLLM 需要 Paged KV、Block Pool、Prefix Cache 和引用生命周期管理？这些设计如何共同决定在线推理的显存利用率、首 token 延迟和并发能力？

![概念与实现关系](assets/DD1-01-kv-concepts.svg)

## 1. 背景：为什么 KV cache 会成为推理系统的核心资源

自回归 Transformer 在生成第 t 个 token 时，需要访问此前 token 的 Key/Value。若每一步都重新计算历史 token 的 K/V，计算量会随生成长度反复累积。KV cache 将已计算的 K/V 保存下来，使 Decode 只需计算新增 token 的 K/V，再读取历史缓存。

但线上服务的请求长度不同、到达/完成时间不同、batch 动态变化。若每条请求申请一段连续大显存，容易产生内部碎片；若缓存只按请求私有，重复 prompt 会重复计算；若无限保留 prefix，又会耗尽显存。KV Cache Manager 因而同时解决分配、复用、引用、淘汰和安全回收。

## 2. 从连续 KV 到 Paged KV：Block Pool 的设计动机

Paged KV 把 token 维度切成固定大小 block。请求的逻辑序列由一串 block ID 表示，物理 KV tensor 中的 block 可以不连续。Attention 通过 block table 把逻辑 token block 映射到物理 block。

优点：请求增长时按需追加 block；请求结束时归还 block；多个请求可以共享相同 prefix block；调度器可以用 block 数估算容量。代价：attention kernel 需要额外地址映射；block size 会影响内部碎片、hash 粒度和 kernel 访存布局。

## 3. 三层架构：Manager、Coordinator、Single-type Manager / Pool

`KVCacheManager` 是 Scheduler 面向 KV 的门面，暴露 lookup、allocate、free、cache commit 等请求级操作。`KVCacheCoordinator` 将一个模型的多种 KV cache group 协调起来；每个 single-type manager 处理特定 cache 语义；Block Pool 管理实际物理 block 的空闲队列、引用计数和缓存索引。

分层的意义是：Scheduler 不需要知道每种 attention 的内部 block 组织；Coordinator 不需要实现物理 tensor kernel；Block Pool 不需要理解请求调度策略。每层只暴露更窄的数据合同。

## 4. Prefix Cache：hash 如何连接逻辑前缀与物理 block

Prefix caching 的关键是给完整 token block 计算稳定 hash，并把 hash 映射到已计算的 KV block。hash 通常要结合前序上下文/父 block 信息，避免相同局部 token 序列在不同上下文下错误命中。lookup 时沿 request.block_hashes 查找最长可复用前缀。

为什么强调完整 block：尾部不完整 block 后续还会追加 token，若过早建立 hash，追加后的上下文身份会变化。完整 block 边界使缓存 key 稳定，也让多个请求以相同 token/block 粒度共享。

## 5. Cache hit 不是“复制 KV”：引用计数与所有权

命中后，Request 获得对 block 的引用，而不是把 KV tensor 复制一份。Block 的 refcount 需要反映活动请求/共享使用者；请求完成时释放自己的引用，只有引用归零且不再被 in-flight GPU 工作读取时，物理 block 才能回到 free pool。

缓存索引本身可以被淘汰，但活动请求持有的 block 不能被直接复用。这里要区分“缓存可命中性”和“物理块是否可回收”：二者相关但不是同一个状态。

## 6. allocate_slots：从 token 需求到物理容量

`allocate_slots()` 的输入不仅是 `num_new_tokens`。它还要考虑本地已计算 token、外部 KV 已计算 token、lookahead/speculative token、encoder token、是否要求完整序列适配、reserved blocks、watermark 和 group-specific 需求。

典型步骤：①计算本轮模型主序列要覆盖的 token 边界；②按 coordinator/group 计算每组 block 需求，并处理 sliding-window 等可跳过历史；③考虑 watermark/reserved/in-flight 限制；④向 pool 申请物理 blocks；⑤形成 KVCacheBlocks 返回 Scheduler。返回 `None` 表示当前容量无法满足请求，Scheduler 可延后或抢占。

## 7. Watermark、Reserved Blocks 与 in-flight 安全

Watermark 是保留的空闲容量阈值，避免把 pool 用到极限后频繁发生抢占抖动。Reserved blocks 保护已经排入执行但尚未完成的工作，避免新的分配把即将被 GPU 使用的 block 当作空闲。`num_in_flight_tokens` 让释放边界基于已完成计算进度，而不是乐观的调度进度。

这和异步 I/O 中“提交不等于完成”的思想相同：调度器可能已经把 token 放入一个 step，但设备尚未完成对 KV 的读取/写入。只有完成边界推进后，旧 block 才可能安全回收。

## 8. Sliding Window、Speculative Rollback 与 Hybrid Cache

Sliding-window attention 不需要永久保留窗口之外的所有 KV，但不能按调度器乐观进度立刻释放，因为 in-flight step 可能仍在读取旧窗口；speculative decoding 还可能拒绝 draft tokens，使逻辑进度回退。Hybrid 模型的 full attention 与 Mamba/SSM cache 组具有不同状态语义，Coordinator 必须计算各组共同认可的 prefix boundary，而不能只依据某一组的命中深度。

这也是为什么“统一 block pool”不等于“所有层完全相同的 cache 规则”。统一的是调度接口，底层 group manager 可以有不同分配和保留策略。

## 9. KV Connector：本地 Prefix Cache 与远端 KV 的组合

外部 KV connector 把远端已经计算的 KV 视为另一种可复用来源。Scheduler/Manager 需要区分本地命中 token 与外部命中 token；外部传输完成前不能把数据当作已就绪；cache commit 可能延迟到传输或执行边界之后。`num_external_computed_tokens`、`delay_cache_blocks` 等参数体现了本地内存管理与远端 KV 生命周期的耦合。

网络工程师需要特别注意：KV connector 的逻辑数据路径、元数据握手和完成通知，与底层 RDMA/UCX/NIXL transport 是不同层次。不要从“使用 RDMA”推断所有 KV cache 管理动作都由网卡完成。

## 10. 性能模型与调优

重点观察 prefix cache hit rate、实际复用 token 数、block allocation failure、eviction、free block 水位、preemption 次数、KV transfer wait、cache group imbalance 和 GPU memory bandwidth。高 hit rate 不一定意味着低延迟：命中可能带来引用/metadata 开销，外部命中还受网络完成时间影响。

block size 的权衡：更小 block 减少尾部浪费并提高 prefix 匹配粒度，但增加 block table/metadata 与管理开销；更大 block 降低元数据开销，却增加内部碎片并降低部分前缀复用率。实际选择要结合模型、backend 和 workload。

## 11. 源码阅读与实验路线

建议顺序：`KVCacheManager.get_computed_blocks()` → `allocate_slots()` → `KVCacheCoordinator` → `SingleTypeKVCacheManager` → `KVCacheBlockPool` → Scheduler 的调用点 → ModelRunner 的 block table/slot mapping。

实验：同一 prompt 连续请求观察 prefix hit；改变一个前缀 token观察 miss；并发相同 prompt观察共享 block/refcount；缩小 KV 容量观察 eviction/preemption；启用 sliding window 观察 skipped blocks；在有 connector 的测试环境观察 external computed tokens 和 delayed cache commit。

## 12. 重点源码入口

vllm/v1/core/kv_cache_manager.py|vllm/v1/core/kv_cache_coordinator.py|vllm/v1/core/kv_cache_utils.py|vllm/v1/core/single_type_kv_cache_manager.py|vllm/v1/core/sched/scheduler.py

## 结语：如何把原理映射回代码

阅读时沿着“问题 → 抽象对象 → 入口 API → 状态变更 → 执行/数据路径 → 完成与回收”追踪。不要只停留在类图或概念图；至少要在本地源码确认每个函数的调用者、参数和 side effect。

![端到端执行路径](assets/DD1-02-kv-runtime.svg)

## 源码入口

- [vllm/v1/core/kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
- [vllm/v1/core/kv_cache_coordinator.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)
- [vllm/v1/core/kv_cache_utils.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)
- [vllm/v1/core/single_type_kv_cache_manager.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/single_type_kv_cache_manager.py)
- [vllm/v1/core/sched/scheduler.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/sched/scheduler.py)

## 13. 一个可手算的 Block 与 Prefix Cache 示例

假设 scheduler block size 为 16 tokens，一个请求的 prompt token 数为 50。其 token 区间可分为：

| 逻辑范围 | token 数 | 是否形成完整 cache block | 说明 |
|---|---:|---|---|
| block 0 | 0–15 | 是 | 16 tokens |
| block 1 | 16–31 | 是 | 16 tokens |
| block 2 | 32–47 | 是 | 16 tokens |
| tail | 48–49 | 否 | 只有 2 tokens，不形成完整 prefix hash block |

若第二个请求拥有相同前 48 tokens，则它可以命中前三个完整 block。它获得的是这三个物理 block 的共享引用，而不是重新复制 48-token KV tensor。尾部两个 token 仍需要按当前请求状态继续计算。若两个请求随后追加不同 token，新增内容进入各自的后续 block，不会破坏共享前缀。

这个例子说明 prefix cache 的复用粒度与 block size 绑定：block size 越小，前缀复用边界越细；但 block table 项、hash 项和管理动作也更多。

## 14. Block Pool 的状态转换

一个物理 block 可用以下抽象状态理解（实际实现由 block metadata、refcount、hash/cache index 和 free queue 共同表达，并不一定存在同名 enum）：

```text
FREE
  │ allocate
  ▼
IN_USE(refcount > 0)
  │ request completes / releases reference
  ▼
RELEASABLE(refcount == 0)
  │ cached? ── yes ──> CACHED_EVICTABLE
  │                    │ cache eviction
  └──── no ────────────┘
                       ▼
                      FREE
```

需要特别注意：`CACHED_EVICTABLE` 不是“可以被任意覆盖”的同义词。活动请求引用、在途 GPU 工作以及 prefix cache 索引是不同的约束。排查 block 泄漏时，应分别统计：活动请求持有的 blocks、cache-resident blocks、free blocks 和由于异步 fence 暂缓释放的 blocks。

## 15. 分配失败如何回到调度决策

`allocate_slots()` 返回 `None` 的语义是“本轮当前资源约束下不能完成分配”。Scheduler 需要根据请求状态和策略决定延后、跳过、抢占或拒绝准入。把 `None` 当成异常会导致错误的故障处理；反过来，把真正的内部一致性异常当成普通容量不足也会掩盖 bug。

建议调试时同时记录：请求当前已计算 token、目标 token、prefix hit token、本地 free blocks、reserved blocks、watermark blocks、group-specific required blocks 和 reclaim/preemption 结果。只有把这些量放在同一条 trace 上，才能解释“为什么这个请求没有被调度”。

## 16. 进一步阅读与验证

- `get_computed_blocks()`：确认命中上限、最后 token 重算和 hybrid group reconciliation。
- `allocate_slots()`：按源码注释的三阶段分配逻辑逐段阅读，重点看 `num_in_flight_tokens`、`reserved_blocks` 和 `delay_cache_blocks`。
- `cache_blocks()` / `free()`：确认缓存提交与请求释放是两个动作。
- `remove_skipped_blocks()`：确认滑窗释放使用 processed/committed token 边界，而不是 optimistic scheduled boundary。
- `KVCacheCoordinator` 与 single-type manager：确认 group-specific block size 与共同 prefix boundary。

固定分支源码：[`kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)、[`kv_cache_coordinator.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)。
