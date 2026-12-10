# vLLM V1：KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理（详细设计 LLD）

> 对应 HLD：`05-kv-cache-manager.md`。本篇沿用原 HLD 的主题和术语，并把设计拆到入口、对象、调用阶段、协作边界和验证方法。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)，固定分支 `v0.35.0-study`。  
> 核验规则：未逐项确认的函数行号不标注；目录/文件链接用于定位，不把概念流程伪装成直接调用栈。

## 0. 本篇目标与范围

从逻辑 block 管理视角解释 KV cache 的分配、复用、引用计数、淘汰、滑窗释放及远端 KV 协作。

本篇重点回答：

1. 子系统在端到端请求链路中的位置是什么？
2. 哪个入口接收上游对象，输出交给谁？
3. 关键 API 分别承担什么责任，调用阶段如何衔接？
4. 核心数据结构是什么，谁创建、谁消费、谁更新？
5. 与相邻子系统如何形成协作闭环？
6. 并发、设备、进程、缓存或网络边界在哪里？
7. 如何通过固定分支源码和实验验证理解？

## 1. 系统位置与边界

![KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理架构边界](assets/05-kv-cache-manager-architecture.svg)

从逻辑 block 管理视角解释 KV cache 的分配、复用、引用计数、淘汰、滑窗释放及远端 KV 协作。

### 1.1 主要源码入口

- [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
- [`vllm/v1/core/kv_cache_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)
- [`vllm/v1/core/kv_cache_coordinator.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)
- [`vllm/v1/core/block_pool.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/block_pool.py)
- [`vllm/v1/core/kv_cache_events.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_events.py)
- [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer/)

### 1.2 上下游合同

- **上游提供：** 本子系统所需的请求状态、配置、调度结果或设备上下文；具体字段以固定分支定义为准。
- **本层负责：** 将上游语义转换为本层可执行/可管理的对象，并维护本层拥有的状态。
- **下游消费：** 本层形成的执行描述、数据映射、结果或生命周期事件。
- **不应越界承担：** 不替代相邻子系统的核心职责；例如控制层不实现 kernel，资源管理层不执行模型 forward。

## 2. 关键对象与数据合同

| 对象/数据 | 作用与边界 |
|---|---|
| KVCacheBlock | 逻辑管理单元，不等于一个 Python Tensor |
| KVCacheBlocks | 一次请求/一次分配所涉及的 block 集合视图 |
| BlockPool | 管理 free queue、引用计数、缓存与淘汰 |
| KVCacheCoordinator | 协调不同 KV cache group / manager 的分配策略 |
| Block Table | 逻辑 token block 到物理 KV block 的映射 |
| KV Tensor | 实际位于 Worker 设备内存中的 K/V 数据 |

### 2.1 对象生命周期追踪方法

对每个对象，阅读源码时记录四个位置：**构造点 → 首次写入/登记点 → 消费点 → 完成/释放点**。不要只看类定义；状态往往由多个方法分阶段维护。若对象跨越进程或设备边界，还要确认序列化、共享内存、CUDA Tensor 或通信 buffer 的所有权。

## 3. 关键入口 API 与功能函数

下表按主流程排序。函数名来自对应 HLD 和本系列源码入口；函数签名、具体重载和条件分支应以 `v0.35.0-study` 实际定义为准。

| API / 函数 | 流程阶段 | 阅读重点 |
|---|---:|---|
| `KVCacheManager.allocate_slots()` | 1 | 以固定分支源码定义/调用点为准 |
| `KVCacheManager.get_computed_blocks()` | 2 | 以固定分支源码定义/调用点为准 |
| `KVCacheManager.free()` | 3 | 以固定分支源码定义/调用点为准 |
| `KVCacheManager.remove_skipped_blocks()` | 4 | 以固定分支源码定义/调用点为准 |
| `KVCacheManager.reset_prefix_cache()` | 5 | 以固定分支源码定义/调用点为准 |
| `KVCacheManager.take_events()` | 6 | 以固定分支源码定义/调用点为准 |
| `BlockPool` | 7 | 以固定分支源码定义/调用点为准 |

### 3.1 入口函数的阅读模板

每个关键函数建议按以下顺序拆解：

1. **输入契约：** 参数由谁构造？是用户语义对象、调度描述、Tensor 还是设备句柄？
2. **前置条件：** 配置、状态、资源或 rank 是否已初始化？
3. **主逻辑：** 哪些对象被创建/更新？调用了哪些下游 API？
4. **输出契约：** 返回值、Future、事件或状态变更由谁消费？
5. **失败路径：** 资源不足、输入非法、执行失败或取消时如何处理？
6. **并发语义：** 是否 await、提交 Executor、跨 IPC、发起 CUDA kernel 或 collective？

## 4. 主流程：从入口到完成

![KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理核心生命周期](assets/05-kv-cache-manager-lifecycle.svg)

1. 请求进入调度前，基于 prompt token/block hash 查询可复用 prefix blocks
2. Coordinator 按 KV cache group 将请求映射到对应 manager
3. 计算本轮新增 token、lookahead 和保留 block 需求
4. 检查 watermark、free queue、reserved/in-flight blocks 与可回收空间
5. 满足条件时从 BlockPool 分配物理 block 并建立请求映射
6. SchedulerOutput 携带逻辑 block IDs / slot 信息交给执行侧
7. Worker 按 block table 和 slot mapping 写入/读取 KV Tensor
8. 请求推进时更新引用、滑窗边界和 speculative rollback 状态
9. 请求完成/取消/抢占时 free；可缓存完整 block 留在 prefix cache 池等待复用或淘汰

### 4.1 主流程中的关键分界

- **控制决策点：** 决定下一步做什么的地方；不要与执行动作混为一谈。
- **数据转换点：** 对象形态发生变化的地方；应追踪字段而不只是函数名。
- **异步边界：** Future、队列、IPC、CUDA stream 或网络传输可能使调用返回早于工作完成。
- **状态提交点：** 状态从“准备/已提交”转成“运行/完成/释放”的位置，需关注重复执行与乱序结果。

## 5. 协作流程与闭环

1. Scheduler 决定本轮要多少 token，KVCacheManager 判断是否有对应 KV slots
2. BlockPool 负责物理 block 的可用、引用和回收；Manager 负责请求级策略
3. Attention/Model Runner 使用 block table 与 slot mapping 访问设备 KV
4. KV Connector 将远端 KV 的 load/store 状态纳入本地 block 生命周期
5. KV events 把 block 分配/释放/缓存事件暴露给观测或外部组件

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

- 逻辑 block 管理与实际 KV Tensor 分配是不同层次
- Prefix Cache 通常以完整 block 为缓存边界，尾部未完成 block 不可直接当作稳定缓存
- 最后一个 prompt token 重新计算的语义需结合 causal attention 与 cache block 完整性理解
- watermark 预留安全余量，不能把全部 free blocks 都视为可分配
- reserved/in-flight blocks 防止异步执行尚未完成时过早回收
- 滑窗/推测解码回滚要求按已确认进度释放，不能按乐观进度释放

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

1. [`vllm/v1/core/kv_cache_manager.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_manager.py)
2. [`vllm/v1/core/kv_cache_utils.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_utils.py)
3. [`vllm/v1/core/kv_cache_coordinator.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_coordinator.py)
4. [`vllm/v1/core/block_pool.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/block_pool.py)
5. [`vllm/v1/core/kv_cache_events.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/core/kv_cache_events.py)
6. [`vllm/distributed/kv_transfer/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/vllm/distributed/kv_transfer/)

### 10.2 本地检索命令

1. `rg -n "def allocate_slots|def get_computed_blocks|def free|def remove_skipped_blocks" vllm/v1/core/kv_cache_manager.py`
2. `定位 BlockPool 的 free queue、ref count、LRU / evict 逻辑`
3. `追踪 block hash 的生成、查找与完整 block commit 时机`
4. `查看 KV cache events 与 KV Connector 对 block 生命周期的回调`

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

从逻辑 block 管理视角解释 KV cache 的分配、复用、引用计数、淘汰、滑窗释放及远端 KV 协作。

必须牢牢记住：

- 逻辑 block 管理与实际 KV Tensor 分配是不同层次
- Prefix Cache 通常以完整 block 为缓存边界，尾部未完成 block 不可直接当作稳定缓存
- 最后一个 prompt token 重新计算的语义需结合 causal attention 与 cache block 完整性理解
- watermark 预留安全余量，不能把全部 free blocks 都视为可分配

## 12. 对应 HLD 的主题索引

以下主题来自原 HLD，用于保持 HLD/LLD 一一对应；LLD 以入口 API、数据合同、调用阶段和验证路径进一步展开：

- 1. 为什么需要 KV Cache Manager
- 2. 系统分层：从 Manager 到实际 KV Tensor
- 2.1 `KVCacheManager`
- 2.2 `KVCacheBlocks`
- 2.3 `KVCacheCoordinator`
- 2.4 Single-type Manager 与 Block Pool
- 2.5 KV Cache Tensor
- 3. 核心对象与概念
- 3.1 为什么要按 KV Cache Group 组织？
- 4. Prefix Cache：请求如何复用已有计算结果
- 4.1 Prefix Cache lookup 的入口
- 4.2 为什么最后一个 token 必须重新计算？
- 4.3 Block hash 的基本思路
- 4.4 为什么只缓存完整 block？
- 4.5 Cache hit 与 block 引用
- 5. `allocate_slots()`：核心资源分配算法
- 5.1 参数含义
- 5.2 三段式处理逻辑
- 5.3 `num_tokens_need_slot` 与 lookahead
- 5.4 Watermark：为什么不把空闲块全部用光？
- 5.5 `reserved_blocks`：保护 in-flight 请求
- 5.6 为什么 `allocate_slots()` 返回 `None`？
- 6. Block Pool：空闲块、缓存与淘汰
- 6.1 Free Block Queue
- 6.2 Ref Count 与可回收性
- 6.3 LRU 淘汰与 Prefix Cache
- 7. Sliding Window 与不再需要的 KV Blocks
- 7.1 为什么不能按 optimistic progress 立即释放？
- 7.2 Speculative token 回滚
- 8. Hybrid KV Cache：为什么不是一个统一 block 策略

## 附录 A：关键函数入口索引

| 顺序 | 入口/功能函数 | 主要职责 | 源码文件 |
|---:|---|---|---|
| 1 | `KVCacheManager.allocate_slots()` | 对应主流程第 1 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_manager.py` |
| 2 | `KVCacheManager.get_computed_blocks()` | 对应主流程第 2 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_utils.py` |
| 3 | `KVCacheManager.free()` | 对应主流程第 3 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_coordinator.py` |
| 4 | `KVCacheManager.remove_skipped_blocks()` | 对应主流程第 4 阶段，详见第 3/4 节 | `vllm/v1/core/block_pool.py` |
| 5 | `KVCacheManager.reset_prefix_cache()` | 对应主流程第 5 阶段，详见第 3/4 节 | `vllm/v1/core/kv_cache_events.py` |
| 6 | `KVCacheManager.take_events()` | 对应主流程第 6 阶段，详见第 3/4 节 | `vllm/distributed/kv_transfer/` |
| 7 | `BlockPool` | 对应主流程第 7 阶段，详见第 3/4 节 | `vllm/distributed/kv_transfer/` |

## 附录 B：配套 SVG 资源

- `assets/05-kv-cache-manager-architecture.svg`：子系统架构边界图。
- `assets/05-kv-cache-manager-lifecycle.svg`：核心生命周期图。

所有图片均使用相对路径，可直接与本 Markdown 一起部署到 GitHub Pages。
