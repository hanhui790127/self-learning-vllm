# 第 3 章：KV Cache Manager

## 3.1 本章目标

PagedAttention 说明了 KV Cache 可以按 Block 管理。本章进一步研究运行时如何管理这些 Block 的生命周期。

完成本章后，应该能够：
- 解释 KV Cache Manager 的职责；
- 理解 Block Pool、Block Table 和请求映射；
- 描述 Block 分配、追加、释放和复用；
- 理解 Prefix Caching 的基本机制；
- 分析显存压力下的资源管理问题。

## 3.2 KV Cache Manager 的职责

KV Cache Manager 是推理运行时的资源管理部分。它需要协调请求生命周期与 KV Block 生命周期。

主要职责包括：
- 为新请求分配 KV Block；
- 为正在增长的请求追加 Block；
- 维护请求逻辑 Block 与物理 Block 的映射；
- 请求结束或取消时释放 Block；
- 在允许的条件下共享可复用的前缀 Block；
- 配合 Scheduler 判断请求是否能够继续执行。

它管理的是推理运行时中的 KV Cache 资源，不是通用 GPU 显存分配器。

## 3.3 核心数据结构

### Block Pool

维护物理 KV Block 的可用状态，负责分配和回收。

### Block Table

记录一个请求的逻辑 Block 到物理 Block 的映射。

### Request-to-Block Mapping

将请求标识与其占用的 Block 集合关联起来。

概念示意：

```text
Request A
  |
  v
Logical Blocks [0, 1, 2]
  |
  v
Block Table
  |
  +----> Physical Block 8
  +----> Physical Block 3
  +----> Physical Block 12

Block Pool
  +---- Free Blocks
  +---- Allocated Blocks
```

具体实现可能拆分成多种 Manager、Pool 和 Coordinator，不能仅凭类名推断所有职责。

## 3.4 Block 分配流程

```text
New Request
    |
    v
Estimate Required Blocks
    |
    v
Check Available Capacity
    |
    +---- Insufficient -> Wait / Preempt / Reject (policy dependent)
    |
    v
Allocate Physical Blocks
    |
    v
Update Request Block Mapping
    |
    v
Ready for Model Execution
```

实际系统中，Scheduler 会与 KV Cache 管理逻辑协同工作。是否等待、抢占或拒绝请求取决于配置和具体策略。

## 3.5 请求增长与追加 Block

假设 Block Size 为 16：

- 当前请求已经占用 2 个 Block；
- 已有 32 个 Token；
- 新一轮需要写入更多 Token；
- 当前 Block 无法容纳时，需要申请新的 Block。

概念伪代码：

```python
def append_tokens(request, new_tokens, block_size):
    required = request.current_tokens + new_tokens
    required_blocks = (required + block_size - 1) // block_size

    while len(request.blocks) < required_blocks:
        request.blocks.append(allocate_block())
```

这是教学伪代码，真实实现还需处理分配失败、共享 Block、并发安全和请求状态。

## 3.6 Block 释放

请求结束、取消或发生异常时，需要释放其不再使用的 KV Block。

```text
Request Finished
       |
       v
Find Owned / Referenced Blocks
       |
       v
Update Reference State
       |
       v
Return Reclaimable Blocks to Pool
       |
       v
Available for Future Requests
```

如果 Block 被多个请求共享，不能在一个请求结束时直接释放仍被其他请求引用的 Block。

## 3.7 Prefix Caching

不同请求可能拥有相同的 Prompt 前缀。例如：

```text
Request A: [System Prompt][Question A]
Request B: [System Prompt][Question B]
```

如果系统能够识别相同前缀对应的 KV Cache，并且相关条件允许复用，就可以减少重复 Prefill 计算。

概念流程：

1. 对可缓存的前缀块建立识别信息；
2. 新请求到达时查找可复用前缀；
3. 将匹配的 KV Block 映射给新请求；
4. 对后续不同部分继续执行 Prefill；
5. 通过引用关系管理共享 Block 生命周期。

缓存命中依赖模型、位置、KV 内容和实现所要求的条件，不能只根据文本相同就假设一定可以复用。

## 3.8 引用计数与共享生命周期

简化示例：

```python
class Block:
    def __init__(self):
        self.ref_count = 0

def acquire(block):
    block.ref_count += 1

def release(block):
    block.ref_count -= 1
    if block.ref_count == 0:
        return_to_pool(block)
```

真实实现还需要考虑并发访问、异步 GPU 执行、缓存淘汰和异常恢复。上面只是表达共享资源生命周期的教学模型。

## 3.9 显存压力与调度

KV Cache Block 是有限资源。当可用 Block 不足时，Scheduler 和 Cache Manager 需要协同处理。

可能涉及：
- 暂缓接纳新请求；
- 请求等待；
- 对运行中请求进行抢占；
- 释放已完成请求的资源；
- 在支持的场景下复用缓存。

抢占会引入额外成本，例如后续重新计算或状态恢复。策略需要结合请求优先级、上下文长度和延迟目标评估。

## 3.10 与 Linux 内存管理的联系

| Linux 内存管理概念 | KV Cache 管理中的对应思路 |
|---|---|
| 固定大小页框 | 固定大小 KV Block |
| Free List / Page Allocator | KV Block Pool |
| 引用计数 | 共享前缀 Block 生命周期 |
| 页回收 | KV Block 回收 |
| 内存压力 | KV Cache 容量压力 |
| 缓存淘汰 | Prefix Cache 复用空间管理 |

两者管理对象和抽象层次不同。KV Cache Manager 不是简单的“GPU 版 Linux 页分配器”。

## 3.11 源码阅读入口

```text
vllm/v1/core/kv_cache_manager.py
vllm/v1/core/kv_cache_coordinator.py
vllm/v1/core/block_pool.py
vllm/v1/core/sched/scheduler.py
vllm/v1/kv_cache_interface.py
```

建议追踪：
1. KV Cache 初始化；
2. Block Pool 创建；
3. 请求分配 Block；
4. Block Table 更新；
5. Prefix Cache 查找；
6. 请求完成后的释放；
7. 显存压力下的调度处理。

不同版本可能调整目录、类名和职责边界，应以固定 Git Commit 为准。

## 3.12 本章总结

KV Cache Manager 负责管理 KV Block 的资源生命周期，并与 Scheduler 协同保证请求能够获得执行所需的缓存空间。

核心流程是：

**分配 → 映射 → 使用 → 共享（可选）→ 释放 → 复用。**

## 3.13 课后练习

1. KV Cache Manager 与 CUDA 显存分配器有什么区别？
2. Block Pool 和 Block Table 分别解决什么问题？
3. 为什么共享前缀 Block 需要引用关系？
4. 请求取消时需要处理哪些资源？
5. KV Cache 不足时 Scheduler 可能采取哪些策略？
6. 阅读 `block_pool.py`，画出 Block 状态变化图。

## 3.14 延伸阅读

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM Source Repository](https://github.com/vllm-project/vllm)
