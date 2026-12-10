# 专题深入分析二：Executor、GPU Worker 与 Model Runner 的协作机制

> 独立专题深入分析。本文不替代 03–12 对应 LLD，而是解释背景知识、设计动机、运行原理、收益与代价，并给出可复现的源码阅读路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)。未逐行核验的位置只链接文件，不虚构行号。

## 0. 核心问题

为什么要把执行编排、设备/rank 生命周期和模型 batch 执行拆成三层？一次 SchedulerOutput 如何跨越进程、设备与模型层，最终变成可反馈给 Scheduler 的结果？

![概念与实现关系](assets/DD2-01-executor-worker-runner.svg)

## 1. 背景：为什么 Executor、Worker、Model Runner 必须分层

EngineCore/Scheduler 处在控制面：它们知道请求状态、token budget、KV blocks 和本轮调度计划；GPU 执行处在数据面：它需要设备上下文、模型权重、Tensor buffer、stream 和 kernel。若 Scheduler 直接调用具体 GPU API，就会把调度算法与设备/进程拓扑耦合。

Executor 负责执行拓扑与派发；Worker 负责 rank/device 生命周期和硬件环境；Model Runner 负责把调度计划转换成模型 batch 并运行 forward。三层分别回答“在哪里执行”“谁拥有设备”“如何执行这一批 token”。

## 2. Executor：把逻辑执行请求映射到运行拓扑

Executor 抽象屏蔽 UniProc/Multiproc 差异。单进程路径可以直接调用 Worker；多进程路径需要 RPC/消息队列、worker handles、结果收集和异常传播。对 EngineCore 来说，关键接口保持稳定：提交 SchedulerOutput，获得 ModelRunnerOutput 或 Future。

`collective_rpc()` 一类接口处理初始化、KV cache 配置或控制命令的 fan-out；`execute_model()` 处理每轮执行。区分控制类 RPC 与每 step 执行消息，有助于理解初始化慢和 steady-state 延迟的不同来源。

## 3. Worker：rank 与 device 的绑定实体

Worker 是一个具体执行 rank 的运行时对象。它持有 vllm_config、model/cache/parallel/device 等配置，建立 device context、通信 group、模型实例和 runner。WorkerWrapperBase 则让 Executor 可以统一构造/调用 worker，尤其适合多进程场景。

Worker 生命周期包含 init device、load model、显存 profiling、KV cache 初始化、warmup/graph capture、execute_model 和 shutdown。模型权重通常先加载，KV cache 容量随后根据剩余显存确定；这个先后关系是容量规划的关键。

## 4. Model Runner：把 SchedulerOutput 变成 Tensor 批次

Model Runner 持有跨 step 的 RequestState、InputBatch、InputBuffers 和 BlockTables。收到 SchedulerOutput 后，先同步结束请求、释放状态，再 add/update 请求；随后按 request index gather 当前 batch，准备 input_ids/positions/query_start_loc/seq_lens，更新 block table 与 slot mapping，构造 attention metadata。

Model Runner 的输出不是 HTTP 文本，而是 ModelRunnerOutput/IntermediateTensors/AsyncOutput 等执行层对象。EngineCore/Scheduler 使用这些结果推进请求状态，OutputProcessor/Serving 再负责用户可见输出。

## 5. 一次 step 的完整跨层链路

1. Scheduler.schedule 生成 SchedulerOutput；2. EngineCore 调用 Executor.execute_model；3. Executor 根据执行模式调用本地 Worker 或向 worker process 派发 RPC；4. Worker.execute_model 将 SchedulerOutput 交给 GPUModelRunner；5. Runner 更新 RequestState/InputBatch；6. prepare_inputs 与 prepare_attn 构造设备输入；7. ModelState hook 与 model.forward 执行；8. 最终 PP rank 计算 logits/sample，非最后 rank 传递 IntermediateTensors；9. Worker/Executor 聚合结果；10. EngineCore 调用 Scheduler.update_from_output。

注意这个链路包含同步调用、消息派发、GPU 异步执行和 Future 完成，不能把它压成一个连续 Python 函数栈。

## 6. Pipeline Parallel 与 batch queue

PP 把模型层切成多个 stage。一个 batch 的激活从前一 stage 发送到下一 stage；多个 microbatch/batch 可在不同 stage 重叠，减少设备空闲。Batch queue 控制在途 batch 数量和调度/执行解耦，`max_concurrent_batches` 是在途并发约束，不等于 batch size。

流水线收益来自 stage overlap，代价是 pipeline bubble、跨 stage 通信、激活 buffer 占用和更复杂的完成顺序。`deferred_step` 等机制意味着 EngineCore 可能要延迟处理某些 step 的状态反馈。

## 7. Future、CUDA Stream 与真正完成时点

Future 描述 Python/Executor 侧任务完成；CUDA stream 描述设备命令顺序；CUDA event 可表达设备时间点/依赖。三者不是同一对象。worker 方法可能已经返回 Future，但 GPU kernel 仍在 stream 中排队；反之某些路径可能在读取结果时触发同步。

诊断时把时间分成 dispatch、worker queue、host preparation、kernel execution、device synchronization、result collect。否则会把 CPU 等待误判为 GPU 慢，或把 GPU 异步排队误判为任务已完成。

## 8. Sampling、Structured Output 与 Speculative Decode

Model forward 得到 hidden states/logits，sampling 可能在独立阶段完成。Structured output 需要 grammar/bitmask 等约束；speculative decoding 需要 draft proposal、target verification 和 accepted/rejected token 处理。某些执行配置会让 execute_model 与 sample_tokens 不是一个固定的单次调用。

这影响 Executor/Worker 的接口：不能假定每个 execute_model 必然返回最终用户 token；必须检查 ModelRunnerOutput 的字段、是否含中间结果、是否需要下一阶段采样。

## 9. 异常、故障传播与 shutdown

多进程 Executor 需要处理 worker process exit、RPC timeout、消息队列关闭、Future exception 和部分 rank 失败。一个 rank 失败可能让 collective 无法完成，不能只在本地 worker 捕获异常后继续运行。shutdown 需要停止新工作、处理/取消在途任务、关闭 IPC、销毁 process group 和释放设备资源。

排查 hang 时先确认是 EngineCore 等 Future、worker queue、CUDA synchronize、NCCL collective 还是 PP stage 等待；这些等待点的恢复策略不同。

## 10. 性能拆分与实验

对比 UniProc/Multiproc 的 dispatch overhead；改变 TP/PP 配置观察 worker RPC 和 collective；改变 `max_concurrent_batches` 观察 pipeline overlap、queue depth 与显存；记录 prepare_inputs/prepare_attn CPU 时间、GPU kernel 时间、Future wait 和 result aggregation。对慢请求按 request ID + step ID + rank 关联 trace。

## 11. 源码阅读与实验路线

建议按 `EngineCore.step()` → `Executor.execute_model()` → `WorkerWrapperBase` → `GPUWorker.execute_model()` → `GPUModelRunner.execute_model()` → `prepare_inputs()` → `prepare_attn()` → `model.forward()` → output aggregation 阅读。随后比较 UniProc/Multiproc 和 PP on/off 分支。

## 12. 重点源码入口

vllm/v1/engine/core.py|vllm/v1/executor/abstract.py|vllm/v1/executor/uniproc_executor.py|vllm/v1/executor/multiproc_executor.py|vllm/v1/worker/worker_base.py|vllm/v1/worker/gpu_worker.py|vllm/v1/worker/gpu_model_runner.py

## 结语：如何把原理映射回代码

阅读时沿着“问题 → 抽象对象 → 入口 API → 状态变更 → 执行/数据路径 → 完成与回收”追踪。不要只停留在类图或概念图；至少要在本地源码确认每个函数的调用者、参数和 side effect。

![端到端执行路径](assets/DD2-02-step-collaboration.svg)

## 源码入口

- [vllm/v1/engine/core.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/engine/core.py)
- [vllm/v1/executor/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py)
- [vllm/v1/executor/uniproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/uniproc_executor.py)
- [vllm/v1/executor/multiproc_executor.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)
- [vllm/v1/worker/worker_base.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/worker_base.py)
- [vllm/v1/worker/gpu_worker.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)
- [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)

## 13. 用 TP=2、PP=2 建立一个执行拓扑例子

假设一个 EngineCore 管理 TP=2、PP=2 的模型执行拓扑。概念上，模型被切成两个 pipeline stages，每个 stage 又由两个 tensor-parallel ranks 协作。一个模型副本因此需要 2 × 2 个 worker rank。实际 process 数量还受 executor backend、DP size 和部署启动方式影响，不能仅凭这组数字推断所有机器上的进程布局。

一次 batch 的逻辑路径为：

1. EngineCore 产生一个 SchedulerOutput。
2. Executor 将执行消息派发到该 EngineCore 管理的 worker ranks。
3. PP stage 0 的两个 TP ranks 执行各自的层分片，并在层内需要的位置进行 TP collective。
4. stage 0 形成 IntermediateTensors，按 PP transport 交给 stage 1。
5. stage 1 的两个 TP ranks 继续执行剩余层；最后 stage 形成 logits/sample 输出。
6. Executor 汇总最后 stage 的结果，EngineCore 再将结果交给 Scheduler 更新请求状态。

关键点：TP collective 是同一层分片间的协作；PP send/recv 是不同层区间之间的激活传递。两者通信的张量、频率和同步语义不同。

## 14. 一个 step 的时间线：Future 与 GPU Stream

```text
EngineCore CPU       Executor/Worker CPU          GPU stream
     |                       |                         |
     | execute_model()       |                         |
     |---------------------->| dispatch worker        |
     | Future returned       | prepare batch          |
     |<----------------------|                         |
     |                       | launch kernels -------->| queued
     | can do other work     |                         | execute
     | wait(Future)          | collect result          | complete
     |<----------------------|<------------------------|
     | update Scheduler      |                         |
```

这是一张语义时间线，不代表每条路径严格只有一个 Future 或一个 stream。它说明 CPU Future 与 GPU 完成时点必须分开记录。若 Future 由 worker RPC 结果驱动，Future 完成可能意味着 worker 方法已经返回；worker 方法是否同步设备，需要继续读 Worker/ModelRunner 代码。

## 15. 为什么 Model Runner 需要持久 RequestState

SchedulerOutput 每轮只描述“本轮要做什么”，而模型执行需要知道请求跨 step 的历史：prompt token、output token、已计算位置、draft token、block table 和 request index。若每轮都从 SchedulerOutput 重建所有历史，会产生大量重复传输和状态重建成本。因此 Runner 维护 RequestState，并用 request ID 映射到内部 index。

这也引入了 index 生命周期问题：请求完成时必须释放旧 index，再接纳新请求；否则新请求可能复用旧 index，而某些 GPU buffer/metadata 仍残留旧请求状态。HLD 中强调的 finish/free 先于 add/update，正是这个问题的解决方式。

## 16. PP Batch Queue 的收益与代价

Batch queue 允许多个 batch 在不同 pipeline stages 中重叠，减少某些 stage 等待上游的空闲时间。若 stage 数为 P，microbatch 数太少时 pipeline bubble 较大；增加在途 batch 可改善利用率，但会增加激活 buffer、请求状态和调度记账的复杂度。

需要一起观察：

- queue depth 与 `max_concurrent_batches`；
- 各 stage 的执行时间差（慢 stage 决定整体节奏）；
- 中间激活 buffer 占用；
- deferred step 的等待时间；
- 最后 stage 结果回传与 Scheduler 更新的滞后。

## 17. 故障注入思路

1. Worker 初始化失败：确认 Executor 是否能回收已启动的其他 worker。
2. 一个 worker process 异常退出：确认 EngineCore 收到的 Future/RPC 异常，以及其他 rank 是否被终止。
3. PP 中间 stage 超时：确认上游/下游队列是否背压，EngineCore 是否继续提交新 batch。
4. CUDA 执行错误：区分 host 侧异常与 device asynchronous error，检查错误在哪个 synchronize/结果读取点暴露。
5. shutdown 时仍有在途 batch：确认系统是 drain、cancel 还是强制终止，并检查资源是否泄漏。

固定分支源码：[`executor/abstract.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/abstract.py)、[`executor/multiproc_executor.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/executor/multiproc_executor.py)、[`worker/gpu_worker.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_worker.py)。
