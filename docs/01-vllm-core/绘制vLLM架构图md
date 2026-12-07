
好的，开始第二阶段
第二阶段：LLD 详细设计
从这一阶段开始，我们不再只介绍 vLLM 有哪些模块，而是沿着真实源码分析：

谁创建谁？

谁调用谁？

数据结构如何传递？

请求状态如何变化？

多进程之间如何通信？

GPU Worker 最终如何执行模型？

仍然以你的仓库 hanhui790127/vllm 为基准，以 V1 推理架构为主线。

LLD 01：vLLM V1 系统总体架构——源码级设计
1.1 本章目标
首先建立一条完整的源码主线：

用户请求
   ↓
API Server
   ↓
AsyncLLM / Engine Client
   ↓
EngineCore
   ↓
Scheduler
   ↓
SchedulerOutput
   ↓
Executor
   ↓
GPU Worker
   ↓
GPU Model Runner
   ↓
Model Forward
   ↓
Attention / KV Cache / Sampling
   ↓
ModelRunnerOutput
   ↓
Engine Core
   ↓
Output Processor
   ↓
客户端
这条链路是逻辑上的端到端处理路径。部分步骤跨越进程边界，部分步骤由接口间接组织，并不意味着所有模块都通过普通 Python 函数直接调用。

1.2 核心源码文件
层次

核心文件

要解决的问题

API

vllm/entrypoints/

如何接收请求

Async Engine

vllm/v1/engine/async_llm.py

如何异步提交和消费请求

Engine Core

vllm/v1/engine/core.py

谁负责驱动推理循环

Input Processor

vllm/v1/engine/input_processor.py

如何构造内部请求

Scheduler

vllm/v1/core/sched/scheduler.py

如何生成执行计划

KV Cache

vllm/v1/core/kv_cache_manager.py

如何管理缓存资源

Executor

vllm/v1/executor/

如何分发执行任务

Worker

vllm/v1/worker/gpu_worker.py

如何组织 GPU 执行

Model Runner

vllm/v1/worker/gpu/model_runner.py

如何执行模型

1.3 先明确一个关键架构事实：vLLM 有两种使用入口
官方架构文档明确区分了离线 Python API 和在线服务入口。LLM 类主要用于离线批量推理；在线服务则通过 API Server 接入。两者最终可以复用底层推理引擎，但入口层并不相同。

GitHub

V1 推理引擎
在线服务入口
离线推理入口
Engine Client
EngineCore
Scheduler
Executor
GPU Worker
OpenAI Compatible APIServer
AsyncLLM
LLM
同步调用接口
调用方
这一区分很重要：后续分析 HTTP 请求时，不能把 LLM.generate() 当成 API Server 的入口；分析离线推理时，也不应该强行经过 HTTP 路由。

1.4 核心对象与职责边界
对象

主要职责

不负责什么

AsyncLLM

异步引擎客户端、请求输入输出协调

不直接执行 GPU Kernel

InputProcessor

将输入转换成 Engine 可接收的请求

不负责 GPU 调度

EngineCore

驱动核心推理循环

不直接实现 Attention 算子

Scheduler

决定每轮执行计划

不负责实际矩阵运算

Executor

管理执行端并下发任务

不决定请求优先级

GPUModelRunner

准备并执行模型前向计算

不负责 HTTP 协议

这里有一个特别容易混淆的地方：AsyncLLM 是面向上层的异步封装，而 EngineCore 才是内部推理循环的核心。不能因为二者都位于 vllm/v1/engine/，就把它们当成同一层。

1.5 EngineCore 初始化：系统是如何组装起来的？
先看你的 Fork：

打开 vllm/v1/engine/core.py

核心对象：

class EngineCore:
    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        collect_stats: bool,
        executor_fail_callback=None,
        include_finished_set: bool = False,
    ):

这个构造函数揭示了 EngineCore 的核心设计：它通过配置对象和 Executor 类型，把执行端、KV Cache 和 Scheduler 组装起来。

GitHub

1.5.1 初始化顺序
根据当前 Fork 的 EngineCore.__init__，可以提炼出以下初始化关系：

EngineCore.__init__
保存 VllmConfig
初始化 Model Executor
注册 Executor 故障回调
初始化 KV Cache
创建StructuredOutputManager
获取 Scheduler Class
解析 KV Cache Block Size
创建 Scheduler
Engine Core 初始化完成
重点代码关系：

初始化步骤

对应代码/成员

设计意义

配置注入

vllm_config

统一管理模型、缓存、调度和并行配置

执行器创建

executor_class(vllm_config)

建立执行端

故障回调

register_failure_callback()

接收执行器故障通知

KV Cache 初始化

_initialize_kv_caches()

初始化执行侧缓存资源并获取缓存配置

调度器选择

get_scheduler_cls()

根据配置确定 Scheduler 实现

Scheduler 创建

Scheduler(...)

建立请求调度系统

这里有一个值得注意的设计：

EngineCore 通过 executor_class 注入执行器，而不是在调度逻辑里写死某一种 Executor。

这是一种依赖抽象的设计方式。EngineCore 关心的是执行器提供什么能力，而不是必须知道底层具体采用哪一种执行方式。

另外，初始化顺序并不是简单地先创建 Scheduler 再创建 GPU 资源。当前代码先建立 Model Executor，并初始化 KV Cache，然后才创建 Scheduler。

GitHub

1.5.2 为什么先初始化 Executor？
从系统角度理解：

Executor 负责组织执行端。

Worker 负责设备初始化、模型加载和缓存资源准备。

EngineCore 需要知道执行端可用的 KV Cache 配置。

Scheduler 需要依据 KV Cache 容量和 Block 配置决定调度行为。

因此 Scheduler 的创建依赖前面获得的 KV Cache 配置。

这也是为什么研究 vLLM 时，不能只看 scheduler.py，还必须向上追踪 EngineCore 的初始化过程。

1.6 EngineCore.step()：整个推理引擎的核心循环
这是本章最重要的源码。

打开 Fork 中的 core.py

当前代码中的核心函数：

def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
    if not self.scheduler.has_requests():
        return {}, False

    scheduler_output = self.scheduler.schedule(
        self._should_throttle_prefills()
    )

    if scheduler_output.total_num_scheduled_tokens > 0:
        self.num_executed_steps += 1

        future = self.model_executor.execute_model(
            scheduler_output,
            non_block=True,
        )

        grammar_output = self.scheduler.get_grammar_bitmask(
            scheduler_output
        )

        with self.log_error_detail(scheduler_output):
            model_output = self._wait_for_output(future)

        if model_output is None:
            model_output = self.model_executor.sample_tokens(
                grammar_output
            )

        self._process_aborts_queue()

        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output,
            model_output,
        )

        return (

以上是突出核心控制关系的简化代码，省略了统计信息、权重版本和其他辅助处理。函数的真实实现可以在 Fork 的 core.py 中查看。

GitHub

1.6.1 将 step 拆成六个阶段
EngineCore.step() 执行流程
检查请求

scheduler.has_requests()

判断当前是否存在需要调度或清理的请求。

生成调度计划

scheduler.schedule(...)

根据请求状态、Token 预算和 KV Cache 资源生成 SchedulerOutput。

执行模型

model_executor.execute_model(...)

将调度计划交给 Executor，返回 Future。non_block=True 表示这里采用非阻塞提交方式。

获取模型输出

_wait_for_output(future)

等待执行结果，并在等待过程中允许处理输入。

更新请求状态

scheduler.update_from_output(...)

把执行结果反馈给 Scheduler，更新请求进度和完成状态。

返回 Engine 输出

返回 EngineCoreOutputs 和本轮是否执行模型的标志。

这里最重要的不是每个函数的名字，而是下面这个关系：

Scheduler.schedule()
        |
        | SchedulerOutput
        v
Executor.execute_model()
        |
        | Future
        v
ModelRunnerOutput
        |
        v
Scheduler.update_from_output()
        |
        v
EngineCoreOutputs
这就是理解 vLLM V1 的核心执行闭环。

1.6.2 为什么 execute_model 返回 Future？
这涉及推理引擎的并发设计。

假设模型执行需要 30ms。

如果 EngineCore 在提交任务时必须同步等待 GPU 完成，那么这段时间里就可能无法及时处理其他控制事件或输入。

现在代码采用：

future = self.model_executor.execute_model(
    scheduler_output,
    non_block=True,
)

它把执行任务提交给执行端，并通过 Future 表示尚未完成的计算结果。

随后：

model_output = self._wait_for_output(future)

等待结果时，EngineCore 可以通过 _handle_inputs_while_waiting() 处理输入。

注意：这并不意味着 GPU 计算和 Python 代码完全并行执行，也不意味着任何等待过程都不会阻塞。它的意义是把任务提交与结果获取分开，为异步处理和批次流水化提供基础。

1.6.3 当前代码还存在 Batch Queue 执行路径
除了上面的 step()，你的 Fork 中还有：

def step_with_batch_queue(self):
    ...

它实现了另一种批次执行组织方式。

大致过程：

step_with_batch_queue
Batch Queue 有空位？
Scheduler.schedule
Executor.execute_model
Future 放入 Batch Queue
队列已满或不能继续调度？
继续安排下一批
取出最早提交的 Batch
等待模型输出
Scheduler.update_from_output
返回结果
是
否
是
它的关键价值是：在前一个 Batch 的模型执行尚未完成时，允许继续安排后续 Batch。

这涉及调度流水线和执行流水线的重叠。

因此，后面分析 EngineCore 时，不能只研究 step()，还要研究：

step_with_batch_queue()

batch_queue

deferred_step

post_step()

这些部分与执行重叠、采样时机和流水线调度有关。

GitHub

1.7 请求进入 EngineCore：从 AsyncLLM 开始
现在向上追踪请求是如何到达 EngineCore 的。

打开 Fork 中的 async_llm.py

这里的关键类是：

class AsyncLLM(EngineClient):
    """An asynchronous wrapper for the vLLM engine."""

AsyncLLM 是异步引擎客户端封装。其 generate() 方法的文档说明了主要流程：

为请求创建 AsyncStream。

处理输入。

将请求加入 Detokenizer。

将请求提交给 EngineCore。

由后台 Output Handler 接收结果，再送到对应请求的 AsyncStream。

GitHub
+1

1.7.1 generate() 的核心逻辑
async def generate(
    self,
    prompt,
    sampling_params,
    request_id,
    ...
):
    q = await self.add_request(
        request_id,
        prompt,
        sampling_params,
        ...
    )

    finished = False

    while not finished:
        out = q.get_nowait() or await q.get()

        finished = out.finished

        if out is not STREAM_FINISHED:
            yield out

这是突出主流程的简化版本。

注意：这里的 generate() 返回的是异步生成器，而不是一次性返回完整文本。

调用方可以持续获取：

async for output in engine.generate(...):
    print(output)

1.7.2 AsyncLLM 与 EngineCore 的职责关系
API Server
AsyncLLM.generate()
AsyncLLM.add_request()
InputProcessor
Engine Client
EngineCore
Background Output Handler
Request AsyncStream
API Consumer
需要强调：这张图展示的是整体职责关系。请求传输是否跨进程、采用何种 IPC，以及具体消息格式，需要结合当前部署模式和 Engine Client 实现继续确认。

1.8 InputProcessor：请求转换成 EngineCoreRequest
打开 Fork 中的 input_processor.py

关键类：

class InputProcessor:
    def __init__(
        self,
        vllm_config: VllmConfig,
        renderer: BaseRenderer | None = None,
        *,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
    ):
        ...

当前实现中，InputProcessor 保存了模型、缓存、调度、LoRA、结构化输出等配置，并通过 Renderer 处理输入。

GitHub

它还区分普通文本和多模态输入：

async def process_inputs_async(
    self,
    request_id,
    prompt,
    *args,
    **kwargs,
):
    if _has_multimodal_data(prompt):
        fn = self._process_mm_inputs_async
    else:
        fn = self._process_text_inputs_async

    return await fn(request_id, prompt, *args, **kwargs)

也就是说：

普通文本请求使用文本输入处理执行器。

多模态请求使用多模态输入处理执行器。

这有利于避免耗时的输入预处理直接占用 AsyncIO 事件循环。

处理完成后，结果会被转换为 Engine Core 可使用的请求表示。

1.9 EngineCore 的核心数据契约
现在把本章涉及的几个关键数据对象串起来。

数据对象

所属模块

作用

EngineCoreRequest

vllm/v1/engine/

EngineCore 接收的请求表示

Request

vllm/v1/request.py

Scheduler 内部维护的请求对象

SchedulerOutput

vllm/v1/core/sched/ 相关定义

本轮调度计划

ModelRunnerOutput

vllm/v1/outputs.py

模型执行结果

EngineCoreOutputs

vllm/v1/engine/

EngineCore 向上层返回的结果

可以把它们理解为：

EngineCoreRequest
Request
SchedulerOutput
ModelRunnerOutput
EngineCoreOutputs
请求接纳
调度
执行模型
更新请求状态
生成引擎输出
这里有两个非常重要的理解点：

第一，Request 和 EngineCoreRequest 不是同一个对象。

前者是调度过程中维护状态的请求对象，后者是 EngineCore 接收请求时使用的输入表示。

第二，SchedulerOutput 不是模型计算结果。

它描述的是“本轮应该执行什么”，而 ModelRunnerOutput 才是模型执行之后返回的结果。

具体字段和构造过程应在第 04、05、06、08 章分别展开。

1.10 EngineCore 请求状态与执行闭环
从请求生命周期看，可以抽象为：

Received
Waiting
Running
Finished
请求被接纳
Scheduler 选中
本轮执行后仍未完成
达到停止条件
请求取消
抢占/重新调度
这张图是概念状态图，不是对 RequestStatus 所有枚举值的完整复刻。真实状态和转换条件要以 vllm/v1/request.py、Scheduler 的实现为准。

尤其需要区分：

请求进入 Waiting。

请求被调度到 Running。

本轮计算完成。

请求整体 Finished。

一次模型执行结束，不代表请求一定已经生成结束。

对于普通自回归生成，请求可能需要经历多轮调度与模型执行。

1.11 本章关键源码阅读顺序
建议在 OpenGrok 中按以下顺序阅读：

LLD 01 源码阅读路线
建议按顺序逐个打开文件，先看类定义和关键函数，再跟踪调用关系。

vllm/v1/engine/async_llm.py

重点：AsyncLLM、generate()、add_request()、后台 Output Handler。

vllm/v1/engine/input_processor.py

重点：InputProcessor、process_inputs_async()、process_inputs()。

vllm/v1/engine/core.py

重点：EngineCore.__init__()、add_request()、step()、step_with_batch_queue()。

vllm/v1/core/sched/scheduler.py

重点：Scheduler、schedule()、update_from_output()。

vllm/v1/executor/

重点：Executor 抽象、execute_model() 的具体实现。

vllm/v1/worker/gpu/model_runner.py

重点：GPUModelRunner、模型执行入口、输入准备和输出生成。

vllm/v1/outputs.py 和 vllm/v1/request.py

重点：数据结构、请求状态和模块间契约。

1.12 没有 GPU，如何验证本章内容？
你可以先做三个纯源码验证，不需要真正启动 GPU 推理。

实验一：画出 EngineCore 对象关系

在 OpenGrok 中搜索：

class EngineCore
class AsyncLLM
class InputProcessor
class Scheduler
整理它们的构造函数参数、成员变量和依赖关系。

实验二：分析 step() 的执行闭环

搜索：

def step(
scheduler.schedule(
execute_model(
update_from_output(
重点记录：

谁产生 SchedulerOutput？

谁消费 SchedulerOutput？

谁产生 ModelRunnerOutput？

谁调用 update_from_output()？

实验三：检查请求数据结构

查看：

vllm/v1/request.py
vllm/v1/outputs.py
分别记录 Request、SchedulerOutput、ModelRunnerOutput 的字段，尝试画出它们之间的数据流。

01 章学习成果检查
完成本章后，你应该能够回答：

为什么 AsyncLLM 和 EngineCore 需要分离？

为什么 Scheduler 不直接调用 GPU Kernel？

EngineCore 为什么先初始化 Executor 和 KV Cache，再创建 Scheduler？

SchedulerOutput 和 ModelRunnerOutput 有什么区别？

为什么 execute_model() 可以返回 Future？

step() 和 step_with_batch_queue() 的区别是什么？

一次模型执行完成，为什么请求可能仍然处于 Running 状态？

下一章：LLD 02——多进程与部署架构。 我们将深入 EngineCoreProc、MultiprocExecutor、ZMQ/IPC、Worker 启动流程和进程间数据传输，重点从 Linux 进程、线程、IPC 和故障处理的角度理解 vLLM。

请直接完成2-10章，不用分章停顿下来
LLD 02–10：vLLM V1 核心子系统源码详细设计
下面连续完成第 02–10 章，不再每章停下来等待确认。

统一分析基准：

仓库：hanhui790127/vllm

分支：main

架构：vLLM V1

重点：源码对象、调用关系、数据结构、执行流程、状态变化、并发与性能。

环境：优先考虑 Windows 11 + Ubuntu WSL、CPU-only 的源码阅读和验证方式。

先说明一个准确性边界：下面会给出源码文件和需要追踪的核心函数，但不同提交、执行后端和部署模式可能改变具体调用分支。没有逐项核验的函数关系不会冒充成已确认的直接调用关系。

02. 多进程与部署架构——LLD
2.1 本章要解决的问题
vLLM 为什么需要多个进程？这些进程之间如何传递请求、执行任务和返回结果？Worker 崩溃后，Engine Core 如何感知？

从 Linux 系统角度，可以把这一章看成一个典型的多进程计算系统：

主控制进程负责管理推理任务。

Worker 进程负责设备初始化和模型计算。

进程间通过 IPC 传递控制消息和执行结果。

GPU 之间通过分布式通信进行计算协同。

父子进程通过生命周期监控和故障处理保持系统可控。

2.2 进程模型
vLLM 官方架构文档给出的典型关系是：

每个 DP Rank 对应一个 Engine Core Process。

GPU Worker 通常按 GPU Rank 创建。

TP 和 PP 决定一个 Engine Core 所属的 Worker 数量。

DP Coordinator 在需要跨 DP Rank 协调时使用。

例如 TP=2、PP=1、DP=2：

Architecture Overview - vLLM
DP Rank 1
DP Rank 0
Engine Core 1
Worker 2
Worker 3
Engine Core 0
Worker 0
Worker 1
API Server
TP Collective
TP Collective
API / Engine IPC
API / Engine IPC
这是说明性部署图。实际 API Server 数量、DP Coordinator 以及 Engine Core 的部署方式还受启动参数和部署模式影响。官方文档对进程数量和职责有更完整的说明。

GitHub

2.3 关键源码
文件

主要职责

vllm/v1/executor/multiproc_executor.py

多进程 Executor 的主体

vllm/v1/engine/core.py

Engine Core 与进程内核心循环

vllm/v1/engine/utils.py

Engine IPC 地址、握手等辅助逻辑

vllm/v1/engine/core_client.py

Engine Client 抽象及通信客户端

vllm/v1/worker/worker_base.py

Worker 包装与 RPC 接口

vllm/v1/worker/gpu_worker.py

GPU Worker 实现

vllm/distributed/device_communicators/shm_broadcast.py

共享内存消息队列等通信设施

源码入口：

Multiproc Executor

Engine Core

Worker Base

2.4 MultiprocExecutor 的对象关系
当前实现中的关键类包括：

MultiprocExecutor

WorkerProc

WorkerProcHandle

UnreadyWorkerProcHandle

FutureWrapper

其中 MultiprocExecutor 负责创建和管理 Worker 进程；WorkerProc 是 Worker 进程侧的运行主体；FutureWrapper 则将异步获取 Worker 响应的过程包装成 Future 接口。

GitHub

Executor
+execute_model()
+shutdown()
MultiprocExecutor
+_init_executor()
+make_worker_process()
+wait_for_ready()
+shutdown()
WorkerProc
+worker_main()
+worker_busy_loop()
+_execute_worker_rpc()
+handle_output()
WorkerProcHandle
+process
+response_queue
+death_pipe
FutureWrapper
+result()
+poll()
+_wait_for_response()
注意：这是职责关系图，不是 Python 继承关系的完整 UML。WorkerProc 与 WorkerProcHandle 的具体字段以当前文件定义为准。

2.5 Worker 进程创建过程
multiproc_executor.py 中的 make_worker_process() 是重要入口。

核心过程：

获取 multiprocessing context。

创建 Ready Pipe。

创建 Death Pipe。

整理 Worker 配置、Rank、初始化地址和共享内存句柄。

构造子进程。

启动 WorkerProc.worker_main()。

父进程等待 Worker Ready 消息。

Ready Pipe
Worker Process
multiprocessing
Engine/Executor Process
Ready Pipe
Worker Process
multiprocessing
Engine/Executor Process
make_worker_process()
创建 Ready/Death Pipe
context.Process()
启动 worker_main()
初始化 Worker
发送 READY
返回 Worker 就绪信息
wait_for_ready()
源码中还存在父进程退出监控：Worker 通过 Death Pipe 感知父进程关闭，并清理消息队列。

GitHub

2.6 RPC 执行过程
Worker 的主要循环可以抽象为：

worker_busy_loop()
    |
    v
rpc_broadcast_mq.dequeue()
    |
    v
_execute_worker_rpc()
    |
    v
调用 Worker 方法
    |
    v
handle_output()
    |
    v
返回 Worker Response
RPC 请求通常包含：

方法名或可调用对象。

位置参数。

关键字参数。

输出 Rank 等路由信息。

Worker 收到消息后，根据方法名找到 Worker 对应方法，再执行调用并返回结果。

这里有一个重要细节：Worker 并不是每收到一个 SchedulerOutput 就必然通过普通 Python multiprocessing.Queue 传递完整张量。实现中使用了共享内存消息队列、IPC 句柄等机制；特定张量数据还可能通过 Tensor IPC 机制传递。

2.7 通信机制拆解
通信机制

通信双方

用途

Pipe

父进程与 Worker

Ready、Death 等生命周期消息

Shared Memory Message Queue

Executor 与 Worker

RPC 广播及响应消息

ZMQ

API/Engine 进程之间的部分通信路径

请求、输出、控制消息

Tensor IPC

跨进程 Tensor 传递

避免不必要的数据复制

NCCL

GPU Worker 之间

Collective 通信

CUDA Stream

同一设备上的计算任务

GPU 异步执行和同步

不要把这几种通信机制混为一谈。 例如，ZMQ 不是 GPU Collective，NCCL 也不是 API Server 和 Engine Core 之间的 HTTP 消息协议。

2.8 FutureWrapper 与响应收集
FutureWrapper 的设计值得关注。

它维护 Future 队列，并通过 get_response() 获取响应，通过 aggregate() 聚合响应。

其 result() 逻辑会按照队列顺序处理尚未完成的响应；poll() 则支持检查响应是否已经就绪。

GitHub

提交 Worker RPC
创建 FutureWrapper
Worker 返回响应
检查 response_ready
get_response()
aggregate()
Future.set_result()
调用方获取结果
2.9 故障处理
重点阅读：

Worker 进程退出检测。

Death Pipe。

Watchdog。

RPC 异常序列化。

Executor Failure Callback。

Engine Core 故障处理。

Linux 工程师可以从以下角度理解：

Linux 系统概念

vLLM 对应设计

fork/spawn

Worker 进程创建方式

pipe

Ready/Death 通知

shared memory

消息队列和数据共享

watchdog

Worker 健康监控

process supervision

Executor 进程管理

RPC

Worker 方法调用

exception propagation

Worker 异常返回父进程

2.10 CPU-only 实验
在 WSL 中可以做：

cd ~/vllm
grep -nE "def make_worker_process|def worker_main|def worker_busy_loop|def _execute_worker_rpc|class FutureWrapper" \
    vllm/v1/executor/multiproc_executor.py

然后查看 multiprocessing 相关 API：

grep -nE "Pipe|Process|death_pipe|ready_pipe|MessageQueue|FutureWrapper" \
    vllm/v1/executor/multiproc_executor.py

不需要 GPU 就能理解进程创建、通信和生命周期设计。

2.11 本章小结
本章最值得掌握的是：

MultiprocExecutor 如何创建 Worker。

Ready Pipe 和 Death Pipe 如何管理进程生命周期。

WorkerProc 如何接收并执行 RPC。

FutureWrapper 如何抽象异步结果。

共享内存、ZMQ、Tensor IPC 和 NCCL 的职责区别。

03. HTTP API 与输入处理——LLD
3.1 请求处理架构
输入处理可以看作一个编译流水线：

HTTP JSON
   ↓
API Schema
   ↓
参数校验
   ↓
Chat Template / Renderer
   ↓
Tokenizer
   ↓
多模态处理（如果需要）
   ↓
EngineCoreRequest
在线 API 的入口重点关注：

vllm/entrypoints/openai/

vllm/entrypoints/launcher/

vllm/v1/engine/async_llm.py

vllm/v1/engine/input_processor.py

3.2 OpenAI API Handler
以 Chat Completion 为例：

POST /v1/chat/completions
API Handler
解析ChatCompletionRequest
校验模型和参数
Chat Template
生成内部 Prompt
AsyncLLM.generate()
Streaming / Non-streaming
HTTP Response
关键点：

API Handler 负责协议层工作。

请求对象包含 messages、temperature、top_p、max_tokens 等参数。

Chat Template 将消息转换为模型输入格式。

Renderer 负责适配模型输入规范。

AsyncLLM 将处理结果送往 Engine。

3.3 输入处理对象
主要研究对象：

对象

作用

InputProcessor

输入转换入口

BaseRenderer

渲染接口

EngineCoreRequest

Engine Core 请求数据结构

SamplingParams

采样参数

PoolingParams

Pooling 类型任务参数

MultiModalRegistry

多模态输入处理注册与分发

核心文件：

input_processor.py

async_llm.py

vllm/inputs/

vllm/renderers/

3.4 InputProcessor 内部流程
文本输入和多模态输入有不同的处理路径。

process_inputs_async()
输入是否包含多模态数据？
文本输入处理
多模态输入处理
Renderer
Tokenizer
多模态数据预处理
构造 EngineCoreRequest
返回 Engine 输入
否
是
这里要注意：多模态请求并不意味着所有数据都必须转成普通 Token ID。图片、音频等输入可能包含额外的 Tensor、元数据和位置映射信息。

3.5 Sampling 参数传递
常见参数：

参数

含义

后续影响

temperature

采样温度

Logits 变换

top_p

核采样阈值

Token 候选过滤

top_k

候选 Token 数量

Token 候选过滤

max_tokens

最大生成 Token 数

请求终止条件

stop

停止字符串

输出处理和停止判断

seed

随机种子

随机采样行为

repetition_penalty

重复惩罚

Logits Processor

参数在上层经过校验和规范化，再由内部采样执行路径消费。不要认为 API Handler 自己完成了采样。

3.6 流式输出
流式输出是 API Server 和 Engine Output Handler 之间的重要连接。

Output Handler
Engine
AsyncLLM
API Handler
Client
Output Handler
Engine
AsyncLLM
API Handler
Client
持续产生，直到请求结束
HTTP Request
generate()
Add Request
多轮推理
Engine Output
AsyncStream
yield output
SSE Chunk
3.7 异常处理
需要研究的异常类型：

请求格式不合法。

Tokenizer 异常。

Prompt 超过模型长度限制。

多模态预处理失败。

Engine 已关闭。

请求被取消。

输出流中断。

特别是客户端断开连接时，API 层需要将取消操作传递给 Engine，而不是只停止 HTTP 输出。

3.8 CPU-only 实验
可以构造一个不启动 GPU 的输入处理单元测试：

from vllm.sampling_params import SamplingParams

params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=64,
)

print(params)

重点不是验证模型能否生成，而是验证参数对象的结构、默认值、校验和传递。

3.9 本章小结
输入处理层的本质是将用户协议转化为推理引擎内部协议。

阅读顺序：

OpenAI API Handler
    ↓
Renderer
    ↓
InputProcessor
    ↓
EngineCoreRequest
    ↓
AsyncLLM
04. Engine Core——LLD
4.1 核心类
重点文件：

vllm/v1/engine/core.py

核心对象：

EngineCore

EngineCoreRequest

EngineCoreOutputs

EngineCoreOutput

EngineCoreRequestType

EngineCoreReadyResponse

EngineCore 的核心职责是协调 Scheduler、KV Cache 和 Executor。

4.2 EngineCore 初始化顺序
EngineCore.__init__
保存 VllmConfig
创建 Executor
初始化 KV Cache
创建StructuredOutputManager
选择 Scheduler Class
计算 Block Size
创建 Scheduler
初始化 Connector / 相关资源
初始化执行端配置
Warmup / Compile
Ready
实际初始化顺序存在配置相关分支，例如 KV Connector、模型类型、可扩展 KV Cache 等。上图展示主要逻辑，不代表每种模型都会执行完全相同的步骤。

4.3 请求接纳
请求到达 Engine Core 后，经过请求校验、请求状态建立和 Scheduler 接纳。

Scheduler
EngineCore
AsyncLLM
Scheduler
EngineCore
AsyncLLM
add_request(EngineCoreRequest)
检查请求与配置
add_request(Request)
初始化请求状态
加入 Waiting Queue
接纳结果
需要区分两个对象：

EngineCoreRequest：跨引擎边界传递的请求描述。

Request：Scheduler 内部管理的运行时请求对象。

4.4 Engine Core 主循环
核心逻辑：

scheduler_output = self.scheduler.schedule(...)

future = self.model_executor.execute_model(
    scheduler_output,
    non_block=True,
)

model_output = self._wait_for_output(future)

outputs = self.scheduler.update_from_output(
    scheduler_output,
    model_output,
)

可以概括为：

Engine Core Loop
检查是否有请求
Scheduler.schedule()
Executor.execute_model()
等待 Future
ModelRunnerOutput
Scheduler.update_from_output()
EngineCoreOutputs
返回上层
4.5 Batch Queue 与执行流水线
在适用的执行模式中，EngineCore 可以使用 Batch Queue。

主要目的是让调度、执行和结果处理形成一定程度的重叠。

Schedule Batch 1
Execute Batch 1
Schedule Batch 2
Execute Batch 2
Collect Batch 1
Collect Batch 2
这是一种流水化概念图，实际队列操作、Future 顺序以及采样依赖需要结合 step_with_batch_queue() 阅读。

4.6 请求取消
Engine Core 还要处理运行中的请求取消。

典型逻辑：

客户端断开
    ↓
API 取消请求
    ↓
Engine Client 发送 Abort
    ↓
Engine Core 处理 Abort
    ↓
Scheduler.abort_requests()
    ↓
释放请求资源
取消操作必须考虑正在运行的 Batch。不能因为客户端不再接收结果，就假定 GPU 上正在执行的计算已经立刻停止。

4.7 关键设计：EngineCore 不等于 GPU Worker
EngineCore 管理请求和调度，Worker 执行计算。

这个边界是理解整个系统的基础：

EngineCore

GPU Worker

请求状态

设备状态

Scheduler

Model Runner

KV Block 逻辑管理

KV Tensor 实际存储

执行计划

模型前向计算

Engine Output

模型执行结果

4.8 CPU-only 验证
可以做以下静态检查：

grep -nE "class EngineCore|def __init__|def add_request|def step\\(|def step_with_batch_queue|def shutdown" \
    vllm/v1/engine/core.py

再搜索执行闭环：

grep -nE "scheduler.schedule|execute_model|_wait_for_output|update_from_output" \
    vllm/v1/engine/core.py

4.9 本章小结
EngineCore 是 vLLM V1 的运行时控制中心。最重要的设计是将请求管理、调度、执行和结果处理组织成一个可持续运行的闭环。

05. Scheduler 调度系统——LLD
5.1 Scheduler 的核心任务
Scheduler 的核心不是按照请求数量组 Batch，而是按照 Token 预算组织每一轮模型执行。

当前 vLLM V1 的设计明确指出：调度器没有独立的 Prefill 阶段和 Decode 阶段两个调度循环。每个请求维护已计算 Token 数，调度器试图让已计算 Token 数追上请求当前需要处理的 Token 数。

GitHub
+1

5.2 关键数据结构
数据结构

用途

requests

Request ID 到 Request 的映射

waiting

等待调度的请求队列

running

当前运行请求集合

kv_holding_waiting

持有 KV Block 的等待请求

async_kv_waiting

异步 KV 加载等待请求

SchedulerOutput

本轮调度计划

num_scheduled_tokens

每个请求本轮调度 Token 数

req_to_new_blocks

请求与本轮新增 KV Block 的关系

Scheduler 源码：

vllm/v1/core/sched/scheduler.py

5.3 Scheduler 的状态结构
Scheduler
requests: dict
waiting
running
kv_holding_waiting
async_kv_waiting
Scheduling Policy
SchedulerOutput
5.4 schedule() 调度过程
调度过程可以拆成：

初始化本轮 Token Budget。

处理 Running Requests。

计算各请求需要执行的新 Token。

尝试分配 KV Cache Block。

资源不足时根据策略尝试抢占。

处理 Waiting Requests。

构造 SchedulerOutput。

更新调度轮次和相关元数据。

schedule()
初始化 Token Budget
遍历 Running Requests
计算待处理 Token
KVCacheManager.allocate_slots()
分配成功？
加入本轮执行集合
选择抢占对象
释放/回滚资源
处理 Waiting Requests
构造 SchedulerOutput
是
否
5.5 Token Budget
设本轮最大调度 Token 数为：

B
=
max_num_batched_tokens
B=max_num_batched_tokens
每个请求本轮分配的 Token 数为 
t
i
t 
i
​
 ，那么需要满足：

∑
i
t
i
≤
B
i
∑
​
 t 
i
​
 ≤B
此外还需要满足：

KV Cache 容量限制。

模型最大上下文长度。

每请求最大生成长度。

Encoder 输入预算（多模态或 Encoder-Decoder 模型）。

Speculative Decoding 相关额外预算。

Pipeline Parallel 的调度约束。

所以 Token Budget 只是调度的一项约束，并不能独立决定所有执行行为。

5.6 Prefill 与 Decode 如何统一调度？
设：

N
i
N 
i
​
 ：请求当前总 Token 数。

C
i
C 
i
​
 ：请求已计算 Token 数。

则本轮需要处理的 Token 可以抽象为：

Δ
i
=
N
i
−
C
i
Δ 
i
​
 =N 
i
​
 −C 
i
​
 
调度器为请求分配：

0
≤
t
i
≤
Δ
i
0≤t 
i
​
 ≤Δ 
i
​
 
Prefill 时，
N
i
N 
i
​
  可能很大，调度器可能只处理其中一部分。

Decode 时，
N
i
N 
i
​
  通常只增加少量 Token。

这使得 Chunked Prefill、Prefix Caching 和 Speculative Decoding 可以在统一调度模型中处理。

5.7 抢占机制
KV Cache 不足时，Scheduler 可能需要抢占 Running Request。

Running
Preempted
Waiting
Finished
KV Cache 分配失败
回到等待队列
重新调度
请求结束
抢占可能意味着：

从 Running 列表移除请求。

回收或延迟释放相关 KV Block。

调整已计算 Token 状态。

后续重新计算部分上下文。

具体代价取决于抢占时缓存保留情况和调度策略。

5.8 FCFS 与 Priority
Scheduler 支持不同调度策略。

策略

含义

FCFS

按先到先服务的顺序组织请求

Priority

按优先级及到达顺序决定调度

在 KV Cache 资源紧张时，选择哪个 Running Request 作为抢占对象，会受到策略影响。

GitHub
+1

5.9 SchedulerOutput
SchedulerOutput 是本轮调度结果的关键数据契约。

它会携带执行侧需要的调度信息，例如：

本轮新请求。

本轮 Running Request。

每个请求调度的 Token 数。

KV Block 分配信息。

请求索引和相关映射。

Attention 或执行所需的其他元数据。

它并不等于模型 Tensor 输入。后续 Model Runner 仍然需要把调度信息转换成具体的 GPU Tensor。

5.10 update_from_output()
模型执行返回后，Scheduler 根据结果更新：

已计算 Token 数。

输出 Token。

请求是否结束。

KV Cache 状态。

Speculative Decoding 状态。

Connector 传输状态。

请求队列和资源占用。

Model Runner
Executor
Scheduler
Model Runner
Executor
Scheduler
schedule()
SchedulerOutput
执行模型
ModelRunnerOutput
执行结果
update_from_output()
更新 Request 状态
5.11 性能瓶颈
Scheduler 相关性能问题包括：

Python 调度开销。

大量 Request 的队列扫描。

KV Cache 分配与回收。

Token Budget 分配策略。

Prefill 和 Decode 资源竞争。

调度与 GPU 执行同步等待。

这些问题与系统软件中的任务调度、内存分配和 I/O 排队有相似之处。

5.12 CPU-only 实验
先分析调度主路径：

grep -nE "def schedule|def update_from_output|allocate_slots|preempted_reqs|token_budget" \
    vllm/v1/core/sched/scheduler.py

再分析请求队列：

grep -nE "self.waiting|self.running|self.kv_holding_waiting|self.async_kv_waiting" \
    vllm/v1/core/sched/scheduler.py

你可以不启动模型，先手工构造一个小型模拟：

请求 A：Prompt 100 Token。

请求 B：Prompt 20 Token。

请求 C：Prompt 50 Token。

Token Budget：64。

计算每轮每个请求可以被分配多少 Token，再与源码调度逻辑对照。

5.13 本章小结
Scheduler 是 vLLM 的核心性能控制模块。最重要的是理解它如何通过 Token Budget、KV Cache 和 Request 状态构造每轮执行计划。

06. KV Cache 管理系统——LLD
6.1 核心对象
重点源码：

kv_cache_manager.py

kv_cache_coordinator.py

kv_cache_utils.py

block_table.py

主要对象：

KVCacheManager

KVCacheBlocks

KVCacheBlock

KV Cache Coordinator

各种 KV Cache Manager

BlockTables

当前实现的 KVCacheBlocks 是 Scheduler 与 KVCacheManager 之间的接口数据结构，用来隐藏内部 Coordinator 的数据组织。

GitHub

6.2 KV Cache 管理层次
Scheduler
KVCacheManager
KVCacheCoordinator
Single Type Manager
KVCacheBlock
GPU BlockTables
GPU KV Cache Tensor
Attention Backend
6.3 KVCacheManager 的职责
它不是简单的 Block 数组管理器。

主要职责包括：

按请求分配 KV Block。

查询请求当前 Block。

回收请求 Block。

Prefix Cache 查询与缓存。

估算缓存 Token 数。

根据 KV Cache Group 组织不同类型的缓存。

与 KV Connector、事件和指标系统协作。

6.4 allocate_slots()
这是 KV Cache 管理最重要的接口之一。

抽象过程：

allocate_slots(request,num_new_tokens)
计算所需 Block 数
查询现有 Block
检查可用 Block
资源足够？
分配新 Block
扩展请求 Block Table
返回 KVCacheBlocks
返回 None
是
否
实际实现还会考虑：

Lookahead Tokens。

Prefix Cache 命中。

不同 KV Cache Group。

Sliding Window。

混合 Attention/Mamba 缓存。

异步 KV 传输和延迟释放。

因此不要把 allocate_slots() 简化成单纯的 malloc()。

6.5 KVCacheBlock
一个 Block 主要需要理解：

Block ID。

Block Hash。

引用计数或共享关系。

是否为 Null Block。

缓存状态。

逻辑 Block 与 GPU Tensor 中的实际物理存储位置，通过执行侧 Block Table 和 Cache Layout 建立关联。

6.6 Block Table
BlockTables 是 GPU Worker 侧的重要结构。

它的主要作用是把 Scheduler 提供的 Block ID 转换成 GPU 模型执行可访问的映射信息。

Scheduler KV Block IDs
Input Batch
BlockTables
Slot Mapping
Attention Metadata
Attention Kernel
block_table.py 中的 BlockTables 维护不同 KV Cache Group 对应的表格，并考虑设备、请求数量、批次 Token 数以及并行上下文等因素。

GitHub

6.7 Prefix Caching
Prefix Caching 的基本思路：

相同前缀的请求可以复用已经计算并缓存的 KV。

例如：

Request A:
[System Prompt][User A]

Request B:
[System Prompt][User B]
如果 System Prompt 对应的缓存 Block 可以复用，那么 Request B 就不必重新计算这部分前缀。

Request A
Request B
Prefix Hash
Prefix Cache
Shared KV Blocks
需要注意：

共享前缀需要满足缓存匹配条件。

Block Hash 和 Token 边界会影响命中。

不同 KV Cache Group 的缓存能力可能不同。

引用关系和回收必须正确处理。

6.8 Block 回收与内存安全
回收的关键不是立即把 GPU Tensor 内存释放给 CUDA，而是把对应逻辑 Block 重新变为可分配状态。

Free
Allocated
Cached
Shared
分配
建立缓存
被其他请求复用
引用减少
淘汰/回收
请求结束
这是抽象状态图，实际 Block 状态还包含 Null Block、引用计数、延迟释放等细节。

6.9 与 Linux 内存管理的映射
Linux 内存管理

vLLM KV Cache

Page

KV Block

Page allocator

Block allocator

页表

Block Table

页引用计数

Block 共享引用关系

Page cache

Prefix Cache（概念类比）

Page reclaim

Block 回收

内存压力

KV Cache 容量不足

最值得研究的差异：

Linux 虚拟内存系统主要处理 CPU 虚拟地址空间、页映射和缺页异常；vLLM 的 KV Cache 管理主要围绕请求 Token、Attention Block 和 GPU Tensor 布局组织。两者可以类比，但不是同一套机制。

6.10 KV Cache Offload 与 Transfer
当 KV Cache 不仅存在于本地 GPU 时，还需要 Connector 机制。

需要区分：

KV Cache 本地分配。

KV Cache Offload。

KV Cache 跨节点传输。

Prefill/Decode 分离。

KV Connector 让 Scheduler 侧和 Worker 侧协调远端 KV 的加载与保存。

6.11 CPU-only 实验
grep -nE "class KVCacheManager|class KVCacheBlocks|def allocate_slots|def free|def get_blocks|def cache_blocks" \
    vllm/v1/core/kv_cache_manager.py

再查看 Block Table：

grep -nE "class BlockTables|def.*block|slot_mapping" \
    vllm/v1/worker/gpu/block_table.py

建议自己用 Python 实现一个简化版 Block Allocator，支持：

分配。

释放。

引用计数。

Block Table。

前缀共享。

这对理解 KV Cache 非常有帮助。

6.12 本章小结
KV Cache 系统的核心不是 GPU 内存申请，而是将请求 Token、逻辑 Block、缓存复用和实际 GPU Tensor 访问组织成完整机制。

07. Executor 与 GPU Worker——LLD
7.1 核心结构
EngineCore
Executor
MultiprocExecutor
WorkerProc
WorkerWrapperBase
GPUWorker
GPUModelRunner
7.2 Executor 的职责
Executor 抽象负责：

初始化 Worker。

执行 Worker RPC。

汇总多个 Worker 的结果。

处理 Worker 异常。

关闭 Worker 和分布式通信资源。

主要文件：

vllm/v1/executor/abstract.py

vllm/v1/executor/multiproc_executor.py

vllm/v1/worker/worker_base.py

7.3 GPUWorker 的初始化
重点文件：

gpu_worker.py

初始化流程可以抽象为：

GPUWorker.__init__
读取 VllmConfig
确定 Rank / Device
init_device()
初始化 DistributedEnvironment
初始化 Model Runner
加载模型
初始化 KV Cache
Worker Ready
不同初始化阶段的具体顺序和入口需要结合 Worker 的 init_device()、load_model()、initialize_from_config() 等方法逐个核对。

7.4 GPU Worker 与 Model Runner 的关系
当前 GPU Worker 中的 _make_model_runner() 会构建对应的 Model Runner。

普通 GPU 模型路径会使用：

from vllm.v1.worker.gpu.model_runner import GPUModelRunner

return GPUModelRunner(self.vllm_config, self.device)

Encoder-only 模型则可能构建专用 Runner。

GitHub

这说明 Worker 不必把所有模型执行细节都写在自身内部，而是通过 Model Runner 抽象执行。

7.5 Worker 执行接口
需要追踪的主要接口：

execute_model()

initialize_from_config()

load_model()

initialize_kv_cache()

compile_or_warm_up_model()

shutdown()

注意：这些方法可能分布在 Worker、Executor 和 Model Runner 中，不能仅凭相同名字认定是同一个对象的方法。

7.6 多 Worker 执行与结果聚合
例如 TP=4：

Executor.execute_model()
Worker Rank 0
Worker Rank 1
Worker Rank 2
Worker Rank 3
Aggregate / Collect Results
返回 EngineCore
并不是所有 Rank 都产生同等意义的用户输出。部分 Rank 主要参与计算和 Collective，最终输出通常由特定 Driver/Rank 汇总。

7.7 Worker 故障
需要研究：

Worker 进程意外退出。

RPC 调用异常。

NCCL 通信失败。

CUDA 错误。

Worker 超时。

Executor Shutdown。

一个重要问题是：某个 Rank 崩溃后，其他 Rank 可能正在等待 Collective。如果只杀掉一个进程而不处理其余 Rank，可能导致整个推理任务挂起。

7.8 CPU-only 实验
grep -nE "class GPUWorker|def init_device|def load_model|def _make_model_runner|def initialize_from_config" \
    vllm/v1/worker/gpu_worker.py

再分析 Executor：

grep -nE "class MultiprocExecutor|def _init_executor|def execute_model|def shutdown" \
    vllm/v1/executor/multiproc_executor.py

7.9 本章小结
Executor 管理执行任务，Worker 管理设备和模型运行环境，Model Runner 组织实际模型执行。三者是不同层次，不能混为一个模块。

08. Model Runner——LLD
8.1 Model Runner 的定位
GPUModelRunner 是 V1 GPU 执行路径的关键类。

它的代码非常大，涉及：

输入 Batch。

GPU Tensor Buffer。

Block Table。

Attention Backend。

Model Forward。

Sampling。

CUDA Graph。

LoRA。

Speculative Decoding。

Pipeline Parallel。

KV Connector。

源码：

vllm/v1/worker/gpu/model_runner.py

源码文件的设计注释明确强调：这是多个模型类型共享的 Model Runner，模型特有逻辑应放在模型特定实现中，公共路径应尽可能保持稳定。

GitHub

8.2 核心对象关系
GPUModelRunner
+vllm_config
+input_buffers
+block_tables
+model
+execute_model()
InputBatch
+requests
+token_ids
+positions
InputBuffers
+input_ids
+positions
+slot_mapping
BlockTables
+block_table
+slot_mapping
Model
+forward()
8.3 执行过程
SchedulerOutput
Update InputBatch
Prepare Token IDs
Prepare Positions
Prepare Block Tables
Build Attention Metadata
Prepare Model Inputs
Model Forward
Logits
Sampling
ModelRunnerOutput
8.4 InputBatch
InputBatch 是执行侧维护批次请求状态的重要数据结构。

它需要把多个请求组织成适合 GPU 执行的批次形式，包括：

Request ID。

Token 信息。

请求索引。

已计算 Token 数。

Sequence Length。

Sampling 相关状态。

LoRA 等附加信息。

与 Scheduler 的区别：

Scheduler 管理请求的调度状态；InputBatch 管理模型执行所需的批次表示。

8.5 InputBuffers
InputBuffers 维护执行过程中使用的 Tensor Buffer。

典型数据包括：

Input IDs。

Positions。

Slot Mapping。

Query Start Locations。

Sequence Lengths。

这些数据通常需要放在适合 GPU Kernel 访问的设备上，并尽量复用 Buffer，减少每轮重复分配。

8.6 BlockTables
BlockTables 将请求的逻辑 KV Block 信息转换为执行侧可用的 Block 映射。

Request KV Blocks
BlockTables
Slot Mapping
Attention Metadata
Attention Kernel
它是 Scheduler 的逻辑缓存管理与 GPU Attention 执行之间的桥梁。

8.7 Attention Metadata
Attention Metadata 是执行 Attention Kernel 所需要的结构化信息。

它可能包含：

Sequence Length。

Query Length。

Block Table。

Slot Mapping。

Query Start Locations。

Prefill/Decode 相关元数据。

Sliding Window 信息。

Context Parallel 信息。

不同 Attention Backend 所需的元数据可能不同，因此 Model Runner 需要通过 Backend 对应的接口构建执行信息。

8.8 Model Forward
Model Runner 负责调用模型执行入口。

实际模型实现位于：

vllm/model_executor/models/

vllm/model_executor/layers/

vllm/model_executor/model_loader/

一个模型的前向计算可能由很多层构成：

Input Embedding
Transformer Layers
Final Norm
LM Head
Logits
具体模型可能包含 MoE、Hybrid Attention、Mamba、多模态组件等，不一定严格遵循上述简单结构。

8.9 Sampling
Sampling 从 Logits 中选取 Token。

常见步骤：

Logits Processor。

Temperature。

Repetition Penalty。

Top-k / Top-p。

随机采样或 Greedy。

生成 Token IDs。

注意，Sampling 不只是一个简单的 argmax()，它还需要处理停止条件、结构化输出约束和不同解码算法。

8.10 ModelRunnerOutput
执行结果返回给 Engine Core 和 Scheduler。

其中可能包含：

Sampled Token IDs。

Request 对应结果。

Pooling 输出。

Speculative Decoding 信息。

KV Connector 相关输出。

其他执行元数据。

最终 Scheduler 使用这些信息更新 Request 状态。

8.11 CUDA Graph
Model Runner 还负责与 CUDA Graph 相关的执行组织。

CUDA Graph 的核心目标是将一组 GPU 操作捕获为图，再重复执行，从而降低重复 Kernel Launch 和 CPU 侧调度开销。

Warmup
Capture
Graph Stored
Replay
GPU Execution
但不是所有 Batch 都可以直接复用同一张 Graph。输入形状、Batch Size、执行模式和捕获条件都可能影响 Graph 选择。

8.12 CPU-only 实验
先分析关键对象：

grep -nE "class GPUModelRunner|class InputBuffers|def execute_model|def prepare_model_input|def sample_tokens" \
    vllm/v1/worker/gpu/model_runner.py

再分析依赖：

grep -nE "InputBatch|BlockTables|AttentionMetadata|ModelCudaGraphManager|SamplerOutput" \
    vllm/v1/worker/gpu/model_runner.py

建议先画一张对象关系图，再阅读 execute_model() 及其调用的输入准备函数。

8.13 本章小结
Model Runner 是 vLLM GPU 执行路径的核心。它负责把 Scheduler 的逻辑执行计划转换成真实 Tensor 和模型计算。

09. Attention 与 Kernel——LLD
9.1 核心设计
Attention 的执行不是简单地调用一个固定 CUDA Kernel。

vLLM 使用 Backend 抽象，将模型计算需求与底层具体 Kernel 实现分离。

主要目录：

vllm/v1/attention/

vllm/v1/attention/backends/

vllm/kernels/

csrc/

vllm/model_executor/layers/

9.2 Backend 架构
Kernel Implementations
Attention Backends
CUDA
Triton Kernel
C++ / Native
FlashAttention
FlashInfer
Triton
Other Backends
GPUModelRunner
Attention Interface
Backend Selection
实际可用 Backend 与设备、模型结构、数据类型、Block Size 和功能要求有关。不能假定每次推理都走同一个 Backend。

9.3 Backend 选择过程
需要重点研究：

Backend Registry。

Backend Capability。

Attention Spec。

Cache Layout。

Dtype 支持。

Head Size 支持。

Block Size 限制。

Prefill/Decode 能力。

9.4 Attention Metadata
CommonAttentionMetadata 等数据结构将执行需要的信息传递给 Backend。

例如：

seq_lens

query_start_loc

block_table

slot_mapping

num_actual_tokens

这些信息决定 Kernel 如何找到请求对应的 Q、K、V 和历史缓存数据。

GitHub

9.5 Paged Attention 的计算过程
传统 Attention：

A
t
t
e
n
t
i
o
n
(
Q
,
K
,
V
)
=
S
o
f
t
m
a
x
(
Q
K
T
d
)
V
Attention(Q,K,V)=Softmax( 
d
​
 
QK 
T
 
​
 )V
在 KV Cache 管理中，历史 K/V 不一定连续存储，而是分布在不同 Block 中。

Attention Kernel 根据 Block Table 找到对应缓存位置，再读取历史 K/V。

Query
Block Table
KV Cache Blocks
读取对应 K/V
QK^T
Softmax
乘 V
Attention Output
9.6 Slot Mapping
Slot Mapping 的作用是确定新计算得到的 K/V 应写入 KV Cache 的哪个位置。

它将请求 Token 的逻辑位置转换为缓存写入位置。

这意味着：

Block Table 主要描述逻辑 Block 映射。

Slot Mapping 主要描述 Token 级别的缓存位置。

Attention Kernel 使用这些信息执行缓存写入和读取。

9.7 Kernel 优化方向
优化方向

解决的问题

FlashAttention

降低 Attention 中间结果的显存读写

Kernel Fusion

减少 Kernel Launch 和中间 Tensor

Triton

提供灵活的 GPU Kernel 编程

CUDA Graph

降低重复执行开销

Quantization

降低存储和计算成本

Memory Coalescing

提升访存效率

Block Layout Optimization

提高 KV Cache 访问效率

9.8 C++ / CUDA 源码关系
csrc/ 中包含原生实现，但 Python 层不一定直接调用所有 C++ 函数。

常见调用链可能是：

Model Runner
   ↓
Attention Backend
   ↓
Python Operator Wrapper
   ↓
PyTorch Custom Operator
   ↓
C++ / CUDA Implementation
要准确分析具体算子，需要从 Python 调用处追踪注册名、Operator Schema 和 C++ 实现，而不是仅凭 csrc 文件名猜测。

9.9 CPU-only 实验
可以先分析 Attention 接口：

grep -RniE "class AttentionBackend|class AttentionMetadata|CommonAttentionMetadata" \
    vllm/v1/attention

查看 Kernel 注册：

grep -RniE "torch.library|TORCH_LIBRARY|register.*op|custom_op" \
    vllm csrc

还可以阅读 Triton Kernel 的 Python 实现和数学逻辑。CPU-only 环境无法验证真实 GPU 性能，但可以完成接口和算法分析。

9.10 本章小结
Attention Backend 负责把统一的 Attention 需求映射到具体硬件 Kernel。真正的性能差异往往出现在 KV Cache 布局、访存模式、Kernel 融合和 GPU 执行效率上。

10. Distributed 分布式通信——LLD
10.1 设计目标
分布式模块要解决两个不同层次的问题：

模型并行： 如何把模型计算拆分到多个 GPU。

系统通信： 如何让不同 Worker 在正确的时机交换数据和同步。

核心源码：

vllm/distributed/parallel_state.py

vllm/distributed/

vllm/v1/worker/gpu_worker.py

vllm/v1/worker/gpu/model_runner.py

10.2 Parallel State
parallel_state.py 负责管理分布式环境和模型并行通信组。

典型生命周期：

init_distributed_environment()
initialize_model_parallel()
创建 TP / PP / DP 等通信组
执行分布式模型计算
destroy_model_parallel()
destroy_distributed_environment()
源码文档明确描述了分布式环境初始化、模型并行组初始化和销毁的典型顺序。

GitHub

10.3 Rank 和通信组
假设有 4 张 GPU：

GPU0: Rank 0
GPU1: Rank 1
GPU2: Rank 2
GPU3: Rank 3
每个 Worker 有自己的 Rank，并根据并行配置加入不同通信组。

需要理解：

Global Rank。

Local Rank。

Tensor Parallel Rank。

Pipeline Parallel Rank。

Data Parallel Rank。

Expert Parallel Rank。

Context Parallel Rank。

同一 GPU 可以同时属于多个不同的逻辑通信组。

10.4 Tensor Parallel
Tensor Parallel 将模型层中的部分张量运算切分到不同 GPU。

Input Tensor
Tensor Split
GPU0 Compute
GPU1 Compute
GPU2 Compute
GPU3 Compute
All Reduce / Gather
Output Tensor
主要通信模式：

All Reduce。

All Gather。

Reduce Scatter。

Tensor Parallel 的通信开销与模型结构、切分方式和网络拓扑高度相关。

10.5 Pipeline Parallel
Pipeline Parallel 将模型不同层放在不同 GPU 或设备组上。

Input
Stage 0
Stage 1
Stage 2
Stage 3
Output
关键问题：

Stage 之间如何传输 Activation？

多个 Microbatch 如何流水执行？

如何避免 Pipeline Bubble？

最后一个 Stage 如何输出结果？

10.6 Data Parallel
Data Parallel 通过多个模型副本处理不同请求。

Request Load Balancer
DP Rank 0
DP Rank 1
DP Rank 2
DP 主要提高服务吞吐，而不是把同一个模型层的张量直接拆分到多张 GPU。

在 vLLM 的具体部署中，DP 还可能涉及 Engine Core、API Server、DP Coordinator 和同步执行等机制。

10.7 Expert Parallel
MoE 模型中，Expert Parallel 将不同专家分布在不同设备。

核心过程：

Input Tokens
Router
Token Dispatch
All-to-All
Expert Compute
All-to-All Return
Combine
Output
这里 All-to-All 通信可能成为性能瓶颈，尤其是在跨节点场景。

10.8 通信性能分析
分布式推理的总耗时可以粗略理解为：

T
total
≈
T
compute
+
T
communication
+
T
synchronization
+
T
runtime
T 
total
​
 ≈T 
compute
​
 +T 
communication
​
 +T 
synchronization
​
 +T 
runtime
​
 
实际执行中，通信与计算可能重叠，因此这个表达式用于分析成本构成，并不意味着这些时间总是简单相加。

需要关注：

网络带宽。

单次通信延迟。

Message Size。

Collective 算法。

GPU 拓扑。

PCIe / NVLink。

跨节点网络。

通信与计算重叠。

10.9 KV Cache Transfer 与 RDMA
这是最值得进一步联系 Linux 网络经验的方向。

Prefill-Decode 分离时：

Client
Prefill Worker
KV Cache
KV Connector
High-Speed Network
Decode Worker
Token Output
需要研究的链路：

Prefill Worker 生成 KV Cache。

KV Connector 获取缓存传输元数据。

确定目标 Decode Worker。

通过传输后端传输 KV。

Decode Worker 接收 KV。

Scheduler 等待缓存就绪。

Decode Worker 使用接收的 KV 继续生成。

10.10 RDMA 可以优化哪些环节？
环节

RDMA 可能带来的价值

KV Cache 传输

降低 CPU 参与的数据复制和协议处理开销

跨节点数据交换

提升大块数据传输效率

GPU Direct RDMA

在硬件和驱动支持条件下减少中间拷贝

多节点 Prefill/Decode

降低 KV 迁移延迟

但 RDMA 不会自动解决所有瓶颈：

KV Cache 布局可能不适合连续传输。

不同 GPU 的缓存格式可能不同。

传输调度本身会引入额外延迟。

网络拥塞会影响尾延迟。

接收端仍需要正确映射和同步缓存数据。

10.11 CPU-only 实验
分析通信组初始化：

grep -nE "def init_distributed_environment|def initialize_model_parallel|def destroy_model_parallel" \
    vllm/distributed/parallel_state.py

搜索 Collective：

grep -RniE "all_reduce|all_gather|reduce_scatter|all_to_all" \
    vllm/distributed vllm/model_executor

分析 KV Transfer：

grep -RniE "KVConnector|kv_transfer|send.*kv|recv.*kv" \
    vllm/v1 vllm/distributed

不需要 RDMA 网卡就可以完成通信抽象、调用关系和数据结构分析。

10.12 本章小结
分布式系统的核心是建立多个 Worker 之间的计算和通信协作机制。

对于 Linux 网络工程师而言，重点是把原来的网络通信知识迁移到：

GPU Collective。

Worker 进程通信。

NCCL。

KV Cache 传输。

RDMA。

Prefill/Decode 分离。

11. 第 02–10 章的整体调用关系
前面九章分别分析了子系统，现在把它们重新连接起来。

Client
API Server
AsyncLLM
InputProcessor
EngineCore
Scheduler
KVCacheManager
SchedulerOutput
Executor
GPUWorker
GPUModelRunner
InputBatch
BlockTables
Attention Backend
Model Forward
Sampler
ModelRunnerOutput
Scheduler.update_from_output
EngineCoreOutputs
12. 十章源码阅读的优先级
从源码学习和未来推理引擎开发的角度，我建议按照以下顺序投入时间：

优先级

子系统

原因

P0

Engine Core

理解整体运行时

P0

Scheduler

理解请求调度和执行计划

P0

KV Cache

理解推理内存管理

P0

Model Runner

理解调度如何落到模型计算

P1

Executor / Worker

理解进程、设备和执行管理

P1

Distributed

理解多 GPU 通信

P1

Attention / Kernel

理解计算性能

P2

API / Input Processor

理解服务入口

P2

多进程部署

理解部署与进程管理

13. 结合你的 CPU-only WSL 环境的实践安排
你不需要先购买 GPU，也不需要先搭建多节点环境。

源码实践路线
第一步：静态调用链分析

目标：建立准确的类、函数和模块依赖关系。

工具：OpenGrok、grep、Python AST、Git。

第二步：数据结构分析

目标：理解 Request、SchedulerOutput、KVCacheBlocks、ModelRunnerOutput。

工具：Python、类型定义、单元测试。

第三步：Mock 执行

目标：模拟 Scheduler、Executor 和 Worker 之间的任务传递。

工具：pytest、unittest.mock、Future。

第四步：性能模型分析

目标：理解 Token Budget、KV Cache 容量、通信延迟与吞吐量之间的关系。

工具：Python 数学模型、Benchmark 数据。

第五步：底层实现分析

目标：理解 CUDA、Triton、NCCL、RDMA 的调用边界。

工具：源码、论文、接口和硬件文档。

14. 本次 LLD 文档的源码核验说明
你的 Fork 页面确认了它是 vllm-project/vllm 的公开 Fork，默认分支为 main。

GitHub

本次已参考的关键源码包括：

Engine Core

Multiproc Executor

Scheduler

KV Cache Manager

GPU Worker

GPU Model Runner

Block Table

Parallel State

官方架构文档也可以作为交叉验证资料：vLLM Architecture Overview。

GitHub
+1

重要： 上面这份是系统级 LLD 学习底稿，不是逐行审计报告。尤其是不同 GPU 后端、模型结构、异步调度和分布式部署会走不同代码路径。要把某条关系提升为已验证的实际函数调用链，还需要沿着对应分支继续追踪。

15. 最终应该掌握的核心知识
如果你完成这十章源码学习，应该能够独立回答下面这些问题：

vLLM 如何将一个 HTTP 请求变成 EngineCoreRequest？

EngineCore 如何组织一个推理循环？

Scheduler 如何计算 Token Budget？

KVCacheManager 如何分配和回收 Block？

SchedulerOutput 如何转换成 GPU 输入？

Executor 如何管理多个 Worker 进程？

Model Runner 如何构造 Attention Metadata？

Attention Backend 如何访问 KV Cache？

Tensor Parallel 如何通过 NCCL 完成通信？

Prefill 和 Decode 分离时，KV Cache 如何跨节点传输？

这十个问题基本覆盖了一个推理引擎的主要运行时设计。

对你而言，最值得进一步投入研究的交叉领域是：Scheduler + KV Cache Manager + Executor + RDMA/KV Transfer。 这条路线既能利用 Linux 内核、网络和系统编程经验，又能深入 AI 推理引擎的核心运行时，而不只是停留在模型应用层。





