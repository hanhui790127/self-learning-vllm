# 专题深入分析三：Model、Attention Backend 与 CUDA Kernel 的完整执行链

> 独立专题深入分析。本文不替代 03–12 对应 LLD，而是解释背景知识、设计动机、运行原理、收益与代价，并给出可复现的源码阅读路线。  
> 源码基准：[`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study)。未逐行核验的位置只链接文件，不虚构行号。

## 0. 核心问题

一次模型 forward 如何从模型架构进入 Attention layer，经过 backend/metadata/impl，最终变成 Triton 或 CUDA kernel？为什么必须分层，性能收益和工程复杂度分别来自哪里？

![概念与实现关系](assets/DD3-01-model-to-kernel-stack.svg)

## 1. 背景：模型结构与算子实现为什么要解耦

模型架构表达数学计算与层组织；Attention Backend 表达在特定硬件、dtype、head size、KV layout 上如何实现 attention；CUDA/Triton kernel 表达底层线程组织、访存和算术执行。若模型代码直接绑定某一个 kernel，模型扩展和硬件适配会变得困难。

vLLM 用 model interfaces、Attention layer、Backend/Impl/Builder 与 custom ops 等层次，让模型 forward 保持相对稳定，同时允许按设备/数据布局选择不同实现。

## 2. Model：神经网络层与 forward 语义

Model Architecture 负责 embedding、Transformer blocks、normalization、MLP、attention 调用和输出 hidden states。`forward()` 的输入可能包含 input_ids、positions、inputs_embeds、IntermediateTensors 等；输出可能是 hidden states 或 pipeline intermediate，而不是 token IDs。`compute_logits()` 再把最终 hidden states 映射为词表 logits。

ModelState 为模型特有状态提供 hook，例如 preprocess、prepare_inputs、prepare_inputs_embeds、prepare_attn、postprocess。它不替代模型层计算，而是帮助通用 Runner 适配多模态、hybrid/Mamba 或模型特定输入状态。

## 3. Attention Layer：模型与 backend 的连接点

模型中的 Attention layer 提供统一 forward 入口。它从 ForwardContext 获取本轮 AttentionMetadata 与 KV cache，组织 Q/K/V，按需要写入新 KV，再调用后端实现 attention。模型层不需要知道 block pool 如何分配物理块；它只消费 runner 准备好的 block table/slot mapping 等数据。

这层抽象允许同一模型架构在不同 GPU、不同 dtype、不同 block size 下选择不同 backend，同时保持模型 forward 调用形态一致。

## 4. Backend、Impl、Builder：三者不能混为一谈

Backend 负责描述能力、选择实现和提供 builder/impl 类型；Impl 承担具体运算；Builder 把当前 batch 的动态状态转成 kernel 需要的 metadata。Builder 关注输入长度、query offsets、sequence lengths、block table、slot mapping 等；Impl 关注 Q/K/V layout、KV cache layout、mask、scale、kernel 调度。

Backend 选择不是按 GPU 名称简单 if/else，而要综合设备能力、dtype、head size/head size V、block size、attention type、KV layout、MLA/sparse/sliding-window/cross-attention 等约束。

## 5. Metadata：把动态请求世界变成静态/紧凑执行参数

Python Request 是动态对象，kernel 不应遍历 Python 对象。Model Runner/Builder 将 request batch 转成 Tensor 与紧凑 metadata：query_start_loc 表示扁平 query buffer 的分段；seq_lens 表示每条序列的有效长度；block_table 映射历史 token blocks；slot_mapping 指向本轮新 KV 写入位置。

metadata 既是 Python 与 GPU kernel 的数据契约，也是 CUDA Graph 可重放的重要输入。形状、buffer 地址和内容更新策略不合理，会导致 graph capture 失败或重放时读到旧 metadata。

## 6. Paged KV 在 Attention kernel 中的读写

逻辑 token 位置先除以 block size 得到逻辑 block index，再通过 block_table 得到物理 block ID；block 内 offset 与 head/layout stride 共同确定 K/V 地址。写入当前 K/V 时使用 slot_mapping；读取历史 K/V 时使用 block_table + seq_lens/attention metadata。

因此 BlockTable 与 SlotMapping 语义不同：一个解决“历史在哪里”，一个解决“本轮写到哪里”。任何 request index 对齐错误都可能造成跨请求数据污染。

## 7. Attention 数学与 FlashAttention 的必要性

Attention 的核心为 `softmax(QK^T / sqrt(d) + mask) V`。朴素实现需要形成完整 score matrix，长序列会产生巨大的中间显存读写。Tiling 将 Q/K/V 分块装入片上存储，Online Softmax 通过分块更新 running max、normalizer 和输出累积，避免物化完整 score matrix。

其收益主要来自减少 HBM 往返、提高数据复用，而不是改变 attention 数学结果。不同 kernel 可能采用不同 tile、warp 分工、数值精度和 mask 支持范围。

## 8. Prefill 与 Decode：不同瓶颈决定不同 kernel 路径

Prefill 的 query token 多，QK 矩阵计算规模大，通常更容易达到高计算吞吐；Decode 的 query token 少，却要读取长历史 KV，容易受显存带宽、cache locality 和 launch latency 影响。GQA/MQA 通过多个 query head 共享 KV head 减少 KV 读取量；Paged KV 则带来间接寻址和不连续内存访问。

因此 backend 可能针对 prefill/decode、context length、head size、block size 选择不同 kernel。不能仅以 FLOPs 判断 decode 性能，也不能假定一个 flash kernel 覆盖所有形态。

## 9. CUDA/Triton 执行模型与资源约束

CUDA grid 由 CTA/block 组成，CTA 内线程按 warp 调度。Triton 用 program_id、tl.arange、tl.load/store 等表达 program instance 与向量化数据操作；CUDA C++ 则显式组织 thread/block/grid 与 shared memory。二者最终都要映射到 GPU SM、warp、寄存器和访存系统，但编程抽象不同。

Occupancy 受寄存器、shared memory、线程数和硬件资源限制。寄存器压力过高可能 spill 到 local memory；shared memory tile 过大可能降低并发 CTA；增加 warp 或 tile size 不保证更快。

## 10. Custom Op、C++ Binding 与 Stream 语义

Python wrapper 常通过 `torch.ops` 或 vLLM custom-op 接口调用 C++/CUDA 扩展。C++ binding 负责参数校验、Tensor 解析和 dispatch；CUDA kernel 在当前 stream 排队执行。host 函数返回通常只意味着 launch 已提交，不意味着设备计算已完成。

若存在多个 stream、异步拷贝或临时 buffer，必须确认 event/wait/synchronize 的依赖关系，保证 kernel 读取的数据已准备好、输出在消费者读取前完成。

## 11. 性能分析：Roofline 与 profiler

Roofline 用算术强度（FLOPs/byte）判断 kernel 更接近 compute-bound 还是 memory-bound。Prefill 大矩阵乘可能更接近计算瓶颈；Decode attention 常因历史 KV 读取而更接近带宽瓶颈。还需观察 launch latency、occupancy、register spills、L2 hit、HBM throughput、warp stall 和 kernel duration。

优化应先确认瓶颈，再调整 tile、warp、layout、dtype、block size 或 fusion。不要只看单个 kernel 时间而忽略 Python dispatch、metadata build、graph replay、通信和同步。

## 12. 无独立 GPU 环境的学习路线

在没有独立 GPU 的 WSL 环境中，先完成静态源码追踪：从 AttentionImpl.forward 找到 wrapper、算子名、签名、launch 参数和 kernel 文件；阅读 CUDA/Triton 代码理解索引计算与数据布局；用 CPU 小实验验证 shape、stride、block table 映射和 online softmax 数学；最后使用远程 GPU/CI profiler 验证性能假设。

这条路径能建立源码与硬件执行的映射，但无法用 CPU 结果替代 GPU occupancy、带宽和 kernel latency 的实测。

## 13. 源码阅读路线

从 `GPUModelRunner.prepare_attn()` → `set_forward_context()` → model Attention layer → backend selection → metadata builder → impl.forward → Python/Triton/C++ wrapper → CUDA kernel。每次只追一条具体 backend 路径，并记录输入 Tensor shape/dtype/stride、KV layout、block size、launch grid 和 stream。

## 14. 重点源码入口

vllm/v1/worker/gpu_model_runner.py|vllm/v1/attention/layer.py|vllm/v1/attention/backends/abstract.py|vllm/v1/attention/backends/|vllm/attention/ops/|vllm/_custom_ops.py|csrc/

## 结语：如何把原理映射回代码

阅读时沿着“问题 → 抽象对象 → 入口 API → 状态变更 → 执行/数据路径 → 完成与回收”追踪。不要只停留在类图或概念图；至少要在本地源码确认每个函数的调用者、参数和 side effect。

![端到端执行路径](assets/DD3-02-attention-data-path.svg)

## 源码入口

- [vllm/v1/worker/gpu_model_runner.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu_model_runner.py)
- [vllm/v1/attention/layer.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/layer.py)
- [vllm/v1/attention/backends/abstract.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)
- [vllm/v1/attention/backends/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/)
- [vllm/attention/ops/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/attention/ops/)
- [vllm/_custom_ops.py](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/_custom_ops.py)
- [csrc/](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/csrc/)

## 15. 用张量形状理解 Attention 路径

以 decoder self-attention 为例，设 batch 中压平后的 query token 总数为 T，query heads 为 Hq，KV heads 为 Hkv，head dimension 为 D。常见逻辑张量可以抽象为：

- Q：`[T, Hq, D]`
- K/V：当前 step 的新 token 对应 `[T, Hkv, D]`，历史 KV 则分散在 paged cache blocks 中。
- `query_start_loc`：长度约为 `num_reqs + 1`，描述每个 request 在压平 Q 中的区间。
- `seq_lens`：每个 request 当前 attention context 的有效长度。
- `block_table`：每个 request 的逻辑 token block 到物理 KV block 的映射。
- `slot_mapping`：本轮每个新 token 对应的 KV 写入 slot。

实际实现的维度顺序、KV layout、stride 和 dtype 会随 backend 变化，不能把以上抽象 shape 当成所有 kernel 的固定 ABI。阅读某个 backend 时必须把 Python Tensor shape、stride 与 kernel 参数逐项对齐。

## 16. Online Softmax 的核心递推

对一个 query，设已经处理过的 K/V tile 的 running maximum 为 m，归一化分母为 l，未归一化输出累积为 o。新 tile 的 score 为 s，tile 内最大值为 m_tile。更新可写成：

\[
m' = \max(m, m_{tile})
\]
\[
l' = l \cdot e^{m-m'} + \sum_j e^{s_j-m'}
\]
\[
o' = o \cdot e^{m-m'} + \sum_j e^{s_j-m'}v_j
\]

最终输出为 `o / l`。递推的意义是：每次只需要当前 tile 和少量 running state，不必把完整 QK score matrix 写入 HBM。实际 kernel 还会结合 mask、scale、数值精度和 warp-level reduction 实现。

## 17. Paged KV 地址映射的手算方式

设 block size 为 B，某 request 的逻辑 token 位置为 t：

- 逻辑 block index：`b = floor(t / B)`；
- block 内 offset：`o = t mod B`；
- 物理 block ID：`p = block_table[request_index, b]`；
- 最终地址再由 `p`、`o`、KV head、K/V plane、stride 和 layout 共同计算。

slot mapping 则为本轮写入 token 提供物理 slot。若 request index、block table 或 slot mapping 任一错位，可能出现读错请求历史 KV 或把当前 K/V 写入其他请求的 block。它们是 correctness-critical metadata，而不只是性能参数。

## 18. Prefill 与 Decode 的算术强度差异

Roofline 中算术强度为：

\[
I = \frac{\text{FLOPs}}{\text{Bytes transferred from memory}}
\]

当 I 较高且计算资源未饱和时，优化方向偏向 Tensor Core 利用率、tile 与并行度；当 I 较低且显存带宽接近上限时，优化方向偏向减少 KV 读取、提高合并访存、改善 cache locality 或降低重复数据搬运。

Prefill 的矩阵规模大，往往有较高的计算并行性；Decode 的 query 少、历史 KV 长，常出现带宽与访存延迟压力。GQA/MQA 通过共享 KV heads 减少 KV 体量，但真实收益还取决于 kernel 是否有效复用加载的数据。

## 19. 无 GPU 环境的源码学习实验

在无独立 GPU 的 WSL 环境，仍可完成这些验证：

1. 写一个 CPU reference，验证 block_table + slot_mapping 的逻辑索引映射。
2. 用 PyTorch CPU 实现朴素 attention，与分块 online-softmax reference 比较数值误差。
3. 阅读 Triton/CUDA wrapper，记录参数顺序、shape、stride、dtype、grid 和 warp 配置。
4. 对照模型 forward，确认 Attention layer 传入的 Q/K/V 形状和 metadata 来源。
5. 将 GPU 性能假设标注为“待远程 GPU profiler 验证”，不要用 CPU wall time 推断 GPU occupancy 或 HBM 带宽。

固定分支源码：[`gpu/model_runner.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/worker/gpu/model_runner.py)、[`attention/backends/abstract.py`](https://github.com/hanhui790127/vllm-v0.35.0-study/blob/v0.35.0-study/vllm/v1/attention/backends/abstract.py)、[`csrc/`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study/csrc)。
