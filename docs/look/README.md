# vLLM V1：HLD + LLD + 源码走读文档体系

**唯一源码基准：** [`hanhui790127/vllm-v0.35.0-study`](https://github.com/hanhui790127/vllm-v0.35.0-study/tree/v0.35.0-study) / `v0.35.0-study`

本目录保留原有 00–12 共 13 篇子系统文档，并附第 13 号跨文档一致性审计报告。每篇文档将 HLD 职责边界、LLD 详细设计、函数级源码走读、控制/数据/执行流和 SVG 图表结合起来。原始 LLD / Code Walkthrough 内容作为附录保留；新增源码审计部分明确标注实际核验范围与未覆盖边界。

## 文档导航

| 编号 | 文档主题 | 文档 |
|---|---|---|
| 00 | 整体系统架构与源码目录地图 | [00-overall-system-architecture-lld-code-walkthrough-fused.md](00-overall-system-architecture-lld-code-walkthrough-fused.md) |
| 01 | Entrypoints：请求入口与 API 接入 | [01-entrypoints-api-lld-code-walkthrough-fused.md](01-entrypoints-api-lld-code-walkthrough-fused.md) |
| 02 | Input Processing：输入处理系统 | [02-input-processing-lld-code-walkthrough-fused.md](02-input-processing-lld-code-walkthrough-fused.md) |
| 03 | Engine Core：引擎核心与请求生命周期管理 | [03-engine-core-lld-code-walkthrough-fused.md](03-engine-core-lld-code-walkthrough-fused.md) |
| 04 | Scheduler：请求调度、Token Budget 与 Continuous Batching | [04-scheduler-token-budget-continuous-batching-lld-code-walkthrough-fused.md](04-scheduler-token-budget-continuous-batching-lld-code-walkthrough-fused.md) |
| 05 | KV Cache Manager：Block 分配、Prefix Cache 与生命周期管理 | [05-kv-cache-manager-block-prefix-cache-lld-code-walkthrough-fused.md](05-kv-cache-manager-block-prefix-cache-lld-code-walkthrough-fused.md) |
| 06 | Executor：执行编排、SchedulerOutput 消费与 Worker 调度 | [06-executor-scheduleroutput-worker-lld-code-walkthrough-fused.md](06-executor-scheduleroutput-worker-lld-code-walkthrough-fused.md) |
| 07 | GPU Worker：设备初始化、模型加载与 Worker 执行入口 | [07-gpu-worker-worker-lld-code-walkthrough-fused.md](07-gpu-worker-worker-lld-code-walkthrough-fused.md) |
| 08 | Model Runner：SchedulerOutput 到模型输入、Forward 与输出 | [08-model-runner-scheduleroutput-forward-lld-code-walkthrough-fused.md](08-model-runner-scheduleroutput-forward-lld-code-walkthrough-fused.md) |
| 09 | Model Executor / Models：ModelState、模型接口与 Forward 协作 | [09-model-executor-models-modelstate-forward-lld-code-walkthrough-fused.md](09-model-executor-models-modelstate-forward-lld-code-walkthrough-fused.md) |
| 10 | Attention Backend：Metadata、Backend 选择与 KV 访问 | [10-attention-backend-metadata-backend-kv-lld-code-walkthrough-fused.md](10-attention-backend-metadata-backend-kv-lld-code-walkthrough-fused.md) |
| 11 | CUDA / C++ Kernel：从 Attention Impl 到底层 GPU 算子 | [11-cuda-c-kernel-attention-impl-gpu-lld-code-walkthrough-fused.md](11-cuda-c-kernel-attention-impl-gpu-lld-code-walkthrough-fused.md) |
| 12 | Distributed：TP / PP / DP、Collective Communication 与跨节点执行 | [12-distributed-tp-pp-dp-collective-communication-lld-code-walkthrough-fused.md](12-distributed-tp-pp-dp-collective-communication-lld-code-walkthrough-fused.md) |
| 13 | 跨文档一致性与源码审计报告 | [13-vllm-lld-consistency-audit.md](13-vllm-lld-consistency-audit.md) |

## 配套资源

- `assets/`：00–12 章的架构、控制流、数据流、交互、生命周期与执行图 SVG。
- `*-source-audit-validation.json`：每章的源码审计范围、已核验函数区间、图表与未覆盖边界。
- 本目录 SVG 均为独立 XML，可直接由 GitHub Pages 展示，不依赖 Mermaid 在线渲染。

## 当前增量审计状态

| 章节 | 状态摘要 |
|---|---|
| 01、02 | 已替换为原 Session 的最新源码审计部署版本 |
| 03 | 已增量修正 EngineCore / AsyncLLM 当前行号，并补充 I/O 线程、busy loop 与输出回传边界 |
| 04 | 保留原 Scheduler 源码审计版本 |
| 05 | 已深化 Coordinator、SingleTypeManager、BlockPool、refcount、CoW 与 hybrid hit 收敛 |
| 06–10 | 已新增固定分支源码审计、函数级分析与独立 SVG |
| 11 | 已审计 Triton Paged Attention 与 C++/CUDA KV cache 写入纵向路径；其他 native kernel 未逐一穷举 |
| 12 | 已审计 group 初始化、TP collective、P2P tensor dictionary 与异步 buffer 生命周期 |
| 13 | 已加入本轮审计状态；最终全系列一致性复核仍待执行 |

**重要：** 这是工作副本的增量审计状态，不代表最终部署包已经验收完成。最终 ZIP 只有在所有章节审计边界关闭、Markdown/SVG/链接/导航检查和解压复验通过后才会生成。

## GitHub Pages / MkDocs 使用

将本目录 Markdown 与 `assets/` 一并放入站点的 `docs/` 目录，并在 `mkdocs.yml` 的 `nav` 中加入对应章节文件。不要单独复制 Markdown 而遗漏 `assets/`，否则 SVG 相对路径会失效。
