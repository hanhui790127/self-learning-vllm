# 第 1 章：Python 与 PyTorch 基础

## 从 Python 到 AI 模型执行

> 课程：《vLLM 入门前置知识：AI 大模型推理基础教程》\
> 章节：01 / 07\
> 建议用时：2 天，每天 1.5～2 小时\
> 前置要求：会使用 Linux 命令行；具备基本编程经验更好\
> 本章目标：理解 Python、PyTorch、C++/CUDA 在 AI
> 推理软件栈中的分工，能够运行一个简单的 PyTorch
> 模型，并理解一次前向计算发生了什么。

------------------------------------------------------------------------

## 1.1 为什么学习 vLLM 要先学习 Python 与 PyTorch？

vLLM 是一个大语言模型推理与服务引擎。它不是单纯的模型，也不是一个 CUDA
算子集合，而是把请求处理、任务调度、模型执行、缓存管理和 GPU
计算组织起来的软件系统。

从概念上，可以把 AI 推理软件栈理解为：

``` text
用户请求 / API
       |
       v
Python：服务、请求管理、调度与控制逻辑
       |
       v
PyTorch：模型结构、Tensor 运算、算子调用
       |
       v
C++ / CUDA：底层算子、运行时与 GPU Kernel
       |
       v
GPU：执行大规模并行计算
```

这是一种帮助理解的分层示意，并不表示 vLLM
的每一次执行都严格经过同一条固定调用链。vLLM 还会使用自定义算子、不同
Attention 后端以及其他运行时组件。

### 1.1.1 Python 为什么适合 AI 系统？

Python 具有语法简洁、生态丰富、开发效率高等特点。AI
系统中有大量模型配置、请求编排、数据处理和控制逻辑，这些部分通常不需要开发者手工编写每一条机器指令。

例如，开发者可以用 Python 描述一个线性层：

``` python
import torch.nn as nn

layer = nn.Linear(128, 64)
```

这段代码描述了一个输入维度为 128、输出维度为 64
的线性变换。真正执行矩阵运算时，PyTorch
会根据设备、数据类型和算子实现，调用相应的底层实现。

### 1.1.2 Python 写的程序为什么也能很快？

不能简单地认为"Python 慢，所以 Python 写的 AI 程序一定慢"。

关键在于区分两类工作：

-   **控制逻辑**：组织对象、处理请求、决定调用哪个算子，常由 Python
    实现。
-   **计算密集型工作**：矩阵乘法、卷积、Attention 等，通常由高度优化的
    C++、CUDA 或其他底层实现执行。

Python 负责组织计算，不意味着每个数值运算都由 Python 解释器逐个完成。

### 1.1.3 与 Linux 内核开发的联系

可以用一个粗略的类比帮助建立直觉：

  AI 推理系统            可类比的系统软件概念
  ---------------------- ---------------------------
  Python 控制逻辑        用户态控制程序、服务编排
  PyTorch 算子接口       高层运行时 / 计算框架接口
  C++ 扩展               高性能系统组件
  CUDA Kernel            面向 GPU 的底层计算代码
  GPU Runtime / Driver   设备运行时与驱动接口

这只是职责上的类比，不是严格的一一对应关系。尤其要注意：PyTorch
不是操作系统，CUDA Runtime 也不等同于 Linux 驱动。

------------------------------------------------------------------------

## 1.2 Python 基础：读懂 AI 项目常见代码

如果已经熟悉
Python，可以快速浏览本节，把重点放在类、模块、异常、迭代器和异步编程等源码阅读常见结构上。

### 1.2.1 变量、对象与函数

Python 中变量名引用对象。下面的函数接收两个参数并返回结果：

``` python
def add(a, b):
    return a + b

result = add(3, 5)
print(result)  # 8
```

在 AI 项目中，函数参数可能是普通数字、配置对象，也可能是包含大量数据的
Tensor。

### 1.2.2 类与对象

``` python
class Request:
    def __init__(self, prompt, max_tokens):
        self.prompt = prompt
        self.max_tokens = max_tokens

    def describe(self):
        return f"prompt={self.prompt}, max_tokens={self.max_tokens}"

request = Request("Hello", 32)
print(request.describe())
```

理解类、实例、属性和方法，有助于阅读 vLLM
中的请求对象、配置对象、调度器和执行器。

### 1.2.3 继承与方法重写

``` python
class BaseWorker:
    def run(self):
        raise NotImplementedError

class GPUWorker(BaseWorker):
    def run(self):
        print("Run work on GPU")

worker = GPUWorker()
worker.run()
```

大型框架常用基类定义接口，再由不同实现类提供具体行为。阅读源码时，应关注：

-   类继承了哪个基类？
-   哪些方法被重写？
-   对象在哪里创建？
-   谁负责调用这些方法？

### 1.2.4 模块与包

一个 Python 文件通常可以作为模块；包含多个模块的目录可以组织成包。

``` text
my_project/
├── main.py
└── model/
    ├── __init__.py
    └── simple.py
```

`main.py` 可以导入 `model.simple` 中定义的类或函数。阅读大型仓库时，理解
import 路径有助于从入口追踪到具体实现。

### 1.2.5 装饰器

装饰器可以在不直接修改原函数主体的情况下，为函数增加行为：

``` python
def log_call(func):
    def wrapper(*args, **kwargs):
        print(f"calling {func.__name__}")
        return func(*args, **kwargs)
    return wrapper

@log_call
def infer(prompt):
    return "generated text"

print(infer("hello"))
```

`@log_call` 相当于把 `infer` 重新绑定为装饰器返回的
`wrapper`。在框架源码中，装饰器可能用于注册、计时、缓存、参数检查或接口包装。

### 1.2.6 异常处理

``` python
try:
    value = int("123")
except ValueError as exc:
    print("转换失败：", exc)
else:
    print("结果：", value)
finally:
    print("执行清理逻辑")
```

推理服务需要处理模型加载失败、请求参数错误、设备内存不足和通信异常等情况。理解异常传播与清理逻辑很重要。

### 1.2.7 迭代器与生成器

``` python
def token_stream():
    for token in ["Hello", ",", " world"]:
        yield token

for token in token_stream():
    print(token)
```

生成器可以逐步产出数据，而不必一次性构造完整结果。流式生成场景中，"逐步产出
Token"的概念尤其重要。不过，Python 生成器本身并不等同于 vLLM
的完整流式推理机制。

### 1.2.8 asyncio 异步编程的基本概念

``` python
import asyncio

async def handle_request(name):
    print("start", name)
    await asyncio.sleep(1)
    print("finish", name)

async def main():
    await asyncio.gather(
        handle_request("A"),
        handle_request("B"),
    )

asyncio.run(main())
```

`async` 定义协程，`await`
表示在等待某个异步操作时让出执行权。异步编程适合组织大量 I/O
等待任务，但它不意味着 Python 自动获得 CPU 多核并行，也不意味着 GPU
计算自动并行。

### 1.2.9 线程、进程与 GIL

-   **线程**：同一进程内的执行流，通常共享进程地址空间。
-   **进程**：拥有独立虚拟地址空间的资源与执行单位。
-   **GIL**：在传统 CPython 构建中，用于协调解释器层面的 Python
    字节码执行；它不应被误解为"所有 C++/CUDA 计算都只能串行"。

数值计算库可能在底层释放 GIL，GPU 工作也由设备执行。具体行为取决于
Python 版本、库实现和调用路径。

------------------------------------------------------------------------

## 1.3 NumPy：进入 Tensor 计算之前

NumPy 是 Python 科学计算生态的重要基础，提供多维数组和向量化计算能力。

``` python
import numpy as np

a = np.array([[1, 2], [3, 4]], dtype=np.float32)
b = np.array([[5, 6], [7, 8]], dtype=np.float32)

print(a.shape)       # (2, 2)
print(a.dtype)       # float32
print(a @ b)         # 矩阵乘法
```

重点认识：

-   `shape`：数组每个维度的长度。
-   `dtype`：元素的数据类型。
-   `ndim`：维度数量。
-   `@`：矩阵乘法运算符。
-   向量化：由底层数值库批量执行计算，避免用 Python 循环逐元素处理。

NumPy 数组通常在 CPU 内存中。PyTorch Tensor 则可以位于 CPU 或 GPU
等设备上，并支持自动求导等能力。

------------------------------------------------------------------------

## 1.4 PyTorch 是什么？

PyTorch 是一个机器学习框架，提供
Tensor、多种数学算子、自动求导、神经网络模块、设备管理和模型训练/推理所需的基础设施。

本课程关注推理，因此先掌握以下概念：

1.  Tensor：承载输入、权重和中间结果的数据结构。
2.  `torch.nn.Module`：组织模型组件的基础类。
3.  Operator：执行加法、矩阵乘法等运算的算子。
4.  Device：指定数据或计算所在设备，例如 CPU、CUDA GPU。
5.  Autograd：自动求导系统；推理时通常不需要计算梯度。
6.  `state_dict`：保存模型参数的常见方式。

### 1.4.1 创建 Tensor

``` python
import torch

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.randn(2, 3)

print(a)
print(b)
print(b.shape)
print(b.dtype)
print(b.device)
```

常见创建函数：

  函数                   作用
  ---------------------- ------------------------
  `torch.tensor(data)`   从数据创建 Tensor
  `torch.zeros(shape)`   创建全零 Tensor
  `torch.ones(shape)`    创建全一 Tensor
  `torch.randn(shape)`   创建标准正态分布随机数
  `torch.arange(n)`      创建范围序列

### 1.4.2 Tensor 运算

``` python
import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[10.0, 20.0], [30.0, 40.0]])

print(a + b)             # 逐元素加法
print(a * b)             # 逐元素乘法
print(a @ b)             # 矩阵乘法
print(torch.sum(a))      # 求和
```

注意：`a * b` 是逐元素乘法；`a @ b` 是矩阵乘法。这两个操作不能混为一谈。

### 1.4.3 自动求导与推理模式

训练时通常需要计算损失函数对参数的梯度。推理时通常只需要前向计算，因此常用
`torch.no_grad()` 或 `torch.inference_mode()` 减少自动求导相关开销。

``` python
import torch

x = torch.tensor([2.0], requires_grad=True)
y = x * x
y.backward()

print(x.grad)  # tensor([4.])
```

推理示例：

``` python
with torch.inference_mode():
    y = x * x
    print(y)
```

`inference_mode` 适合纯推理场景，但其中创建或操作的 Tensor
有额外限制；不要把它当作所有场景下 `no_grad` 的无条件替代品。

------------------------------------------------------------------------

## 1.5 用 PyTorch 实现一个简单神经网络

现在把前面的知识组合起来，建立一个最小的模型。

``` python
import torch
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)

model = SimpleModel()
x = torch.randn(1, 4)

with torch.inference_mode():
    output = model(x)

print("input shape:", x.shape)
print("output shape:", output.shape)
print("output:", output)
```

### 逐步理解代码

**第一步：定义模型类**

``` python
class SimpleModel(nn.Module):
```

模型继承 `nn.Module`，从而使用 PyTorch 的模块管理机制。

**第二步：定义线性层**

``` python
self.linear = nn.Linear(4, 2)
```

它包含权重矩阵和偏置。对于输入形状为 `[1, 4]` 的数据，输出形状为
`[1, 2]`。

线性层的数学表达式为：

\[ Y = XW\^T + b \]

其中：

-   (X)：输入矩阵。
-   (W)：可学习的权重矩阵。
-   (b)：偏置。
-   (Y)：输出矩阵。

**第三步：定义前向过程**

``` python
def forward(self, x):
    return self.linear(x)
```

`forward` 描述输入数据经过模型时执行的计算。

**第四步：调用模型**

``` python
output = model(x)
```

通常应通过 `model(x)` 调用模块，而不是在普通使用场景中直接调用
`model.forward(x)`。模块调用还会处理 PyTorch 的相关钩子等机制。

### 这段代码实际完成了什么？

``` text
输入 Tensor [1, 4]
       |
       v
Linear 层
       |
       | 计算 XW^T + b
       v
输出 Tensor [1, 2]
```

它是一个非常小的神经网络示例，不是语言模型，也没有 Token、Attention 或
KV Cache。它的用途是理解 PyTorch 模型的基本执行方式。

------------------------------------------------------------------------

## 1.6 CPU 与 GPU：同一段 PyTorch 代码如何切换设备？

PyTorch 通过设备（device）决定 Tensor 存放位置以及相关计算使用的设备。

``` python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("selected device:", device)

x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)

z = x @ y
print(z.device)
print(z.shape)
```

如果环境支持 CUDA，Tensor 会放在 CUDA 设备上；否则使用 CPU。

也可以把模型移动到设备：

``` python
model = SimpleModel().to(device)
x = torch.randn(1, 4).to(device)

with torch.inference_mode():
    output = model(x)
```

**重要原则：参与同一次运算的 Tensor 通常需要位于兼容的设备上。**
例如，不能直接把 CPU Tensor 与 CUDA Tensor 混在一次普通矩阵乘法中。

### 1.6.1 数据从 CPU 到 GPU

``` python
cpu_tensor = torch.randn(1024, 1024)
gpu_tensor = cpu_tensor.to("cuda")
```

这可能涉及主机内存与设备显存之间的数据传输。数据传输会消耗时间和带宽，因此高性能推理系统需要关注数据放置、传输次数和同步行为。

### 1.6.2 检查 GPU 环境

Linux 下可以执行：

``` bash
nvidia-smi
```

Python 中可以执行：

``` python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))
```

注意：`torch.version.cuda` 表示该 PyTorch 构建所对应的 CUDA
版本信息；它与系统中所有 CUDA 工具链组件的版本不是同一个概念。

------------------------------------------------------------------------

## 1.7 Python、PyTorch、C++、CUDA 的关系

这是本章最重要的架构知识。

``` text
应用 / 推理服务
       |
       v
Python
  - 请求处理
  - 流程控制
  - 配置与调度
       |
       v
PyTorch
  - Tensor
  - Module
  - 算子接口
       |
       +--------------------+
       |                    |
       v                    v
C++ 算子 / Runtime       CUDA Kernel
       |                    |
       +----------+---------+
                  |
                  v
                GPU
```

需要建立以下认识：

-   Python 适合表达控制流程和系统逻辑。
-   PyTorch 提供 Tensor 和模型计算抽象。
-   C++ 常用于高性能组件、运行时和扩展。
-   CUDA 用于编写或执行 GPU 并行计算。
-   GPU 是实际执行大量并行数值计算的硬件。

这不是说所有 PyTorch 算子都由 CUDA 实现：CPU
算子、第三方算子和其他设备后端也都存在。实际调用路径取决于设备和算子实现。

### 1.7.1 什么是 Python/C++ 绑定？

Python 与 C++ 可以通过扩展机制互相调用。PyTorch 生态中常见的工具包括
PyBind11 和 PyTorch C++ Extension。

概念示意：

``` text
Python 调用某个函数
       |
       v
Python 绑定层
       |
       v
C++ 函数
       |
       v
底层计算或运行时
```

学习 vLLM 源码时，会遇到 Python 与 C++
扩展协作的情况。第一阶段只需要理解其职责和调用边界，不必现在就掌握完整的
PyBind11 开发。

------------------------------------------------------------------------

## 1.8 与 Linux 内核知识建立联系

本章不要求重新学习 Linux 内核，但可以把熟悉的系统概念迁移到 AI
推理软件栈。

  Linux / 系统知识   在 AI 推理中的关联
  ------------------ ------------------------------------------------
  进程与线程         服务进程、工作线程、并发请求处理
  虚拟内存           CPU 侧内存管理；GPU 设备内存另有自己的管理机制
  mmap               文件映射、模型权重加载等相关路径
  NUMA               CPU 内存访问局部性、主机到设备的数据路径
  锁与原子操作       多线程共享状态保护
  网络 I/O           API 请求接入、流式结果传输
  性能分析           定位 CPU、内存、同步与计算瓶颈

特别注意：GPU 显存不是简单等同于 Linux 进程的普通虚拟内存。GPU
有自己的地址空间、内存管理和执行模型；CPU 与 GPU
之间的映射、访问和同步需要专门机制。

对于未来研究 KV Cache 管理，这种系统软件视角会很有帮助。

------------------------------------------------------------------------

## 1.9 动手实验：完成一个可运行的 PyTorch 推理程序

### 实验目标

完成以下任务：

1.  创建一个简单神经网络。
2.  创建随机输入。
3.  在 CPU 或 GPU 上执行前向计算。
4.  打印输入、输出的 Shape 和 Device。
5.  使用推理模式关闭梯度跟踪。

### 完整代码

保存为 `chapter01_pytorch_demo.py`：

``` python
import torch
import torch.nn as nn


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SimpleModel().to(device)
    model.eval()

    # 模拟一个 Batch 中有 3 条输入，每条输入有 4 个特征
    x = torch.randn(3, 4, device=device)

    with torch.inference_mode():
        output = model(x)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Output:")
    print(output)


if __name__ == "__main__":
    main()
```

### 创建环境与运行

建议使用独立虚拟环境：

``` bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

安装 PyTorch 时，请根据机器操作系统、Python 版本和 CUDA 需求，使用
PyTorch 官方安装页面生成对应命令：

https://pytorch.org/get-started/locally/

运行：

``` bash
python chapter01_pytorch_demo.py
```

预期输出的关键形状：

``` text
Input shape: torch.Size([3, 4])
Output shape: torch.Size([3, 2])
```

输出数值是随机的，每次运行可能不同。没有 NVIDIA GPU 时，也可以先使用 CPU
完成实验。

### 实验扩展

1.  把输入 Batch 从 3 改成 16，观察输出 Shape。
2.  把第一层从 `nn.Linear(4, 8)` 改成 `nn.Linear(4, 16)`，观察维度变化。
3.  如果有 CUDA GPU，比较模型和输入放在 CPU、GPU 时的设备信息。
4.  在推理代码中打印 `output.requires_grad`，理解推理模式的效果。

不要仅凭一次小矩阵实验就判断 GPU 一定比 CPU
快。小任务可能受到启动开销、数据传输和同步开销影响。

------------------------------------------------------------------------

## 1.10 本章知识总结

本章需要掌握的核心内容：

1.  Python 主要承担 AI 应用中的控制、组织和编排工作。
2.  PyTorch 提供 Tensor、算子、模型模块和设备管理等能力。
3.  Tensor 是模型输入、权重和中间计算结果的基本数据载体。
4.  `nn.Module` 用于组织模型结构，`forward` 描述前向计算。
5.  推理通常使用 `eval()` 配合 `inference_mode()`；两者作用不同：
    -   `eval()` 切换模块行为，例如 Dropout、BatchNorm。
    -   `inference_mode()` 关闭推理过程中不需要的自动求导相关跟踪。
6.  Tensor 可以位于 CPU 或 GPU；设备间数据传输可能成为性能开销。
7.  Python、PyTorch、C++、CUDA 各有职责，不能简单地认为 Python
    负责所有实际计算。
8.  理解这些分层关系，是阅读 vLLM 源码的起点。

### 本章必须记住的 5 个概念

  概念          一句话解释
  ------------- -----------------------------------------------
  Tensor        用于表示多维数值数据的核心数据结构
  PyTorch       提供 Tensor、算子和模型执行能力的机器学习框架
  `nn.Module`   PyTorch 中组织模型组件的基础类
  Forward       输入数据经过模型计算得到输出的过程
  Device        Tensor 或计算所使用的设备，例如 CPU、CUDA GPU

------------------------------------------------------------------------

## 1.11 课后练习

建议先独立回答，再运行代码验证。

### 基础题

**1. Python 写的 AI 程序为什么仍然可以很快？**

参考思路：区分 Python 控制逻辑与底层 C++/CUDA 数值计算。

**2. PyTorch 和 Python 是什么关系？**

参考思路：Python 是编程语言，PyTorch 是可从 Python
使用的机器学习框架，同时包含底层实现。

**3. Tensor 的 Shape `[3, 4]` 表示什么？**

参考思路：二维 Tensor，有 3 行、每行 4 个元素。

**4. `a * b` 和 `a @ b` 有什么区别？**

参考思路：逐元素乘法与矩阵乘法。

**5. `model.eval()` 和 `torch.inference_mode()` 有什么区别？**

参考思路：前者切换模块行为，后者控制自动求导相关机制。

### 进阶题

**6. 为什么把 Tensor 放到 GPU 上，并不保证程序一定更快？**

参考思路：数据传输、Kernel 启动、同步开销、任务规模。

**7. 为什么大型 AI 框架会同时使用 Python、C++ 和 CUDA？**

参考思路：开发效率、抽象能力、执行性能和硬件控制能力之间的权衡。

**8. 一个输入 Shape 为 `[3, 4]` 的 Tensor 经过 `nn.Linear(4, 8)`
后，输出 Shape 是什么？为什么？**

参考答案：`[3, 8]`。最后一个维度从 4 映射为 8，前面的 Batch
维度保持不变。

### 实践题

独立完成以下修改：

-   把实验模型改成三层线性层。
-   在中间加入 ReLU。
-   将输入 Batch 改为 16。
-   打印每层输出的 Shape。
-   如果有 GPU，尝试把模型和输入迁移到 CUDA。

------------------------------------------------------------------------

## 1.12 本章验收标准

完成以下检查后，再进入第 2 章。

-   [ ] 能解释 Python、PyTorch、C++、CUDA 的分工。
-   [ ] 能创建和操作 PyTorch Tensor。
-   [ ] 能解释 Shape、Dtype、Device。
-   [ ] 能区分逐元素乘法和矩阵乘法。
-   [ ] 能定义一个 `nn.Module` 模型。
-   [ ] 能解释 `forward()` 的作用。
-   [ ] 能运行本章完整实验。
-   [ ] 能解释 CPU 与 GPU 之间的数据迁移。
-   [ ] 能回答至少 6 道课后练习题。

------------------------------------------------------------------------

## 1.13 下一章预告：Tensor 张量计算

第 1 章解决的是"如何使用 Python 和 PyTorch 编写并执行模型"。

第 2 章将进一步解决：

**模型中的数据究竟是什么形状？它们在内存中如何布局？矩阵计算又是如何完成的？**

下一章重点学习：

-   Scalar、Vector、Matrix、Tensor
-   Shape、Dimension、Dtype
-   Stride 与 Contiguous
-   Reshape、View、Transpose
-   矩阵乘法与 Batch 矩阵乘法
-   Broadcasting
-   CPU Tensor 与 GPU Tensor 的存储和访问

这些知识将直接用于理解 Transformer 的 Q、K、V 张量，以及后续 KV Cache
的内存布局。

**第 1 章结束。**
