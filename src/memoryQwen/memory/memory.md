`NeuralMemory` 实现了一种基于**神经网络权重的记忆机制**。与传统的基于缓存（KV Cache）或隐藏状态（Hidden State）的记忆不同，`NeuralMemory` 通过实时更新一个内部 MLP（多层感知机）的权重来存储信息。

以下是 `NeuralMemory` 的架构、记忆更新（Store）和记忆检索（Retrieve）逻辑的详细描述：

### 1. 整体架构 (Architecture)

`NeuralMemory` 的核心思想是**元学习（Meta-learning）**：它包含一个内部的“记忆模型”（Memory Model），通常是一个 MLP。主模型不直接存储历史信息，而是学习如何通过梯度下降来更新这个记忆模型的权重，从而将历史信息“编码”进权重中。

*   **Memory Model (`self.memory_model`)**: 这是一个小型的神经网络（默认为 `MemoryMLP`），它的权重 $W$ 即为当前的记忆状态。
*   **输入/输出**: 模块接收输入序列，输出检索到的记忆，并输出更新后的记忆状态。
*   **关键组件**:
    *   `to_queries`, `to_keys`, `to_values`: 用于将输入投影为查询、键和值。
    *   `to_adaptive_step`: 生成自适应学习率。
    *   `to_decay_factor`: 生成遗忘门（衰减因子）。
    *   `to_momentum`: 生成动量项。
    *   `assoc_scan`: 关联扫描（Associative Scan）模块，用于高效并行地计算权重的累积更新。

### 2. 更新记忆逻辑 (Store Memories)

记忆更新发生在 `store_memories` 方法中。它的目标是根据当前输入调整记忆模型的权重。

过程如下：
1.  **生成训练数据**:
    *   从输入序列 $X$ 生成 **Keys ($K$)** 和 **Values ($V$)**。
    *   从输入生成 **自适应学习率 ($\eta$)**、**衰减因子 ($\gamma$)** 和 **动量参数**。
2.  **计算梯度 ("Surprise")**:
    *   将当前的记忆模型视为一个函数 $f(K; W)$。
    *   计算预测值与目标值 $V$ 之间的损失（通常是 MSE Loss）。
    *   计算损失相对于权重 $W$ 的梯度 $\nabla W$。代码中称这个负梯度为 "surprise"（惊喜），代表了当前记忆模型无法解释的新信息。
    *   使用了 `torch.func.vmap` 和 `grad` 来高效计算每个样本的梯度。
3.  **应用动量和衰减 (Momentum & Decay)**:
    *   不仅仅是简单的 SGD 更新，它引入了动量和学习到的遗忘机制。
    *   使用 **Associative Scan** (并行前缀扫描) 来高效地并行计算整个序列的权重更新轨迹。这使得模型不需要按时间步串行循环，而是可以并行处理整个序列。
    *   公式逻辑近似为：$W_t = \gamma_t \cdot W_{t-1} - \eta_t \cdot (\text{Momentum}(\nabla W_t))$。
4.  **更新权重**:
    *   最终得到序列中每个时间步对应的权重状态 $W_t$。

### 3. 检索记忆逻辑 (Retrieve Memories)

记忆检索发生在 `retrieve_memories` 方法中。它的目标是利用更新后的权重从记忆模型中提取信息。

过程如下：
1.  **生成查询 (Queries)**:
    *   从输入序列 $X$ 生成 **Queries ($Q$)**。
2.  **函数式调用 (Functional Call)**:
    *   使用 `torch.func.functional_call`。这是一个无状态调用的方式。
    *   它将 `store_memories` 阶段计算出的**更新后的权重轨迹** ($W_t$) 作为参数传入记忆模型。
    *   执行 $Output = f(Q; W_t)$。这意味着每个时间步的查询都是由该时间步（包含之前所有历史信息）的权重来处理的。
3.  **后处理**:
    *   输出经过 LayerNorm、Gating（门控）和 Head Merging（多头合并）处理，得到最终的记忆输出。

### 总结

`NeuralMemory` 的工作流程可以概括为：
1.  **看 (Store)**: 观察输入数据，计算它与当前记忆的偏差（梯度），并据此并行地更新神经网络的权重。
2.  **想 (Retrieve)**: 用更新后的“大脑”（权重）去处理当前的查询，产生输出。

这种架构允许模型在处理长序列时，通过不断微调内部参数来压缩和存储上下文信息，而不需要像 Transformer 那样维护巨大的 KV Cache。