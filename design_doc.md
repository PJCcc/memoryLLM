# 带有惊奇触发神经记忆的 MemoryLLM

## 1. 概述
本项目旨在构建一个端到端的大型语言模型 (LLM)，该模型配备了 **神经长期记忆 (Neural Long-Term Memory)** 模块。其核心创新在于 **惊奇触发更新机制 (Surprise-Triggered Update Mechanism)**，该机制灵感来源于 "Titans" 架构 (2025) 和测试时训练 (test-time training) 的概念。记忆模块在测试时学习记忆数据，仅当输入信息令人“惊奇”（即具有高预测误差或梯度范数）时才更新其权重。

## 2. 模型架构
该模型包含三个主要组件：

### 2.1 核心 Transformer (短期记忆)
- **角色**: 使用标准的自注意力机制 (Self-Attention) 处理即时上下文。
- **结构**: 标准的 Decoder-only Transformer (例如 Llama 类或 GPT 类)。
- **窗口大小**: 有限 (例如 2k - 4k token)。
- **输入**: Token 嵌入 + 位置编码。

### 2.2 神经长期记忆 (LMM)
- **角色**: 存储注意力窗口之外的历史信息。
- **结构**: 一个可学习的神经网络 (例如 Key-Value MLP 或小型 Transformer 层)，其权重 $\theta_M$ 构成了记忆。
- **机制**:
    - **联想记忆**: 将键 $k_t$ 映射到值 $v_t$。
    - **测试时训练**: 权重 $\theta_M$ 在推理过程中进行*在线*更新。

### 2.3 集成 (记忆融合)
我们采用 **记忆作为上下文 (Memory-as-Context, MAC)** 或 **记忆作为门控 (Memory-as-Gate, MAG)** 的方法：
- **检索**: 对于当前输入 $q_t$，记忆模块产生一个记忆向量 $m_t = M_{\theta_t}(q_t)$。
- **融合**: $m_t$ 通过交叉注意力 (Cross-Attention) (将记忆视为额外的键/值) 或门控 ($y_t = \alpha \cdot \text{Attn}(x_t) + (1-\alpha) \cdot m_t$) 注入到核心 Transformer 中。

## 3. 惊奇触发更新机制
记忆更新不是恒定的，而是以新数据的“惊奇”程度为条件。

### 3.1 惊奇度量
惊奇定义为当前记忆无法预测/重构当前输入的能力。
$ \mathcal{L}_{mem} = \| M_{\theta_t}(k_t) - v_t \|^2 $
“惊奇”信号 $S_t$ 可以是损失值本身或梯度的范数：
$ S_t = \mathcal{L}_{mem} \quad \text{or} \quad S_t = \| \nabla_{\theta} \mathcal{L}_{mem} \| $

### 3.2 更新规则
记忆权重 $\theta$ 使用快速优化器 (例如 SGD 或 OGD) 步骤进行更新：
$ \theta_{t+1} = \theta_t - \eta_t \cdot \nabla_{\theta} \mathcal{L}_{mem} $
其中学习率 $\eta_t$ 可以由惊奇信号调节 (例如，仅当 $S_t > \tau$ 时更新，或 $\eta_t \propto S_t$)。

## 4. 训练策略
- **预训练**:
    - 核心 Transformer 和记忆模块的*初始化* (元参数) 在大型语料库上进行端到端训练。
    - **损失**: 标准下一个 Token 预测 (NTP) 损失 + 记忆重构损失 (辅助)。
    - **BPTT**: 使用时间反向传播 (Backpropagation Through Time) 来学习*如何更新*记忆 (元学习)。

- **推理 (测试时)**:
    - 核心 Transformer 权重固定。
    - 记忆模块权重 $\theta_M$ 随着模型处理序列而持续在线更新。

## 5. 实验设计

### 5.1 数据集
1.  **合成联想回忆**:
    - 任务: 给定一系列键值对，查询很久以前看到的键。
    - 指标: 准确率。
2.  **语言建模**:
    - **WikiText-103**: 标准 LM 基准。
    - **PG-19**: 长上下文书籍建模。
    - 指标: 困惑度 (PPL)。
3.  **大海捞针 (Needle In A Haystack)**:
    - 在非常长的上下文中插入一个随机事实，并要求模型检索它。

### 5.2 基线
- **Transformer-XL**: 基于递归的记忆。
- **Standard Llama-2/3**: 没有显式记忆模块。
- **RAG (检索增强生成)**: 使用静态向量数据库。