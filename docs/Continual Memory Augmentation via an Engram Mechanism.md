# 基于 Engram 机制的 MiniMind 可持续记忆增强实验研究

## 摘要
Knowledge updating in large language models is commonly achieved through full-model fine-tuning or cross-layer parameter injection. While effective, these strategies often incur high optimization cost, broad side effects, and severe catastrophic forgetting. Building on the memory decoupling idea of DeepSeek Engram, we propose a parameter-efficient post-hoc knowledge updating framework that freezes the backbone LLM and updates only the Engram memory component. This design enables controllable fact injection while preserving the stability of core language capabilities. We formulate an Engram-targeted objective that combines edit accuracy, locality regularization, and fidelity preservation, improving target fact correction while limiting unintended drift on unrelated knowledge. To support realistic multi-round updates, we further introduce a sequential update protocol with lightweight replay, which mitigates cross-edit interference and improves long-horizon robustness. We conduct systematic evaluations on single-fact editing, compositional knowledge updating, and continual knowledge injection, and compare against full fine-tuning, LoRA-based adaptation, and representative model editing methods. Results show that Engram-only updating achieves comparable or stronger edit effectiveness and generalization than strong baselines, while consistently improving locality, forgetting control, and computational efficiency. Our analysis suggests that transferring knowledge plasticity from backbone parameters to a dedicated memory module provides a practical path toward sustainable, reversible, and low-cost knowledge maintenance for LLMs.


---

## 1. 引言
大语言模型在通用知识上表现优异，但在“会话期新增知识”“小样本个性偏好”“增量事实注入”方面仍存在显著局限。传统全参数微调成本高、更新慢，且易引发灾难性遗忘。为此，本项目探索一种“主干冻结 + 外挂记忆模块”的路线：在模型部分层引入 Engram 记忆结构，并通过参数高效方式对记忆相关参数进行快速适配。

与仅依赖上下文拼接不同，该系统支持对输入序列构造可学习记忆条目，并在后续前向中通过门控机制主动召回，具备“写入—存储—检索—融合”的闭环能力。本文重点贡献如下：

1. 在 MiniMind Transformer Block 内实现 Engram 模块注入，并与注意力/FFN结构兼容；
2. 提出“静态哈希嵌入 + 动态记忆参数表”双路记忆表示；
3. 提供 LoRA 化记忆投影层，支持低成本在线记忆优化；
4. 实现可复现的交互式在线记忆流程与消融实验开关。

---

