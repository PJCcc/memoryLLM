from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


# Long Term Memory Layer
class LongTermMemory(nn.Module):
    """
    Implements a simple long-term memory layer that retains learned information.

    Parameters:
        units (int): Number of units in the layer.
        activation (nn.Module): Activation function to use (default: SiLU).
    """

    def __init__(self, units, activation=None):
        super(LongTermMemory, self).__init__()
        self.units = units
        self.activation = activation if activation is not None else nn.SiLU()

        self.fc1 = nn.Linear(units, units)
        self.fc2 = nn.Linear(units, units * 2)
        self.fc3 = nn.Linear(units * 2, units)

        # Test time Trainable memory state
        self.memory_state = nn.Parameter(torch.empty(1, units))
        nn.init.xavier_uniform_(self.memory_state)

    def __call__(self, inputs):
        """
        Forward pass of the Long-Term Memory layer.

        Parameters:
            inputs (Tensor): Input tensor.

        Returns:
            Tensor: Processed output incorporating memory state.
        """
        x = self.fc1(inputs)
        x = self.activation(x)

        x = self.fc2(x)
        x = self.activation(x)

        x = self.fc3(x)
        x = self.activation(x)

        x = x * self.memory_state  # Element-wise multiplication with memory state

        return x


# Complete Memory Implementation
class NeuralMemory(nn.Module):
    """
    Implements a memory mechanism combining a long-term memory layer with persistent memory.

    Parameters:
        embedding_dim (int): Dimensionality of embeddings.
        activation (nn.Module): Activation function to use (default: SiLU).
    """

    def __init__(self, embedding_dim, activation=None, lr_alpha=0.1, forgetting_factor=0.01):
        super(NeuralMemory, self).__init__()
        self.embedding_dim = embedding_dim
        # self.sequence_length = sequence_length
        self.activation = activation if activation is not None else nn.SiLU()

        # Query transformation layer
        self.LMWq = nn.Linear(embedding_dim, embedding_dim, bias=False)

        # Long-term memory module
        self.LM = LongTermMemory(embedding_dim, activation=self.activation)

        # Persistent memory layer
        # self.persistent_memory = nn.Linear(embedding_dim, embedding_dim)

        # 动量张量，用于累加“过去惊喜”
        # 这里只演示一个简单的张量，实际中可对每层参数都加动量
        self.momentum_buffer = None
        # 用于存储可学习的“数据依赖”学习率或门控，这里做简单演示
        self.lr_alpha = lr_alpha  # 学习率
        self.forgetting_factor = forgetting_factor

    def forward(self, inputs):
        """
        Forward pass through the Memory module.

        Parameters:
            inputs (Tensor): Input tensor.

        Returns:
            Tensor: Concatenated output of transformed inputs, long-term memory, and persistent memory.
        """
        # Apply query transformation
        x = self.LMWq(inputs)
        x = self.activation(x)

        # Pass through long-term memory layer
        x = self.LM(x)

        # Persistent memory
        # persistent_mem = self.persistent_memory(inputs)

        # Concatenate input, long-term memory output, and persistent memory along the last axis
        return torch.cat([inputs, x], dim=-1)

    def update_memory(self, x, target=None):
        """
        训练阶段：给定当前输入 x (以及可选的 target)，计算惊喜度量并更新权重。
        这里只做一次简单的前向+后向流程示例，会用到 self.forgetting_factor 做权重衰减。
        """
        # 让模型对 x 做一个简单预测，然后与 target 做个损失 (如 MSE)
        # 这里演示: target 与 x 的维度相同
        if target is None:
            target = torch.zeros_like(x)

        # 1. forward
        pred = self.forward(x)
        loss = F.mse_loss(pred, target)

        # 2. 计算梯度 (momentary surprise)
        grads = torch.autograd.grad(loss, self.parameters(), retain_graph=True, create_graph=False)

        # 3. 如果还没有 momentum_buffer，就初始化
        if self.momentum_buffer is None:
            self.momentum_buffer = [torch.zeros_like(p) for p in self.parameters()]

        # 4. 更新动量 (past surprise + momentary surprise)
        with torch.no_grad():
            for (param, g, m_buf) in zip(self.parameters(), grads, self.momentum_buffer):
                # 更新动量
                m_buf.mul_(0.9).add_(g)  # 0.9 是一个动量超参，用于演示

            # 5. 使用 (动量) 更新参数 + 遗忘机制
            for param, m_buf in zip(self.parameters(), self.momentum_buffer):
                # 遗忘机制：相当于 weight decay
                param.data.mul_(1 - self.forgetting_factor)
                # 加上基于动量的更新
                param.data.add_(-self.lr_alpha, m_buf)

        return loss.item()

# class NeuralMemory(nn.Module):
#     """
#     A custom memory module that maintains a persistent buffer (`self.memory`)
#     and attempts to incorporate it into the forward pass of the LLM.
#
#     This is a *demo* approach and may not be fully differentiable
#     if we perform in-place or no_grad() updates. For large-scale usage,
#     a more sophisticated method is recommended.
#     """
#
#     def __init__(self, memory_size, input_dim, hidden_dim):
#         super(NeuralMemory, self).__init__()
#         # We'll store memory as a non-parameter buffer. If you want it to be trainable,
#         # consider nn.Parameter, but be mindful of in-place ops.
#         self.register_buffer("memory", torch.zeros(memory_size, hidden_dim))
#
#         # Learnable projections for converting from the model's hidden states
#         # into the memory space, and back out.
#         self.input_proj = nn.Linear(input_dim, hidden_dim)
#         self.output_proj = nn.Linear(hidden_dim, hidden_dim)
#
#     def forward(self, hidden_states):
#         """
#         Args:
#             hidden_states: (batch, seq_len, hidden_dim) from the LLM.
#
#         Returns:
#             A memory-augmented representation, also shape (batch, seq_len, hidden_dim).
#         """
#         # Project the hidden states into memory space
#         # shape: (batch, seq_len, hidden_dim)
#         x_proj = self.input_proj(hidden_states)
#
#         # We'll compute a simple 'surprise' measure w.r.t. our persistent memory
#         # memory: (memory_size, hidden_dim)
#         # We expand memory to match the batch+seq dims for a quick L2 measure
#         mem_expanded = self.memory.unsqueeze(0).unsqueeze(0)
#         # shape: (1, 1, memory_size, hidden_dim)
#         mem_expanded = mem_expanded.expand(
#             x_proj.size(0), x_proj.size(1), self.memory.size(0), self.memory.size(1)
#         )
#         x_expanded = x_proj.unsqueeze(2).expand_as(mem_expanded)
#         # shape: (batch, seq_len, memory_size, hidden_dim)
#
#         # L2 norm difference along hidden_dim => (batch, seq_len, memory_size)
#         difference = (x_expanded - mem_expanded).pow(2).sum(-1).sqrt()
#
#         # 'surprise' is the average difference across memory slots
#         # shape: (batch, seq_len, 1)
#         surprise = difference.mean(dim=-1, keepdim=True)
#
#         # In this simplistic approach, we update memory outside gradient flow
#         # by taking a running average with the mean of x_proj.
#         with torch.no_grad():
#             x_mean = x_proj.mean(dim=(0, 1))  # shape: (hidden_dim,)
#             self.memory.data = 0.9 * self.memory.data + 0.1 * x_mean
#
#         # Integrate 'surprise' into x_proj to produce an output
#         out = x_proj + surprise
#         out = self.output_proj(out)
#         return out, surprise


# class NeuralMemory(nn.Module):
#     """Titans-style Memory-As-Layer (MAL).
#
#     • Maintains a learnable memory matrix \(M \in \mathbb{R}^{S \times H}\).
#     • Computes *surprise* (cosine dissimilarity) and keeps an **exponential
#       moving average** of surprise (momentum `beta`).
#     • Derives a gating coefficient \(\alpha=\sigma(\text{momentum})\) used
#       to blend new information into memory.
#     • Applies a small learnable projection `g_θ` before writing (increases
#       capacity).
#     • Applies a lightweight forget / weight-decay to the whole memory at every
#       step (parameter `forget_lambda`).
#     """
#
#     def __init__(
#             self,
#             hidden_size: int = 2560,
#             memory_slots: int = 256,
#             beta: float = 0.99,  # momentum coef for surprise
#             forget_lambda: float = 1e-3,
#     ) -> None:
#         super().__init__()
#         self.hidden_size = hidden_size
#         self.memory_slots = memory_slots
#         self.beta = beta
#         self.forget_lambda = forget_lambda
#
#         # memory matrix
#         self.memory = nn.Parameter(torch.empty(memory_slots, hidden_size))
#         nn.init.kaiming_uniform_(self.memory, a=math.sqrt(5))
#
#         # momentum buffer (scalar)
#         self.register_buffer("running_surprise", torch.tensor(0.0))
#
#         # simple projection network g_θ
#         self.proj = nn.Linear(hidden_size, hidden_size)
#
#     # -------------------------------------------------------------
#     @torch.no_grad()
#     def reset_memory(self):
#         nn.init.kaiming_uniform_(self.memory, a=math.sqrt(5))
#         self.running_surprise.zero_()
#
#     # -------------------------------------------------------------
#     def forward(self, x: torch.Tensor):
#         """Forward through MAL.
#
#         Args:
#             x: (B, T, H)
#         Returns:
#             output   – same shape as x, after adding retrieved memory slot
#             surprise – (B,) tensor
#         """
#         B, T, H = x.shape
#         assert H == self.hidden_size, "hidden dim mismatch"
#
#         # 1. Compute query & surprise
#         q = x.mean(dim=1)  # (B,H)
#         sim = F.cosine_similarity(q.unsqueeze(1), self.memory.unsqueeze(0), dim=-1)  # (B,S)
#         top_idx = sim.argmax(dim=1)  # (B,)
#         mem_vec = self.memory[top_idx]  # (B,H)
#         surprise = 1.0 - sim.gather(1, top_idx.unsqueeze(1)).squeeze(1)  # (B,)
#
#         # 2. Read: fuse
#         out = x + mem_vec.unsqueeze(1)
#
#         # 3. Update running surprise momentum (scalar)
#         mean_surprise = surprise.mean()
#         self.running_surprise.mul_(self.beta).add_((1 - self.beta) * mean_surprise)
#         alpha = torch.sigmoid(self.running_surprise)  # scalar in (0,1)
#
#         # 4. Write: gated EMA into the same slot
#         write_vec = self.proj(q)  # (B,H)
#         with torch.no_grad():
#             self.memory[top_idx] = (1 - alpha) * self.memory[top_idx] + alpha * write_vec
#
#             # 5. Forget gate / weight decay
#             self.memory.mul_(1 - self.forget_lambda)
#
#         # 6. Logging (optional)
#         log_histogram("surprise", surprise.detach())
#
#         return out, surprise
