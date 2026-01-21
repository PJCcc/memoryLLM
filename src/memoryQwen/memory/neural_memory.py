from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .utils import compute_surprise_cosine, log_histogram


class NeuralMemory(nn.Module):
    """
    A custom memory module that maintains a persistent buffer (`self.memory`)
    and attempts to incorporate it into the forward pass of the LLM.

    This is a *demo* approach and may not be fully differentiable
    if we perform in-place or no_grad() updates. For large-scale usage,
    a more sophisticated method is recommended.
    """

    def __init__(self, memory_size, input_dim, hidden_dim):
        super(NeuralMemory, self).__init__()
        # We'll store memory as a non-parameter buffer. If you want it to be trainable,
        # consider nn.Parameter, but be mindful of in-place ops.
        self.register_buffer("memory", torch.zeros(memory_size, hidden_dim))

        # Learnable projections for converting from the model's hidden states
        # into the memory space, and back out.
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: (batch, seq_len, hidden_dim) from the LLM.

        Returns:
            A memory-augmented representation, also shape (batch, seq_len, hidden_dim).
        """
        # Project the hidden states into memory space
        # shape: (batch, seq_len, hidden_dim)
        x_proj = self.input_proj(hidden_states)

        # We'll compute a simple 'surprise' measure w.r.t. our persistent memory
        # memory: (memory_size, hidden_dim)
        # We expand memory to match the batch+seq dims for a quick L2 measure
        mem_expanded = self.memory.unsqueeze(0).unsqueeze(0)
        # shape: (1, 1, memory_size, hidden_dim)
        mem_expanded = mem_expanded.expand(
            x_proj.size(0), x_proj.size(1), self.memory.size(0), self.memory.size(1)
        )
        x_expanded = x_proj.unsqueeze(2).expand_as(mem_expanded)
        # shape: (batch, seq_len, memory_size, hidden_dim)

        # L2 norm difference along hidden_dim => (batch, seq_len, memory_size)
        difference = (x_expanded - mem_expanded).pow(2).sum(-1).sqrt()

        # 'surprise' is the average difference across memory slots
        # shape: (batch, seq_len, 1)
        surprise = difference.mean(dim=-1, keepdim=True)

        # In this simplistic approach, we update memory outside gradient flow
        # by taking a running average with the mean of x_proj.
        with torch.no_grad():
            x_mean = x_proj.mean(dim=(0, 1))  # shape: (hidden_dim,)
            self.memory.data = 0.9 * self.memory.data + 0.1 * x_mean

        # Integrate 'surprise' into x_proj to produce an output
        out = x_proj + surprise
        out = self.output_proj(out)
        return out, surprise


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
