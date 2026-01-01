#
# TODO:
#   - extend MistralConfig and move the arguments to the config object
#   - integrate into transformers by adding to models/ and submit pull request
#

import torch
import warnings
import torch.nn as nn
from typing import Optional, Tuple
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3RMSNorm
)
from src.memory.neural_memory import NeuralMemory


class MemoryAugmentedQwen(nn.Module):
    """
    A demonstration model that:
      1. Uses LlamaForCausalLM as the base for language modeling.
      2. Injects a custom memory module into the forward pass.
      3. Applies multi-head self-attention or cross-attention
         to combine memory output with the base LLM hidden states.

    For a code assistant, we typically train on a next-token prediction objective
    (i.e., causal language modeling).

    """

    def __init__(self, model_name, memory_size, input_dim, hidden_dim):
        super(MemoryAugmentedQwen, self).__init__()
        # Load the model in "transformers" style with a language modeling head
        self.qwen_model = Qwen3ForCausalLM.from_pretrained(model_name)

        # Freeze some layers if you have limited GPU memory, or want to fine-tune partially
        for param in self.qwen_model.model.parameters():
            param.requires_grad = False

        self.memory_module = NeuralMemory(memory_size, input_dim, hidden_dim)

        # This extra attention block is optional.
        # If you want to combine the memory output with the original hidden states,
        # you can add a MultiHeadAttention or cross-attention layer.
        self.memory_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )

    def forward(self, input_ids, attention_mask=None, labels=None
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Causal language modeling forward pass:
         1. Obtain hidden states from the LlamaForCausalLM (without final LM head).
         2. Pass hidden states through the memory module.
         3. (Optional) Merge memory output with original hidden states.
         4. Use the final language modeling head to compute logits.
        """
        # Step 1: Qwen forward pass to get hidden states
        outputs = self.qwen_model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,    # Not using cache for training
        )
        # hidden_states shape: (batch, seq_len, hidden_dim)
        hidden_states = outputs.last_hidden_state

        # Step 2: Pass through memory module
        memory_augmented, surprise = self.memory_module(hidden_states)
        print(surprise)
        # shape: (batch, seq_len, hidden_dim)

        # Step 3: Optionally combine memory_augmented with original hidden_states via attention
        combined_output, _ = self.memory_attention(
            query=hidden_states,
            key=memory_augmented,
            value=memory_augmented,
            need_weights=False,
        )
        # shape: (batch, seq_len, hidden_dim)

        # Step 4: Pass combined output through Qwen's final language modeling head
        # Qwen3ForCausalLM expects to handle final logits by using
        # self.qwen_model.lm_head(...) on the final hidden states.
        # We'll do that ourselves to keep it explicit:
        logits = self.qwen_model.lm_head(combined_output)

        loss = None
        if labels is not None:
            # Shift labels appropriately for causal LM (the standard huggingface approach)
            # Usually, we shift inputs so that tokens predict the next token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # We compute standard cross-entropy for language modeling
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

        return logits, loss

