import torch
import torch.nn as nn
from .memory import NeuralMemory

class MemoryAugmentedLLM(nn.Module):
    def __init__(self, vocab_size, dim, depth, heads, memory_dim):
        super().__init__()
        self.dim = dim
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 1024, dim)) # Simple absolute pos emb
        
        # Neural Memory Module
        self.memory = NeuralMemory(input_dim=dim, memory_dim=memory_dim)
        
        # Gating mechanism to fuse memory
        self.memory_gate = nn.Sequential(
            nn.Linear(dim + memory_dim, dim),
            nn.Sigmoid()
        )
        
        # Standard Transformer Decoder Layers
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=dim, nhead=heads, batch_first=True)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)
        
    def forward(self, input_ids, memory_state=None):
        """
        Args:
            input_ids: [Batch, SeqLen]
            memory_state: Previous state of the neural memory
        """
        B, T = input_ids.shape
        
        x = self.token_emb(input_ids) + self.pos_emb[:, :T, :] # [B, T, Dim]
        
        # 1. Access Memory
        # The memory module processes the sequence and updates itself
        # retrieved_mem: [B, T, MemDim]
        # next_memory_state: Dict of final weights
        retrieved_mem, next_memory_state, surprise = self.memory(x, state=memory_state)
        
        # 2. Fuse Memory into Context
        # Simple Gating: x' = x + Gate(x, mem) * mem_projected? 
        # Or concatenation + projection.
        # Here we just concatenate for the gate calculation, but how to combine dimensions?
        # Let's project memory to dim first or assume memory_dim=dim
        # For simplicity, let's assume fusion happens before transformer layers
        # or as an additional input to layers.
        
        # Let's project retrieved memory to model dim if needed
        # We'll just concat and project back to Dim for simplicity in this demo
        combined = torch.cat([x, retrieved_mem], dim=-1)
        gate = self.memory_gate(combined) # [B, T, Dim]
        
        # Assuming retrieved_mem has been projected to Dim inside Memory or we project here
        # Let's add a projection in integration if dims mismatch. 
        # In memory.py value_proj maps to memory_dim.
        # Let's assume memory_dim == dim for this example, or we need a proj layer.
        if retrieved_mem.shape[-1] != self.dim:
            # Add a projection if needed (omitted for brevity, assuming dim match)
            pass
            
        x_augmented = x + gate * retrieved_mem # Residual connection from memory
        
        # 3. Transformer Processing
        # Standard causal mask
        mask = torch.triu(torch.ones(T, T) * float('-inf'), diagonal=1).to(x.device)
        
        out = x_augmented
        for layer in self.layers:
            out = layer(out, tgt_mask=mask)
            
        out = self.norm(out)
        logits = self.head(out)
        
        return logits, next_memory_state, surprise
