import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class NeuralMemory(nn.Module):
    """
    Neural Long-Term Memory Module with Surprise-Based Update.
    
    This module acts as a dynamic Key-Value memory where the 'weights' of the 
    network store the information. It updates itself at test time based on 
    the 'surprise' (prediction error) of incoming data.
    """
    def __init__(self, input_dim, memory_dim, learning_rate=1e-2, surprise_threshold=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.memory_dim = memory_dim
        self.learning_rate = learning_rate
        self.surprise_threshold = surprise_threshold
        
        # The memory itself is parameterized by a linear layer (or MLP)
        # M: Key (input_dim) -> Value (memory_dim)
        # We use a separate weight set for 'fast weights' that update per batch/sequence
        self.initial_memory_weights = nn.Parameter(torch.randn(memory_dim, input_dim) * 0.02)
        self.initial_memory_bias = nn.Parameter(torch.zeros(memory_dim))
        
        # Optimizable projections for Key and Value construction from input
        self.key_proj = nn.Linear(input_dim, input_dim)
        self.value_proj = nn.Linear(input_dim, memory_dim)
        
    def forward(self, x, state=None):
        """
        Args:
            x: Input tensor [Batch, SeqLen, Dim]
            state: A dictionary containing current 'fast weights' (theta). 
                   If None, uses initial_memory_weights.
                   
        Returns:
            retrieved_memory: [Batch, SeqLen, MemoryDim]
            new_state: Updated 'fast weights'
            surprise_score: [Batch, SeqLen]
        """
        batch_size, seq_len, _ = x.size()
        
        # Initialize state if not provided
        if state is None:
            state = {
                'weights': self.initial_memory_weights.unsqueeze(0).repeat(batch_size, 1, 1), # [B, MemDim, InDim]
                'bias': self.initial_memory_bias.unsqueeze(0).repeat(batch_size, 1)           # [B, MemDim]
            }
            
        # We process sequence step-by-step to simulate online learning (causal)
        # For efficiency in training, we might use parallel scan or specialized kernels,
        # but here we use a loop for clarity and correctness of the surprise mechanism.
        
        outputs = []
        surprises = []
        
        # Current Fast Weights
        current_W = state['weights'] # [B, Out, In]
        current_b = state['bias']    # [B, Out]
        
        for t in range(seq_len):
            xt = x[:, t, :] # [B, Dim]
            
            # 1. Construct Key and Target Value from input
            # In a real setting, Key might be xt, Value might be xt (Auto-associative)
            # or projected versions.
            k_t = self.key_proj(xt)   # [B, Dim]
            v_target_t = self.value_proj(xt) # [B, MemDim]
            
            # 2. Retrieve (Prediction) using current memory
            # mem_t = W * k + b
            # [B, Out, In] @ [B, In, 1] -> [B, Out, 1]
            mem_t = torch.bmm(current_W, k_t.unsqueeze(2)).squeeze(2) + current_b
            
            # 3. Calculate Surprise (Loss)
            # Loss = MSE(mem_t, v_target_t)
            error = mem_t - v_target_t
            loss = 0.5 * (error ** 2).sum(dim=1) # [B]
            
            # Surprise signal (can be loss itself or gradient norm)
            surprise = loss.detach() # [B]
            
            # 4. Update Memory (Gradient Descent Step)
            # Gradient of Loss w.r.t W and b
            # dL/dmem = error
            # dmem/dW = k_t
            # dL/dW = error * k_t^T
            
            grad_W = torch.bmm(error.unsqueeze(2), k_t.unsqueeze(1)) # [B, Out, 1] @ [B, 1, In] -> [B, Out, In]
            grad_b = error # [B, Out]
            
            # Conditional Update based on Surprise Threshold
            # If surprise is high, we update more (or fixed step). 
            # Here we implement: Update = -lr * grad
            # Optional: Modulate LR by surprise
            
            # We need to be careful with batching: some samples might update, others might not.
            # For simplicity, we update all, but could mask with (surprise > threshold).
            
            # Clone to avoid in-place operation issues with autograd
            new_W = current_W - self.learning_rate * grad_W
            new_b = current_b - self.learning_rate * grad_b
            
            # Store outputs
            outputs.append(mem_t)
            surprises.append(surprise)
            
            # Update state for next step
            current_W = new_W
            current_b = new_b
            
        outputs = torch.stack(outputs, dim=1) # [B, Seq, MemDim]
        surprises = torch.stack(surprises, dim=1) # [B, Seq]
        
        new_state = {
            'weights': current_W,
            'bias': current_b
        }
        
        return outputs, new_state, surprises
