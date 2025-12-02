import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, IterableDataset
import numpy as np
from model import MemoryAugmentedLLM

# --- 1. Synthetic Dataset: Associative Recall ---
class AssociativeRecallDataset(IterableDataset):
    """
    Generates sequences where the model must recall a value associated with a key
    seen earlier in the sequence.
    
    Format: k1 v1, k2 v2, ..., query_k1 -> predict v1
    """
    def __init__(self, vocab_size, seq_len, num_samples=10000):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples

    def __iter__(self):
        for _ in range(self.num_samples):
            # Generate random tokens
            seq = torch.randint(0, self.vocab_size, (self.seq_len,))
            
            # Insert a key-value pair at the beginning
            key = torch.randint(0, self.vocab_size, (1,)).item()
            value = torch.randint(0, self.vocab_size, (1,)).item()
            
            # Place KV pair early in the sequence
            seq[10] = key
            seq[11] = value
            
            # Query the key at the end
            seq[-2] = key
            # The target at the last position should be 'value'
            target_val = value
            
            # Prepare inputs and targets
            # Input: seq[:-1]
            # Target: seq[1:]
            x = seq[:-1]
            y = seq[1:].clone()
            
            # We only care about the loss at the retrieval position (last token)
            # for the 'Recall' metric, but we train on all for LM.
            # Let's train on all for valid LM behavior.
            
            yield x, y

# --- 2. Training Loop ---
def train():
    # Hyperparameters
    VOCAB_SIZE = 1000
    DIM = 128
    DEPTH = 4
    HEADS = 4
    MEMORY_DIM = 128
    SEQ_LEN = 256
    BATCH_SIZE = 32
    LR = 1e-3
    EPOCHS = 5
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize Model
    model = MemoryAugmentedLLM(
        vocab_size=VOCAB_SIZE,
        dim=DIM,
        depth=DEPTH,
        heads=HEADS,
        memory_dim=MEMORY_DIM
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    # Data
    dataset = AssociativeRecallDataset(VOCAB_SIZE, SEQ_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE)
    
    print("Starting training...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        total_surprise = 0
        steps = 0
        
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            # Note: We start with a fresh memory state for each batch in this simple setup
            logits, _, surprise = model(x) 
            
            # Reshape for loss: [B, T, Vocab] -> [B*T, Vocab]
            loss = criterion(logits.view(-1, VOCAB_SIZE), y.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_surprise += surprise.mean().item()
            steps += 1
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1} | Step {batch_idx} | Loss: {loss.item():.4f} | Avg Surprise: {surprise.mean().item():.4f}")
        
        avg_loss = total_loss / steps
        avg_surprise = total_surprise / steps
        print(f"=== Epoch {epoch+1} Finished === Loss: {avg_loss:.4f} | Surprise: {avg_surprise:.4f}")

    # --- 3. Simple Evaluation ---
    print("\nRunning Evaluation on Associative Recall...")
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        # Create a specific test case
        # K=10, V=20 at pos 5. Query 10 at pos 50.
        test_seq = torch.randint(0, VOCAB_SIZE, (1, 64)).to(device)
        test_seq[0, 5] = 10
        test_seq[0, 6] = 20 # The value to remember
        test_seq[0, -1] = 10 # Query
        
        logits, _, _ = model(test_seq)
        pred = logits[0, -1].argmax().item()
        
        print(f"Input Sequence Key: 10, Value: 20")
        print(f"Query at end: 10")
        print(f"Model Prediction: {pred}")
        
        if pred == 20:
            print("SUCCESS: Model successfully recalled the value from memory!")
        else:
            print("FAILURE: Model failed to recall.")

if __name__ == "__main__":
    train()