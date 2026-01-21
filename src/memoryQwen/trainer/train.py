import sys
import os
import argparse
from dataclasses import dataclass, field
from typing import Optional, List

# Add project root to sys.path to resolve 'src' imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

from datasets import load_dataset, concatenate_datasets
from accelerate import Accelerator
from accelerate.utils import set_seed
import math
import random
from transformers import (
    AutoTokenizer,
    get_scheduler,
    DataCollatorForLanguageModeling,
)
from torch.optim import AdamW
from src.model.memory_augmented_qwen import MemoryAugmentedQwen

@dataclass
class TrainingConfig:
    model_name: str = "/app/weights/Qwen3-4B-Instruct-2507"
    memory_size: int = 256
    input_dim: int = 2560
    hidden_dim: int = 2560
    max_length: int = 10240
    batch_size: int = 1
    epochs: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    gradient_accumulation_steps: int = 4
    checkpoint_dir: str = "/app/memoryLLM/weights/qwen_titan_checkpoints"
    dataset_names: List[str] = field(default_factory=lambda: ["/app/train_data/Multi-Doc-QA-Chinese"])
    logging_dir: str = "/app/memoryLLM/qwen_titan_logs"
    seed: int = 42
    save_steps: int = 500
    eval_steps: int = 500
    num_workers: int = 4
    gradient_checkpointing: bool = False

def parse_args():
    parser = argparse.ArgumentParser(description="Train Memory Augmented Qwen")
    
    # Use defaults from TrainingConfig, but allow overrides
    defaults = TrainingConfig()
    
    parser.add_argument("--model_name", type=str, default=defaults.model_name)
    parser.add_argument("--memory_size", type=int, default=defaults.memory_size)
    parser.add_argument("--input_dim", type=int, default=defaults.input_dim)
    parser.add_argument("--hidden_dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--max_length", type=int, default=defaults.max_length)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--learning_rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight_decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup_steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=defaults.gradient_accumulation_steps)
    parser.add_argument("--checkpoint_dir", type=str, default=defaults.checkpoint_dir)
    parser.add_argument("--dataset_names", nargs="+", default=defaults.dataset_names)
    parser.add_argument("--logging_dir", type=str, default=defaults.logging_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--save_steps", type=int, default=defaults.save_steps)
    parser.add_argument("--eval_steps", type=int, default=defaults.eval_steps)
    parser.add_argument("--num_workers", type=int, default=defaults.num_workers)
    parser.add_argument("--gradient_checkpointing", action="store_true")

    args = parser.parse_args()
    return TrainingConfig(**vars(args))


def load_and_preprocess_data(tokenizer, config: TrainingConfig):
    """
    Loads and concatenates the specified datasets and tokenizes them.
    Uses DataCollator for dynamic padding during training.
    """
    loaded_datasets = []
    for ds_name in config.dataset_names:
        try:
            # Load streaming if possible for large datasets, but here we keep it simple as requested
            # Use 'train' split by default
            ds = load_dataset(ds_name, 'old', split="train")
            print(f"Loaded {ds_name}: {len(ds)} examples")
            loaded_datasets.append(ds)
        except Exception as e:
            print(f"Could not load dataset {ds_name}: {e}")
            continue

    if not loaded_datasets:
        raise ValueError("No datasets could be loaded.")

    combined_dataset = concatenate_datasets(loaded_datasets)

    # Simple split for train/val
    split_dataset = combined_dataset.train_test_split(test_size=0.05, seed=config.seed)
    train_ds = split_dataset["train"]
    val_ds = split_dataset["test"]

    def tokenize_function(examples):
        flat_example = [e["content"] for data_list in examples["positive_doc"] + examples["negative_doc"] for e in data_list]
        return tokenizer(
            flat_example,
            truncation=True,
            max_length=config.max_length,
            # No padding here! We pad dynamically in the collator
        )

    # Tokenize
    with os.popen('nproc') as f:
        num_proc = int(f.read().strip())
    
    tokenized_train = train_ds.map(
        tokenize_function, 
        batched=True, 
        remove_columns=train_ds.column_names,
        num_proc=min(num_proc, config.num_workers)
    )
    tokenized_val = val_ds.map(
        tokenize_function, 
        batched=True, 
        remove_columns=val_ds.column_names,
        num_proc=min(num_proc, config.num_workers)
    )

    return tokenized_train, tokenized_val


def train_model():
    config = parse_args()
    
    # Initialize Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="all",
        project_dir=config.logging_dir
    )
    
    # Logging
    accelerator.init_trackers("memory_augmented_qwen", config=vars(config))
    if accelerator.is_main_process:
        print("Training Configuration:")
        for key, value in vars(config).items():
            print(f"  {key}: {value}")
        os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Set seed
    set_seed(config.seed)

    # Prepare tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    except Exception:
        # Fallback if local path fails, try hub or another model
        print(f"Warning: Could not load tokenizer from {config.model_name}. Using 'Qwen/Qwen2.5-Coder-3B-Instruct' as fallback/reference.")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-3B-Instruct")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load data
    train_dataset, val_dataset = load_and_preprocess_data(tokenizer, config)

    # Data Collator for dynamic padding
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=data_collator,
        num_workers=config.num_workers,
        pin_memory=True
    )

    # Initialize Model
    model = MemoryAugmentedQwen(
        model_name=config.model_name,
        memory_size=config.memory_size,
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim
    )

    if config.gradient_checkpointing:
        model.qwen_model.gradient_checkpointing_enable()

    # Optimizer & Scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    num_training_steps = len(train_loader) * config.epochs
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=num_training_steps,
    )

    # Prepare with Accelerator
    model, optimizer, train_loader, val_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, lr_scheduler
    )

    # Training Loop
    global_step = 0
    start_time = time.time()
    
    model.train()
    for epoch in range(config.epochs):
        total_loss = 0.0
        
        progress_bar = tqdm(
            train_loader, 
            desc=f"Epoch {epoch + 1}/{config.epochs}", 
            disable=not accelerator.is_local_main_process
        )
        
        # src/trainer/train.py (Line 295)
        if global_step % config.save_steps == 0:
            save_path = os.path.join(config.checkpoint_dir, f"checkpoint-{global_step}")
            accelerator.save_state(save_path)
            accelerator.print(f"Saved checkpoint to {save_path}")

        for step, batch in enumerate(progress_bar):
            with accelerator.accumulate(model):
                # Forward pass
                # Note: DataCollatorForLanguageModeling creates 'labels' automatically which are same as input_ids
                # But MemoryAugmentedQwen expects 'labels' argument to compute loss internally
                logits, loss, surprise = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                # MemoryAugmentedQwen returns (logits, loss, surprise)

                accelerator.backward(loss)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1

                # Logging
                log_metrics = {"train_loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0]}
                if surprise is not None:
                    if isinstance(surprise, torch.Tensor):
                        log_metrics["surprise"] = surprise.mean().item()
                    else:
                        log_metrics["surprise"] = surprise
                
                accelerator.log(log_metrics, step=global_step)

                if global_step % 10 == 0:
                    accelerator.log({"train_loss": loss.item(), "lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                    progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

                # Evaluation
                if global_step % config.eval_steps == 0:
                    model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for val_batch in val_loader:
                            val_out = model(
                                input_ids=val_batch["input_ids"],
                                attention_mask=val_batch["attention_mask"],
                                labels=val_batch["labels"]
                            )
                            val_loss += val_out[1].item()

                    avg_val_loss = val_loss / len(val_loader)
                    accelerator.print(f"\nStep {global_step} | Val Loss: {avg_val_loss:.4f}")
                    accelerator.log({"val_loss": avg_val_loss}, step=global_step)
                    model.train()

                # Save Checkpoint
                if global_step % config.save_steps == 0:
                    save_path = os.path.join(config.checkpoint_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    accelerator.print(f"Saved checkpoint to {save_path}")

            total_loss += loss.item()

        # End of epoch logging
        avg_loss = total_loss / len(train_loader)
        accelerator.print(f"Epoch {epoch + 1} finished | Avg Train Loss: {avg_loss:.4f}")
        accelerator.log({"epoch_loss": avg_loss}, step=global_step)

    # Save final model
    accelerator.wait_for_everyone()
    unwrapped_model = accelerator.unwrap_model(model)
    # Save the state dict or use save_pretrained if supported
    # Since MemoryAugmentedQwen wraps a Qwen model, we might want to save the qwen model and memory separately or together
    # Here we save the whole state dict for simplicity
    torch.save(unwrapped_model.state_dict(), os.path.join(config.checkpoint_dir, "final_model.pt"))
    
    accelerator.end_training()
    print(f"Training complete! Model saved to {config.checkpoint_dir}.")


# 7. Execute the training process (if run as script)
if __name__ == "__main__":
    train_model()