from dataclasses import dataclass
from typing import Optional


@dataclass
class Qwen3MemoryConfig:
    """Configuration for Qwen-3 with Memory-As-Layer (MAL).

    Note: This is a lightweight stand-in for an official 🤗 Transformers
    `PretrainedConfig`. For the purposes of prototyping and unit tests, a
    minimal dataclass is sufficient. If you plan to load pretrained weights
    through `transformers`, consider inheriting from `PretrainedConfig`.
    """

    hidden_size: int = 1024
    memory_hidden_size: Optional[int] = None  # falls back to hidden_size
    memory_slots: int = 128  # number of memory vectors
    memory_num_layers: int = 2
    surprise_decay: float = 0.9  # EMA decay for memory updates

    # Titans-style MAL extras
    surprise_beta: float = 0.99  # momentum coefficient for running surprise
    forget_lambda: float = 1e-3   # weight-decay (forget) applied to memory

    # Misc.
    vocab_size: int = 32000

    def __post_init__(self):
        # infer defaults
        if self.memory_hidden_size is None:
            self.memory_hidden_size = self.hidden_size

        # validation guards
        if not 0.0 < self.surprise_decay < 1.0:
            raise ValueError("surprise_decay must be in (0, 1)")

        if self.memory_hidden_size != self.hidden_size:
            # Basic prototype supports matching dims only – relax later.
            raise ValueError(
                "memory_hidden_size must equal hidden_size in the current implementation."
            ) 