from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_surprise_cosine(x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
    """Cosine-dissimilarity surprise.

    Args:
        x: (B, S, H)
        memory: (M, H)

    Returns:
        surprise per batch element – shape (B,)
    """
    # mean-pool sequence dim -> (B, H)
    query = x.mean(dim=1)  # (B, H)

    # cosine similarity between query and each memory slot -> (B, M)
    sim = F.cosine_similarity(query.unsqueeze(1), memory.unsqueeze(0), dim=-1)
    # we treat 1 - max(sim) as surprise (0 means perfectly recalled)
    max_sim, _ = sim.max(dim=1)
    surprise = 1.0 - max_sim  # (B,)
    return surprise.clamp(min=0.0, max=2.0)


def compute_surprise_gradnorm(
    grad: torch.Tensor, decay: float = 0.9, running_norm: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gradient-norm surprise (simplified).

    Maintains an EMA of gradient norms to estimate surprise as the deviation
    from the running average. The caller is responsible for passing in and
    persisting `running_norm` across steps.
    """
    norm = grad.flatten(1).norm(p=2, dim=1)  # (B,)

    if running_norm is None:
        running_norm = norm.detach()
    else:
        running_norm = decay * running_norm + (1 - decay) * norm.detach()

    surprise = (norm - running_norm).abs()
    return surprise, running_norm


# -----------------------------------------------------------------------------
# Logging helpers
# -----------------------------------------------------------------------------

def log_histogram(tag: str, values: torch.Tensor, step: int | None = None):
    """Stub for TensorBoard-style histogram logging.

    Avoids adding heavy deps; replace with actual SummaryWriter if desired.
    """
    try:
        import tensorboardX as tbx

        writer = log_histogram._writer  # type: ignore
    except ImportError:
        writer = None

    if writer is not None:
        writer.add_histogram(tag, values.cpu().numpy(), global_step=step)
    else:
        # fallback – print basic stats
        stats = {
            "min": values.min().item(),
            "max": values.max().item(),
            "mean": values.mean().item(),
        }
        print(f"[hist] {tag} step={step} » {stats}")


# stash writer singleton
log_histogram._writer = None  # type: ignore