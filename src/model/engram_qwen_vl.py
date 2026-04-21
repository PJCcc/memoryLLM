import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM, Qwen3Model
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import BaseModelOutputWithPast

from .engram import Engram, EngramConfig


SKIP_ENGRAM = True
MEMORY_UPDATE_ENABLED = False
SKIP_VISUAL_ENGRAM = False


def set_skip_engram(value: bool):
    global SKIP_ENGRAM
    SKIP_ENGRAM = bool(value)


def set_memory_update_enabled(value: bool):
    global MEMORY_UPDATE_ENABLED
    MEMORY_UPDATE_ENABLED = bool(value)


def set_skip_visual_engram(value: bool):
    global SKIP_VISUAL_ENGRAM
    SKIP_VISUAL_ENGRAM = bool(value)


@dataclass
class VisualEngramConfig:
    # Visual memory write/read is injected at these decoder layers.
    layer_ids: List[int] = field(default_factory=lambda: [3, 7, 11])
    # Number of regions extracted per image.
    topk_regions: int = 32
    # Dimension of region semantic feature before projector.
    visual_feature_dim: int = 1024
    # Shared key dimension used by memory retrieval.
    memory_key_dim: int = 256
    # Max slots in FIFO visual memory bank.
    memory_capacity: int = 8192
    # Memory update hyper-parameters.
    memory_decay: float = 0.98
    memory_lr: float = 1.0
    # Retrieval hyper-parameters.
    retrieval_topk: int = 32
    retrieval_temperature: float = 1.0
    # Region tokenizer mode: "grid" is dependency-free baseline.
    region_tokenizer: str = "grid"


class RegionTokenizer(nn.Module):
    """Convert image into K region boxes.

    This baseline uses a deterministic grid split so it can run without SAM deps.
    Later you can replace `forward` with SAM/SAM2 proposals while keeping output shape.
    """

    def __init__(self, topk_regions: int = 32):
        super().__init__()
        self.topk_regions = int(topk_regions)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [B, C, H, W]
        Returns:
            boxes: [B, K, 4] with (x1, y1, x2, y2) in pixel coordinates.
        """
        if pixel_values.ndim != 4:
            raise ValueError("pixel_values must be [B, C, H, W]")
        bsz, _, h, w = pixel_values.shape

        # Build a near-square grid and keep first K boxes.
        grid_rows = max(1, int(math.sqrt(self.topk_regions)))
        grid_cols = max(1, math.ceil(self.topk_regions / grid_rows))
        cell_h = max(1, h // grid_rows)
        cell_w = max(1, w // grid_cols)

        all_boxes = []
        for _ in range(bsz):
            boxes = []
            for r in range(grid_rows):
                y1 = r * cell_h
                y2 = h if r == grid_rows - 1 else min(h, (r + 1) * cell_h)
                for c in range(grid_cols):
                    x1 = c * cell_w
                    x2 = w if c == grid_cols - 1 else min(w, (c + 1) * cell_w)
                    boxes.append([x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)])
            boxes = boxes[: self.topk_regions]
            if len(boxes) < self.topk_regions:
                boxes.extend([boxes[-1]] * (self.topk_regions - len(boxes)))
            all_boxes.append(boxes)

        return torch.tensor(all_boxes, device=pixel_values.device, dtype=torch.long)


class RegionEncoder(nn.Module):
    """Encode each region crop into semantic vectors F in R^{K x d_v}."""

    def __init__(self, in_channels: int = 3, visual_feature_dim: int = 1024):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * 8 * 8, visual_feature_dim),
            nn.GELU(),
            nn.Linear(visual_feature_dim, visual_feature_dim),
        )

    def forward(self, pixel_values: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [B, C, H, W]
            boxes: [B, K, 4], (x1, y1, x2, y2)
        Returns:
            feats: [B, K, d_v]
        """
        bsz, _, h, w = pixel_values.shape
        _, k, _ = boxes.shape
        feats = []

        for b in range(bsz):
            image = pixel_values[b]
            b_feats = []
            for i in range(k):
                x1, y1, x2, y2 = boxes[b, i].tolist()
                x1 = max(0, min(int(x1), w - 1))
                x2 = max(x1 + 1, min(int(x2), w))
                y1 = max(0, min(int(y1), h - 1))
                y2 = max(y1 + 1, min(int(y2), h))

                crop = image[:, y1:y2, x1:x2].unsqueeze(0)
                pooled = self.pool(crop)
                b_feats.append(self.proj(pooled).squeeze(0))
            feats.append(torch.stack(b_feats, dim=0))

        return torch.stack(feats, dim=0)


class VisualProjector(nn.Module):
    """Map region feature space into memory key/value space."""

    def __init__(self, visual_feature_dim: int, memory_key_dim: int, hidden_size: int):
        super().__init__()
        self.key_proj = nn.Linear(visual_feature_dim, memory_key_dim)
        self.value_proj = nn.Linear(visual_feature_dim, hidden_size)
        self.norm = nn.RMSNorm(hidden_size)

    def forward(self, region_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        keys = F.normalize(self.key_proj(region_feats), p=2, dim=-1)
        values = self.norm(self.value_proj(region_feats))
        return keys, values


class VisualMemoryBank(nn.Module):
    """FIFO + EMA updatable memory bank for visual regions."""

    def __init__(
        self,
        capacity: int,
        key_dim: int,
        value_dim: int,
        decay: float = 0.98,
        lr: float = 1.0,
    ):
        super().__init__()
        self.capacity = int(capacity)
        self.decay = float(decay)
        self.lr = float(lr)

        self.register_buffer(
            "_keys",
            torch.zeros(self.capacity, key_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_values",
            torch.zeros(self.capacity, value_dim, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_ids",
            torch.full((self.capacity,), -1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("_ptr", torch.zeros((), dtype=torch.long), persistent=False)
        self._index = {}

    @property
    def size(self) -> int:
        return len(self._index)

    @torch.no_grad()
    def clear(self):
        self._keys.zero_()
        self._values.zero_()
        self._ids.fill_(-1)
        self._ptr.zero_()
        self._index = {}

    @torch.no_grad()
    def write(self, ids: torch.Tensor, keys: torch.Tensor, values: torch.Tensor):
        """
        Args:
            ids: [N] long
            keys: [N, Dk]
            values: [N, Dv]
        """
        if ids.numel() == 0:
            return

        ids_cpu = ids.detach().to("cpu", non_blocking=True).tolist()
        keys_cpu = keys.detach().float().to(self._keys.device)
        vals_cpu = values.detach().float().to(self._values.device)

        ptr = int(self._ptr.item())
        for i, mem_id in enumerate(ids_cpu):
            mem_id = int(mem_id)
            slot = self._index.get(mem_id)
            if slot is None:
                slot = ptr
                old_id = int(self._ids[slot].item())
                if old_id != -1:
                    self._index.pop(old_id, None)
                self._ids[slot] = mem_id
                self._index[mem_id] = slot
                self._keys[slot].copy_(keys_cpu[i])
                self._values[slot].copy_(self.lr * vals_cpu[i])
                ptr = (ptr + 1) % self.capacity
            else:
                self._keys[slot].mul_(self.decay).add_(keys_cpu[i], alpha=(1.0 - self.decay))
                self._values[slot].mul_(self.decay).add_(
                    vals_cpu[i], alpha=(1.0 - self.decay) * self.lr
                )

        self._ptr.fill_(ptr)

    def read(
        self,
        query: torch.Tensor,
        topk: int = 32,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Args:
            query: [B, L, Dk]
        Returns:
            context: [B, L, Dv]
        """
        bsz, seqlen, _ = query.shape
        if self.size == 0:
            return torch.zeros(
                bsz,
                seqlen,
                self._values.shape[-1],
                device=query.device,
                dtype=query.dtype,
            )

        used_slots = list(self._index.values())
        mem_k = self._keys[used_slots].to(query.device)  # [M, Dk]
        mem_v = self._values[used_slots].to(query.device)  # [M, Dv]

        q = F.normalize(query.float(), p=2, dim=-1)  # [B, L, Dk]
        logits = torch.einsum("bld,md->blm", q, mem_k) / max(float(temperature), 1e-6)

        k = min(int(topk), logits.shape[-1])
        if k < logits.shape[-1]:
            topv, topi = torch.topk(logits, k=k, dim=-1)
            attn = torch.softmax(topv, dim=-1)
            selected_v = mem_v[topi]  # [B, L, K, Dv]
            context = torch.einsum("blk,blkd->bld", attn, selected_v)
        else:
            attn = torch.softmax(logits, dim=-1)
            context = torch.einsum("blm,md->bld", attn, mem_v)

        return context.to(query.dtype)


class EngramVisualMemoryAdapter(nn.Module):
    """Bridge between image regions and LLM hidden-state retrieval."""

    def __init__(self, hidden_size: int, visual_cfg: VisualEngramConfig):
        super().__init__()
        self.visual_cfg = visual_cfg
        self.region_tokenizer = RegionTokenizer(topk_regions=visual_cfg.topk_regions)
        self.region_encoder = RegionEncoder(
            in_channels=3,
            visual_feature_dim=visual_cfg.visual_feature_dim,
        )
        self.projector = VisualProjector(
            visual_feature_dim=visual_cfg.visual_feature_dim,
            memory_key_dim=visual_cfg.memory_key_dim,
            hidden_size=hidden_size,
        )
        self.memory = VisualMemoryBank(
            capacity=visual_cfg.memory_capacity,
            key_dim=visual_cfg.memory_key_dim,
            value_dim=hidden_size,
            decay=visual_cfg.memory_decay,
            lr=visual_cfg.memory_lr,
        )

        self.query_proj = nn.Linear(hidden_size, visual_cfg.memory_key_dim)
        self.gate_proj = nn.Linear(hidden_size, hidden_size)

    def _build_memory_ids(self, batch_size: int, num_regions: int, device) -> torch.Tensor:
        # A simple deterministic id scheme per forward call.
        # For long-lived sessions you can replace this with hash(image_id, region_idx).
        base = torch.arange(batch_size * num_regions, device=device, dtype=torch.long)
        return base

    def write_from_image(
        self,
        pixel_values: torch.Tensor,
        region_boxes: Optional[torch.Tensor] = None,
    ):
        if pixel_values is None:
            return

        if region_boxes is None:
            region_boxes = self.region_tokenizer(pixel_values)

        feats = self.region_encoder(pixel_values, region_boxes)  # [B, K, d_v]
        keys, values = self.projector(feats)  # [B, K, Dk], [B, K, D]
        bsz, k, _ = keys.shape
        ids = self._build_memory_ids(bsz, k, pixel_values.device)
        self.memory.write(
            ids=ids,
            keys=keys.reshape(-1, keys.shape[-1]),
            values=values.reshape(-1, values.shape[-1]),
        )

    def read_to_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        q = self.query_proj(hidden_states)  # [B, L, Dk]
        visual_ctx = self.memory.read(
            query=q,
            topk=self.visual_cfg.retrieval_topk,
            temperature=self.visual_cfg.retrieval_temperature,
        )  # [B, L, D]
        gate = torch.sigmoid(self.gate_proj(hidden_states))
        return gate * visual_ctx

    def forward(
        self,
        hidden_states: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        region_boxes: Optional[torch.Tensor] = None,
        memory_update_enabled: bool = False,
    ) -> torch.Tensor:
        if memory_update_enabled and pixel_values is not None:
            self.write_from_image(pixel_values=pixel_values, region_boxes=region_boxes)
        return self.read_to_hidden(hidden_states)


class EngramQwenVLModel(Qwen3Model):
    """
    Qwen3 + text Engram + visual Engram memory adapter.

    Text path:
      - Same engram injection as `engram_qwen.py` at configured layers.
    Visual path:
      - Optional image region features are written into per-layer visual memory.
      - Decoder hidden states query visual memory and inject retrieved context.
    """

    def __init__(
        self,
        config,
        engram_cfg: EngramConfig,
        visual_cfg: Optional[VisualEngramConfig] = None,
    ):
        super().__init__(config)
        self.engram_cfg = engram_cfg
        self.visual_cfg = visual_cfg if visual_cfg is not None else VisualEngramConfig()

        self.engram_layers = nn.ModuleDict()
        for layer_id in self.engram_cfg.layer_ids:
            self.engram_layers[str(layer_id)] = Engram(
                layer_id=layer_id,
                config=self.engram_cfg,
                backbone_hidden_size=config.hidden_size,
                backbone_hc_mult=1,
            )

        self.visual_layers = nn.ModuleDict()
        for layer_id in self.visual_cfg.layer_ids:
            self.visual_layers[str(layer_id)] = EngramVisualMemoryAdapter(
                hidden_size=config.hidden_size,
                visual_cfg=self.visual_cfg,
            )

    def clear_visual_memory(self):
        for layer in self.visual_layers.values():
            layer.memory.clear()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[DynamicCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        region_boxes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if not isinstance(attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = (
                    create_sliding_window_causal_mask(**mask_kwargs)
                )
        else:
            causal_mask_mapping = attention_mask

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_key = str(i)

            if layer_key in self.engram_layers and not SKIP_ENGRAM and input_ids is not None:
                hs_expanded = hidden_states.unsqueeze(2)  # [B, L, 1, D]
                engram_out = self.engram_layers[layer_key](
                    hidden_states=hs_expanded,
                    input_ids=input_ids,
                    memory_update_enabled=MEMORY_UPDATE_ENABLED,
                )
                hidden_states = hidden_states + engram_out.squeeze(2)

            if (
                layer_key in self.visual_layers
                and not SKIP_VISUAL_ENGRAM
                and hidden_states is not None
            ):
                visual_delta = self.visual_layers[layer_key](
                    hidden_states=hidden_states,
                    pixel_values=pixel_values,
                    region_boxes=region_boxes,
                    memory_update_enabled=MEMORY_UPDATE_ENABLED,
                )
                hidden_states = hidden_states + visual_delta

            attn_mask = causal_mask_mapping[decoder_layer.attention_type]
            layer_kwargs = {
                "attention_mask": attn_mask,
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "cache_position": cache_position,
                "position_embeddings": position_embeddings,
            }
            hidden_states = decoder_layer(hidden_states, **layer_kwargs, **kwargs)

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class EngramQwenVLForCausalLM(Qwen3ForCausalLM):
    def __init__(
        self,
        config,
        *,
        engram_cfg: EngramConfig,
        visual_cfg: Optional[VisualEngramConfig] = None,
    ):
        super().__init__(config)
        self.model = EngramQwenVLModel(
            config=config,
            engram_cfg=engram_cfg,
            visual_cfg=visual_cfg,
        )
        self.tie_weights()
