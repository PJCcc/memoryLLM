"""
================================================================================
[Engram Architecture Demo Implementation]

DISCLAIMER:
1. Demo Purpose Only: 
   This code is a demonstration version intended to illustrate the core logic and 
   data flow of the Engram module.

2. Production Readiness: 
   This implementation requires further optimization for actual production use 
   (e.g., custom CUDA kernels, distributed training support).

3. Simplifications: 
   Standard components (Normalization, Attention, MoE) and complex Hyper-connection 
   mechanisms are omitted or mocked in this version to focus exclusively on the 
   Engram module implementation.
================================================================================
"""

"""
pip install torch numpy transformers sympy
"""

## built-in
from typing import List
from dataclasses import dataclass, field
import math

## third-party
from sympy import isprime
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer
from tokenizers import normalizers, Regex


@dataclass
class EngramConfig:
    tokenizer_name_or_path: str = "../model"
    engram_vocab_size: List[int] = field(default_factory=lambda: [129280 * 5, 129280 * 5])
    max_ngram_size: int = 3
    n_embed_per_ngram: int = 512
    n_head_per_ngram: int = 8
    layer_ids: List[int] = field(default_factory=lambda: [1, 15])
    pad_id: int = 2
    seed: int = 0
    kernel_size: int = 4


@dataclass
class BackBoneConfig:
    hidden_size: int = 1024
    hc_mult: int = 4
    vocab_size: int = 129280
    num_layers: int = 10


# engram_cfg = EngramConfig()
# backbone_config = BackBoneConfig()

class CompressedTokenizer:
    def __init__(
            self,
            tokenizer_name_or_path,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, trust_remote_code=True)

        SENTINEL = "\uE000"
        self.normalizer = normalizers.Sequence([
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), SENTINEL),
            normalizers.Strip(),
            normalizers.Replace(SENTINEL, " "),
        ])

        self.lookup_table, self.num_new_token = self._build_lookup_table()

    def __len__(self):
        return self.num_new_token

    def _build_lookup_table(self):
        old2new = {}
        key2new = {}
        new_tokens = []

        vocab_size = len(self.tokenizer)
        for tid in range(vocab_size):
            text = self.tokenizer.decode([tid], skip_special_tokens=False)

            if "�" in text:
                key = self.tokenizer.convert_ids_to_tokens(tid)
            else:
                norm = self.normalizer.normalize_str(text)
                key = norm if norm else text

            nid = key2new.get(key)
            if nid is None:
                nid = len(new_tokens)
                key2new[key] = nid
                new_tokens.append(key)
            old2new[tid] = nid

        lookup = np.empty(vocab_size, dtype=np.int64)
        for tid in range(vocab_size):
            lookup[tid] = old2new[tid]

        return lookup, len(new_tokens)

    def _compress(self, input_ids):
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.cpu().numpy()
        arr = np.asarray(input_ids, dtype=np.int64)
        pos_mask = arr >= 0
        out = arr.copy()
        valid_ids = arr[pos_mask]
        out[pos_mask] = self.lookup_table[valid_ids]
        return out

    def __call__(self, input_ids):
        return self._compress(input_ids)


class ShortConv(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            kernel_size: int = 4,
            dilation: int = 1,
            norm_eps: float = 1e-5,
            hc_mult: int = 4,
            activation: bool = True,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.activation = activation

        total_channels = hidden_size * hc_mult
        self.conv = nn.Conv1d(
            in_channels=total_channels,
            out_channels=total_channels,
            kernel_size=kernel_size,
            groups=total_channels,
            bias=False,
            padding=(kernel_size - 1) * dilation,
            dilation=dilation,
        )

        self.norms = nn.ModuleList([
            nn.RMSNorm(hidden_size, eps=norm_eps)
            for _ in range(hc_mult)
        ])

        if self.activation:
            self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (B,L,HC_MULT,D)
        Output: (B,L,HC_MULT,D)
        """
        B, T, G, C = x.shape

        assert G == self.hc_mult, f"Input groups {G} != hc_mult {self.hc_mult}"

        normed_chunks = []
        for i in range(G):
            chunk = x[:, :, i, :]
            normed_chunks.append(self.norms[i](chunk))

        x_norm = torch.cat(normed_chunks, dim=-1)
        x_bct = x_norm.transpose(1, 2)
        y_bct = self.conv(x_bct)
        y_bct = y_bct[..., :T]

        if self.activation:
            y_bct = self.act_fn(y_bct)
        y = y_bct.transpose(1, 2).view(B, T, G, C).contiguous()

        return y


def find_next_prime(start, seen_primes):
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1


class NgramHashMapping:
    def __init__(
            self,
            engram_vocab_size,
            max_ngram_size,
            n_embed_per_ngram,
            n_head_per_ngram,
            layer_ids,
            tokenizer_name_or_path,
            pad_id,
            seed,
    ):
        self.vocab_size_per_ngram = engram_vocab_size
        self.max_ngram_size = max_ngram_size
        self.n_embed_per_ngram = n_embed_per_ngram
        self.n_head_per_ngram = n_head_per_ngram
        self.pad_id = pad_id
        self.layer_ids = layer_ids

        self.compressed_tokenizer = CompressedTokenizer(
            tokenizer_name_or_path=tokenizer_name_or_path
        )
        self.tokenizer_vocab_size = len(self.compressed_tokenizer)
        if self.pad_id is not None:
            self.pad_id = int(self.compressed_tokenizer.lookup_table[self.pad_id])

        max_long = np.iinfo(np.int64).max
        M_max = int(max_long // self.tokenizer_vocab_size)
        half_bound = max(1, M_max // 2)
        PRIME_1 = 10007

        self.layer_multipliers = {}

        for layer_id in self.layer_ids:
            base_seed = int(seed + PRIME_1 * int(layer_id))
            g = np.random.default_rng(base_seed)
            r = g.integers(
                low=0,
                high=half_bound,
                size=(self.max_ngram_size,),
                dtype=np.int64
            )
            multipliers = r * 2 + 1
            self.layer_multipliers[layer_id] = multipliers

        self.vocab_size_across_layers = self.calculate_vocab_size_across_layers()

    def calculate_vocab_size_across_layers(self):
        seen_primes = set()
        vocab_size_across_layers = {}

        for layer_id in self.layer_ids:
            all_ngram_vocab_sizes = []
            for ngram in range(2, self.max_ngram_size + 1):
                current_ngram_heads_sizes = []

                vocab_size = self.vocab_size_per_ngram[ngram - 2]
                num_head = self.n_head_per_ngram
                current_prime_search_start = vocab_size - 1

                for _ in range(num_head):
                    found_prime = find_next_prime(
                        current_prime_search_start,
                        seen_primes
                    )
                    seen_primes.add(found_prime)
                    current_ngram_heads_sizes.append(found_prime)
                    current_prime_search_start = found_prime

                all_ngram_vocab_sizes.append(current_ngram_heads_sizes)
            vocab_size_across_layers[layer_id] = all_ngram_vocab_sizes

        return vocab_size_across_layers

    def _get_ngram_hashes(
            self,
            input_ids: np.ndarray,
            layer_id: int,
    ) -> np.ndarray:
        x = np.asarray(input_ids, dtype=np.int64)
        B, T = x.shape

        multipliers = self.layer_multipliers[layer_id]

        def shift_k(k: int) -> np.ndarray:
            if k == 0: return x
            shifted = np.pad(x, ((0, 0), (k, 0)),
                             mode='constant', constant_values=self.pad_id)[:, :T]
            return shifted

        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]

        all_hashes = []

        for n in range(2, self.max_ngram_size + 1):
            n_gram_index = n - 2
            tokens = base_shifts[:n]
            mix = (tokens[0] * multipliers[0])
            for k in range(1, n):
                mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
            num_heads_for_this_ngram = self.n_head_per_ngram
            head_vocab_sizes = self.vocab_size_across_layers[layer_id][n_gram_index]

            for j in range(num_heads_for_this_ngram):
                mod = int(head_vocab_sizes[j])
                head_hash = mix % mod
                all_hashes.append(head_hash.astype(np.int64, copy=False))

        return np.stack(all_hashes, axis=2)

    def hash(self, input_ids):
        input_ids = self.compressed_tokenizer(input_ids)
        hash_ids_for_all_layers = {}
        for layer_id in self.layer_ids:
            hash_ids_for_all_layers[layer_id] = self._get_ngram_hashes(input_ids, layer_id=layer_id)
        return hash_ids_for_all_layers


class MultiHeadEmbedding(nn.Module):
    def __init__(self, list_of_N: List[int], D: int):
        super().__init__()
        self.num_heads = len(list_of_N)
        self.embedding_dim = D

        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)

        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.register_buffer("head_vocab_sizes", torch.tensor(list_of_N, dtype=torch.long))

        total_N = int(sum(list_of_N))
        self.embedding = nn.Embedding(num_embeddings=total_N, embedding_dim=D)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        safe_input_ids = torch.remainder(input_ids, self.head_vocab_sizes)
        shifted_input_ids = safe_input_ids + self.offsets
        shifted_input_ids = shifted_input_ids.clamp_max(self.embedding.num_embeddings - 1)
        output = self.embedding(shifted_input_ids)

        return output


class Engram(nn.Module):
    def __init__(self, layer_id, config, backbone_config):
        super().__init__()
        self.layer_id = layer_id
        self.engram_cfg = config
        self.backbone_config = backbone_config
        self.hash_mapping = NgramHashMapping(
            engram_vocab_size=self.engram_cfg.engram_vocab_size,
            max_ngram_size=self.engram_cfg.max_ngram_size,
            n_embed_per_ngram=self.engram_cfg.n_embed_per_ngram,
            n_head_per_ngram=self.engram_cfg.n_head_per_ngram,
            layer_ids=self.engram_cfg.layer_ids,
            tokenizer_name_or_path=self.engram_cfg.tokenizer_name_or_path,
            pad_id=self.engram_cfg.pad_id,
            seed=self.engram_cfg.seed,
        )
        self.multi_head_embedding = MultiHeadEmbedding(
            list_of_N=[x for y in self.hash_mapping.vocab_size_across_layers[self.layer_id] for x in y],
            D=self.engram_cfg.n_embed_per_ngram // self.engram_cfg.n_head_per_ngram,
        )
        self.short_conv = ShortConv(
            hidden_size=backbone_config.hidden_size,
            kernel_size=self.engram_cfg.kernel_size,
            dilation=self.engram_cfg.max_ngram_size,
            hc_mult=backbone_config.hc_mult,
        )
        engram_hidden_size = (self.engram_cfg.max_ngram_size - 1) * self.engram_cfg.n_embed_per_ngram
        self.engram_hidden_size = engram_hidden_size
        self.value_proj = nn.Linear(engram_hidden_size, backbone_config.hidden_size)
        self.key_projs = nn.ModuleList(
            [nn.Linear(engram_hidden_size, backbone_config.hidden_size) for _ in range(backbone_config.hc_mult)]
        )
        self.norm1 = nn.ModuleList([nn.RMSNorm(backbone_config.hidden_size) for _ in range(backbone_config.hc_mult)])
        self.norm2 = nn.ModuleList([nn.RMSNorm(backbone_config.hidden_size) for _ in range(backbone_config.hc_mult)])
        self.dynamic_memory = nn.ModuleDict(
            {str(n): nn.ParameterDict() for n in range(2, self.engram_cfg.max_ngram_size + 1)}
        )
        self._new_memory_parameters = []

    def _compress_input_ids(self, input_ids):
        if isinstance(input_ids, torch.Tensor):
            input_np = input_ids.detach().cpu().numpy()
        else:
            input_np = np.asarray(input_ids, dtype=np.int64)
        return self.hash_mapping.compressed_tokenizer(input_np)

    def _build_ngram_tokens(self, compressed_ids: np.ndarray, ngram_size: int) -> np.ndarray:
        B, T = compressed_ids.shape
        tokens = []
        for k in range(ngram_size):
            if k == 0:
                tokens.append(compressed_ids)
            else:
                shifted = np.pad(
                    compressed_ids,
                    ((0, 0), (k, 0)),
                    mode='constant',
                    constant_values=self.hash_mapping.pad_id
                )[:, :T]
                tokens.append(shifted)
        return np.stack(tokens, axis=-1)

    def _ngram_key(self, token_values: np.ndarray) -> str:
        return "_".join(map(str, token_values.tolist()))

    def _lookup_dynamic_memory(self, input_ids, device, dtype):
        compressed_ids = self._compress_input_ids(input_ids)
        B, T = compressed_ids.shape
        per_ngram_embeddings = []

        for n in range(2, self.engram_cfg.max_ngram_size + 1):
            ngram_table = self.dynamic_memory[str(n)]
            ngram_tokens = self._build_ngram_tokens(compressed_ids, n).reshape(-1, n)
            default_vec = torch.zeros(
                self.engram_cfg.n_embed_per_ngram,
                dtype=dtype,
                device=device
            )
            gathered = []
            for token_values in ngram_tokens:
                key = self._ngram_key(token_values)
                if key in ngram_table:
                    gathered.append(ngram_table[key].to(device=device, dtype=dtype))
                else:
                    gathered.append(default_vec)
            ngram_embedding = torch.stack(gathered, dim=0).view(B, T, self.engram_cfg.n_embed_per_ngram)
            per_ngram_embeddings.append(ngram_embedding)

        return torch.cat(per_ngram_embeddings, dim=-1)

    def forward(self, hidden_states, input_ids):
        """
        hidden_states: [B, L, HC_MULT, D]
        input_ids: [B, L]
        """
        if self.training:
            self.update_memory(input_ids)
        hash_input_ids = torch.from_numpy(self.hash_mapping.hash(input_ids)[self.layer_id]).to(input_ids.device)
        embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)
        embeddings = embeddings + self._lookup_dynamic_memory(
            input_ids,
            device=embeddings.device,
            dtype=embeddings.dtype
        )
        gates = []
        for hc_idx in range(self.backbone_config.hc_mult):
            key = self.key_projs[hc_idx](embeddings)
            normed_key = self.norm1[hc_idx](key)
            query = hidden_states[:, :, hc_idx, :]
            normed_query = self.norm2[hc_idx](query)
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(self.backbone_config.hidden_size)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = gate.sigmoid().unsqueeze(-1)
            gates.append(gate)
        gates = torch.stack(gates, dim=2)
        value = gates * self.value_proj(embeddings).unsqueeze(2)
        output = value + self.short_conv(value)
        return output

    def update_memory(self, input_ids=None):
        if input_ids is None:
            return 0

        compressed_ids = self._compress_input_ids(input_ids)
        created_count = 0
        device = self.value_proj.weight.device
        dtype = self.value_proj.weight.dtype

        for n in range(2, self.engram_cfg.max_ngram_size + 1):
            ngram_table = self.dynamic_memory[str(n)]
            ngram_tokens = self._build_ngram_tokens(compressed_ids, n).reshape(-1, n)
            for token_values in ngram_tokens:
                key = self._ngram_key(token_values)
                if key not in ngram_table:
                    parameter = nn.Parameter(
                        torch.empty(self.engram_cfg.n_embed_per_ngram, device=device, dtype=dtype)
                    )
                    nn.init.normal_(parameter, mean=0.0, std=0.02)
                    ngram_table[key] = parameter
                    self._new_memory_parameters.append(parameter)
                    created_count += 1
        return created_count

    def pop_new_memory_parameters(self):
        new_parameters = self._new_memory_parameters
        self._new_memory_parameters = []
        return new_parameters


# class TransformerBlock(nn.Module):
#     def __init__(self, layer_id):
#         super().__init__()
#         self.attn = lambda x: x
#         self.moe = lambda x: x
#         self.engram = None
#         if layer_id in engram_cfg.layer_ids:
#             self.engram = Engram(layer_id=layer_id)
#
#     def forward(self, input_ids, hidden_states):
#         if self.engram is not None:
#             hidden_states = self.engram(hidden_states=hidden_states, input_ids=input_ids) + hidden_states
#         hidden_states = self.attn(hidden_states) + hidden_states
#         hidden_states = self.moe(hidden_states) + hidden_states
#         return hidden_states


# if __name__ == '__main__':
#     LLM = [
#         nn.Embedding(backbone_config.vocab_size, backbone_config.hidden_size),
#         *[TransformerBlock(layer_id=layer_id) for layer_id in range(backbone_config.num_layers)],
#         nn.Linear(backbone_config.hidden_size, backbone_config.vocab_size)
#     ]
#
#     text = "Only Alexander the Great could tame the horse Bucephalus."
#     tokenizer = AutoTokenizer.from_pretrained(engram_cfg.tokenizer_name_or_path, trust_remote_code=True)
#     input_ids = tokenizer(text, return_tensors='pt').input_ids
#
#     B, L = input_ids.shape
#
#     for idx, layer in enumerate(LLM):
#         if idx == 0:
#             hidden_states = LLM[0](input_ids)
#             ## mock hyper-connection
#             hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, backbone_config.hc_mult, -1)
#         elif idx == len(LLM) - 1:
#             ## mock hyper-connection
#             hidden_states = hidden_states[:, :, 0, :]
#             output = layer(hidden_states)
#         else:
#             hidden_states = layer(input_ids=input_ids, hidden_states=hidden_states)
#
#     print("✅ Forward Complete!")
#     print(f"{input_ids.shape=}\n{output.shape=}")
