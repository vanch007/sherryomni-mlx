"""Exact Qwen4-Exp n-gram PLE hashing & quantized lookup (RAM or mmap disk gather)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import ThinkerConfig

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for d in range(3, math.isqrt(value) + 1, 2):
        if value % d == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    out = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        out.append(2 * (_splitmix64(value) % half_bound) + 1)
    return out


class NgramHashTable:
    """Computes exact Qwen4-Exp n-gram embedding row IDs in int64 NumPy (avoids Metal int64 overflow)."""

    def __init__(self, config: ThinkerConfig, ple_layer_index: int = 0):
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = config.ple_embed_dim // self.ngram_heads
        self.eos_token_id = config.eos_token_id
        self.multipliers = np.array(
            build_layer_multipliers(config.vocab_size, config.ngram_size, ple_layer_index, config.seed),
            dtype=np.int64,
        )
        head_vocab_sizes = []
        head_offsets = []
        total = 0
        for h in range(self.ngram_heads):
            g_idx = ple_layer_index * self.ngram_heads + h
            sz = _find_nth_prime_after(config.ngram_vocab_size_base - 1, g_idx + 1)
            head_vocab_sizes.append(sz)
            head_offsets.append(total)
            total += sz
        self.head_vocab_sizes = np.array(head_vocab_sizes, dtype=np.int64)
        self.head_offsets = np.array(head_offsets, dtype=np.int64)
        self.total_vocab_size = total
        div = config.make_ngram_vocab_size_divisible_by
        self.padded_vocab_size = math.ceil(total / div) * div

    @staticmethod
    def _shift_right_ignore_eos(token_ids: np.ndarray, shift: int, eos_token_id: int) -> np.ndarray:
        if shift == 0:
            return token_ids
        bsz, seqlen = token_ids.shape
        pos = np.arange(seqlen, dtype=np.int64)[None, :]
        eos_pos = np.where(token_ids == eos_token_id, pos, -1)
        prev_eos_inc = np.maximum.accumulate(eos_pos, axis=1)
        prev_eos = np.concatenate([np.full((bsz, 1), -1, dtype=np.int64), prev_eos_inc[:, :-1]], axis=1)
        seg_start = prev_eos + 1
        pos_in_seg = pos - seg_start
        src_pos = pos - shift
        gather_pos = np.maximum(src_pos, 0)
        shifted = np.take_along_axis(token_ids, gather_pos, axis=1)
        valid = (pos_in_seg >= shift) & (src_pos >= 0)
        return np.where(valid, shifted, eos_token_id)

    def compute_ids(
        self,
        input_ids: np.ndarray,
        prev_context: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(ngram_ids [B, T, ngram_heads], new_context [B, context_len])`."""
        ids = np.asarray(input_ids, dtype=np.int64)
        bsz, seqlen = ids.shape
        if prev_context is None:
            prev = np.full((bsz, self.context_len), self.eos_token_id, dtype=np.int64)
        else:
            prev = np.asarray(prev_context, dtype=np.int64)
        history = np.concatenate([prev, ids], axis=1)
        new_ctx = history[:, -self.context_len :].copy()

        shifted = [
            self._shift_right_ignore_eos(history, s, self.eos_token_id)
            for s in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            # Match PyTorch signed int64 wrap-around multiply + bitwise_xor + remainder.
            with np.errstate(over="ignore"):
                mixed = shifted[0] * self.multipliers[0]
                for p in range(1, ngram):
                    mixed = np.bitwise_xor(mixed, shifted[p] * self.multipliers[p])
            hv = self.head_vocab_sizes[start:end]
            ho = self.head_offsets[start:end]
            # Python/PyTorch torch.remainder matches floor modulo (same sign as divisor hv > 0).
            rem = np.remainder(mixed[:, :, None], hv[None, None, :])
            blocks.append(rem + ho[None, None, :])
        out = np.concatenate(blocks, axis=-1)[:, -seqlen:]
        return out, new_ctx


class QuantizedNgramStore:
    """Packed affine-quantized n-gram table supporting both RAM and zero-RAM mmap lookup."""

    def __init__(
        self,
        total_rows: int,
        dim: int,
        bits: int = 4,
        group_size: int = 64,
        *,
        weight: Optional[mx.array] = None,
        scales: Optional[mx.array] = None,
        biases: Optional[mx.array] = None,
        weight_mm: Optional[np.memmap] = None,
        scales_mm: Optional[np.memmap] = None,
        biases_mm: Optional[np.memmap] = None,
    ):
        self.total_rows = total_rows
        self.dim = dim
        self.bits = bits
        self.group_size = group_size
        self.packed_cols = (dim * bits) // 32
        self.num_groups = dim // group_size
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.weight_mm = weight_mm
        self.scales_mm = scales_mm
        self.biases_mm = biases_mm
        self.is_mmap = weight_mm is not None

    @classmethod
    def load(cls, ngram_dir: str | Path, *, mmap: bool = False) -> QuantizedNgramStore:
        d = Path(ngram_dir)
        meta = json.loads((d / "ngram_meta.json").read_text(encoding="utf-8"))
        rows = int(meta["total_rows"])
        dim = int(meta["dim"])
        bits = int(meta["bits"])
        group_size = int(meta["group_size"])
        packed_cols = (dim * bits) // 32
        groups = dim // group_size
        w_path = d / "ngram_weight.bin"
        s_path = d / "ngram_scales.bin"
        b_path = d / "ngram_biases.bin"
        if mmap:
            w_mm = np.memmap(w_path, dtype=np.uint32, mode="r", shape=(rows, packed_cols))
            s_mm = np.memmap(s_path, dtype=np.uint16, mode="r", shape=(rows, groups))
            b_mm = np.memmap(b_path, dtype=np.uint16, mode="r", shape=(rows, groups))
            return cls(rows, dim, bits, group_size, weight_mm=w_mm, scales_mm=s_mm, biases_mm=b_mm)
        w = mx.array(np.fromfile(w_path, dtype=np.uint32).reshape(rows, packed_cols))
        s = mx.array(np.fromfile(s_path, dtype=np.uint16).reshape(rows, groups)).view(mx.bfloat16)
        b = mx.array(np.fromfile(b_path, dtype=np.uint16).reshape(rows, groups)).view(mx.bfloat16)
        return cls(rows, dim, bits, group_size, weight=w, scales=s, biases=b)

    def lookup(self, ids: np.ndarray, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        """Gather `[B, T, H]` row indices and dequantize to `[B, T, H * dim]`."""
        shape = ids.shape
        flat = ids.reshape(-1)
        if self.is_mmap:
            # Sparse random read directly from OS page cache / SSD without holding table in RAM.
            w_np = np.array(self.weight_mm[flat], copy=True)
            s_np = np.array(self.scales_mm[flat], copy=True)
            b_np = np.array(self.biases_mm[flat], copy=True)
            w = mx.array(w_np)
            s = mx.array(s_np).view(mx.bfloat16)
            b = mx.array(b_np).view(mx.bfloat16)
        else:
            idx_mx = mx.array(flat.astype(np.int32))
            w = mx.take(self.weight, idx_mx, axis=0)
            s = mx.take(self.scales, idx_mx, axis=0)
            b = mx.take(self.biases, idx_mx, axis=0)
        deq = mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits, mode="affine")
        return deq.reshape(*shape[:-1], shape[-1] * self.dim).astype(dtype)


class Qwen4NgramEmbedding(nn.Module):
    """Combines exact hash ID computation with QuantizedNgramStore."""

    def __init__(self, config: ThinkerConfig, ple_layer_index: int = 0):
        super().__init__()
        self.hash_table = NgramHashTable(config, ple_layer_index=ple_layer_index)
        self.store: Optional[QuantizedNgramStore] = None

    def attach_store(self, store: QuantizedNgramStore) -> None:
        self.store = store

    def __call__(
        self,
        input_ids: np.ndarray,
        prev_context: Optional[np.ndarray] = None,
        *,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, np.ndarray]:
        if self.store is None:
            raise RuntimeError("Ngram store is not attached.")
        ids, new_ctx = self.hash_table.compute_ids(input_ids, prev_context)
        return self.store.lookup(ids, dtype=dtype), new_ctx
