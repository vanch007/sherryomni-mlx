"""Pure MLX Qwen4-Exp Thinker (`Qwen4-35B-A3B` MoE + Hyper-Connections + PLE + GatedDeltaNet + QSA)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import ThinkerConfig
from .gated_delta import gated_delta_update
from .ngram import Qwen4NgramEmbedding
from .switch_layers import SwitchGLU


class Qwen4RMSNorm(nn.Module):
    """Zero-centered RMSNorm `(1.0 + weight)` with optional per-stream `group_size`."""

    def __init__(self, dims: int, group_size: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = mx.zeros((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        in_dtype = x.dtype
        xf = x.astype(mx.float32)
        if self.group_size is not None and self.group_size != x.shape[-1]:
            g = self.group_size
            orig = xf.shape
            xg = xf.reshape(*orig[:-1], orig[-1] // g, g)
            var = mx.mean(xg * xg, axis=-1, keepdims=True)
            normed = (xg * mx.rsqrt(var + self.eps)).reshape(orig)
        else:
            var = mx.mean(xf * xf, axis=-1, keepdims=True)
            normed = xf * mx.rsqrt(var + self.eps)
        return (normed * (1.0 + self.weight.astype(mx.float32))).astype(in_dtype)


class Qwen4RMSNormGated(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6, activation: str = "sigmoid"):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        in_dtype = x.dtype
        xf = x.astype(mx.float32)
        var = mx.mean(xf * xf, axis=-1, keepdims=True)
        normed = (xf * mx.rsqrt(var + self.eps)).astype(in_dtype) * self.weight
        g = mx.sigmoid(gate.astype(mx.float32)) if self.activation == "sigmoid" else nn.silu(gate.astype(mx.float32))
        return (normed.astype(mx.float32) * g).astype(in_dtype)


def _rotate_half(x: mx.array) -> mx.array:
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _apply_partial_rope(
    q: mx.array,
    k: Optional[mx.array],
    cos: mx.array,
    sin: mx.array,
    unsqueeze_dim: int = 1,
):
    c = mx.expand_dims(cos, axis=unsqueeze_dim)
    s = mx.expand_dims(sin, axis=unsqueeze_dim)
    rdim = c.shape[-1]
    q_r, q_n = q[..., :rdim], q[..., rdim:]
    q_out = mx.concatenate([q_r * c + _rotate_half(q_r) * s, q_n], axis=-1)
    if k is None:
        return q_out
    k_r, k_n = k[..., :rdim], k[..., rdim:]
    k_out = mx.concatenate([k_r * c + _rotate_half(k_r) * s, k_n], axis=-1)
    return q_out, k_out


class Qwen4RotaryEmbedding:
    """Partial interleaved M-RoPE matching `Qwen4ExpTextRotaryEmbedding`."""

    def __init__(self, cfg: ThinkerConfig):
        self.rotary_dim = int(cfg.head_dim * cfg.partial_rotary_factor)
        self.mrope_section = list(cfg.mrope_section)
        dims = mx.arange(0, self.rotary_dim, 2, dtype=mx.float32)
        self.inv_freq = 1.0 / mx.power(cfg.rope_theta, dims / self.rotary_dim)

    def __call__(self, pos_1d: mx.array, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        # pos_1d: [B, T] (for text+audio conversations, all 3 mRoPE axes are identical -> exact equivalence).
        freqs = pos_1d.astype(mx.float32)[..., None] * self.inv_freq[None, None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)


class Qwen4GatedResidual(nn.Module):
    def __init__(self, cfg: ThinkerConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = cfg.hc_count
        self.hidden_size = cfg.hidden_size
        hc_dim = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_dim, cfg.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(cfg.hc_lowrank, hc_dim, bias=False)
        self.block_inject_weight = nn.Linear(hc_dim, self.hc_count, bias=False) if use_combine else None

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        mix = nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = mx.sigmoid(self.input_mix_weight_up(mix))
        b, t, _ = normed.shape
        mix_g = mix.reshape(b, t, self.hc_count, self.hidden_size)
        norm_g = normed.reshape(b, t, self.hc_count, self.hidden_size)
        mixed = mx.mean(mix_g * norm_g, axis=-2)
        if self.block_inject_weight is None:
            return mixed
        inj = 2.0 * mx.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, hyper_input, inj


class Qwen4PLELayer(nn.Module):
    def __init__(self, cfg: ThinkerConfig, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.hc_count = cfg.hc_count
        self.hc_dim = cfg.hidden_size * cfg.hc_count
        self.kernel_size = cfg.ple_conv_kernel_size
        self.dilation = cfg.ngram_size
        self.state_len = (self.kernel_size - 1) * self.dilation
        self.ple_embedding = Qwen4NgramEmbedding(cfg, ple_layer_index=ple_layer_index)
        self.key_proj = nn.Linear(cfg.ple_embed_dim, self.hc_dim, bias=False)
        self.value_proj = nn.Linear(cfg.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(self.hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(self.hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_conv = Qwen4RMSNorm(self.hc_dim, group_size=self.hidden_size, eps=cfg.rms_norm_eps)
        # Depthwise dilated conv1d stored as [hc_dim, kernel_size] (flattened from [C, 1, K]).
        self.conv_weight = mx.zeros((self.hc_dim, self.kernel_size), dtype=mx.bfloat16)

    def _short_conv(self, x: mx.array, state: Optional[mx.array]) -> tuple[mx.array, mx.array]:
        b, t, c = x.shape
        if state is None:
            pad = mx.zeros((b, self.state_len, c), dtype=x.dtype)
        else:
            pad = state.astype(x.dtype)
        full = mx.concatenate([pad, x], axis=1)  # [B, state_len + T, C]
        new_state = full[:, -self.state_len :, :]
        acc = mx.zeros_like(x)
        w = self.conv_weight.astype(x.dtype)
        for k in range(self.kernel_size):
            offset = k * self.dilation
            acc = acc + full[:, offset : offset + t, :] * w[:, k][None, None, :]
        return nn.silu(acc), new_state

    def __call__(
        self,
        hidden_states: mx.array,
        ple_input_ids_np: np.ndarray,
        cache: ThinkerCache,
    ) -> mx.array:
        b, t, _ = hidden_states.shape
        emb, new_ctx = self.ple_embedding(ple_input_ids_np, cache.ple_ngram_ctx, dtype=hidden_states.dtype)
        cache.ple_ngram_ctx = new_ctx

        key_n = self.norm_key(self.key_proj(emb)).reshape(b, t, self.hc_count, self.hidden_size)
        val = self.value_proj(emb)
        qry_n = self.norm_query(hidden_states).reshape(b, t, self.hc_count, self.hidden_size)
        gate = mx.sum(key_n.astype(mx.float32) * qry_n.astype(mx.float32), axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * val.astype(mx.float32)[..., None, :]).reshape(b, t, self.hc_dim).astype(
            hidden_states.dtype
        )
        gated_n = self.norm_conv(gated)
        conv_out, new_conv_state = self._short_conv(gated_n, cache.ple_conv_state)
        cache.ple_conv_state = new_conv_state
        return (gated + conv_out).astype(hidden_states.dtype)


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, cfg: ThinkerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = cfg.hidden_size
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.kernel_size = cfg.linear_conv_kernel_dim
        self.state_len = self.kernel_size - 1
        self.conv_weight = mx.zeros((self.conv_dim, self.kernel_size), dtype=mx.bfloat16)
        self.dt_bias = mx.ones((self.num_v_heads,), dtype=mx.bfloat16)
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.bfloat16)
        self.norm = Qwen4RMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps, activation=cfg.output_gate_type)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    @staticmethod
    def _l2norm(x: mx.array, eps: float = 1e-6) -> mx.array:
        xf = x.astype(mx.float32)
        return (xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)

    def _causal_conv(self, x: mx.array, state: Optional[mx.array]) -> tuple[mx.array, mx.array]:
        b, t, c = x.shape
        pad = mx.zeros((b, self.state_len, c), dtype=x.dtype) if state is None else state.astype(x.dtype)
        full = mx.concatenate([pad, x], axis=1)
        new_state = full[:, -self.state_len :, :]
        acc = mx.zeros_like(x)
        w = self.conv_weight.astype(x.dtype)
        for k in range(self.kernel_size):
            acc = acc + full[:, k : k + t, :] * w[:, k][None, None, :]
        return nn.silu(acc), new_state

    def __call__(self, x: mx.array, cache: ThinkerCache) -> mx.array:
        b, t, _ = x.shape
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(b, t, self.num_v_heads, self.head_v_dim)
        b_proj = self.in_proj_b(x)
        a_proj = self.in_proj_a(x)

        qkv, new_conv = self._causal_conv(qkv, cache.conv_states[self.layer_idx])
        cache.conv_states[self.layer_idx] = new_conv

        q, k, v = mx.split(qkv, [self.key_dim, self.key_dim * 2], axis=-1)
        q = self._l2norm(q.reshape(b, t, self.num_k_heads, self.head_k_dim)) * (self.head_k_dim**-0.5)
        k = self._l2norm(k.reshape(b, t, self.num_k_heads, self.head_k_dim))
        v = v.reshape(b, t, self.num_v_heads, self.head_v_dim)

        core_out, new_rec = gated_delta_update(
            q,
            k,
            v,
            a_proj,
            b_proj,
            self.A_log,
            self.dt_bias,
            state=cache.recurrent_states[self.layer_idx],
            use_kernel=True,
        )
        cache.recurrent_states[self.layer_idx] = new_rec
        out = self.norm(core_out, z).reshape(b, t, self.value_dim)
        return self.out_proj(out)


class Qwen4QSAIndexer(nn.Module):
    """QSA block-compressed sparse attention index selector (exact for `kv_len > budget + 3`)."""

    def __init__(self, cfg: ThinkerConfig):
        super().__init__()
        self.n_heads = cfg.indexer_n_heads
        self.kv_heads = cfg.indexer_kv_heads
        self.head_dim = cfg.indexer_head_dim
        self.budget = cfg.indexer_budget
        self.compress_ratio = cfg.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(
            cfg.hidden_size, (self.n_heads + self.kv_heads) * self.head_dim, bias=False
        )
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def select_mask(
        self,
        hidden_states: mx.array,
        cos: mx.array,
        sin: mx.array,
        kv_len: int,
        cache: ThinkerCache,
        layer_idx: int,
    ) -> Optional[mx.array]:
        b, t, _ = hidden_states.shape
        rdim = cos.shape[-1]
        qk = self.index_qk_proj(hidden_states)
        q, k = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
        q = self.q_layernorm(q.reshape(b, t, self.n_heads, self.head_dim))
        q = _apply_partial_rope(q, None, cos, sin, unsqueeze_dim=2)
        k = k.reshape(b, t, self.head_dim)
        states = mx.concatenate([k, mx.broadcast_to(cos, (b, t, rdim)), mx.broadcast_to(sin, (b, t, rdim))], axis=-1)

        prev_tail = cache.indexer_tails.get(layer_idx)
        window = states if prev_tail is None else mx.concatenate([prev_tail, states], axis=1)
        n_full = window.shape[1] // self.compress_ratio
        rem = window.shape[1] % self.compress_ratio
        new_tail = window[:, n_full * self.compress_ratio :, :] if rem > 0 else None
        cache.indexer_tails[layer_idx] = new_tail

        if n_full > 0:
            groups = window[:, : n_full * self.compress_ratio, :].reshape(
                b, n_full, self.compress_ratio, self.head_dim + 2 * rdim
            )
            g_k = groups[..., : self.head_dim]
            g_cos = groups[:, :, 0, self.head_dim : self.head_dim + rdim]
            g_sin = groups[:, :, 0, self.head_dim + rdim :]
            k_comp = self.k_layernorm(mx.mean(g_k.astype(mx.float32), axis=2).astype(k.dtype))
            k_comp = _apply_partial_rope(k_comp[:, :, None, :], None, g_cos, g_sin, unsqueeze_dim=2)[:, :, 0, :]
            prev_comp = cache.indexer_keys.get(layer_idx)
            all_comp = k_comp if prev_comp is None else mx.concatenate([prev_comp, k_comp], axis=1)
            cache.indexer_keys[layer_idx] = all_comp

        # For kv_len <= budget + (compress_ratio - 1), every causal position is selected!
        if kv_len <= self.budget + self.compress_ratio - 1:
            return None

        all_comp = cache.indexer_keys[layer_idx]
        n_groups = all_comp.shape[1]
        # Score [B, T, H, D] @ [B, G, D] -> [B, T, G]
        scores = mx.einsum("bthd,bgd->bthg", q.astype(mx.float32), all_comp.astype(mx.float32))
        scores = mx.sum(mx.maximum(scores, 0.0), axis=2) / math.sqrt(self.head_dim)
        past_len = kv_len - t
        q_pos = (mx.arange(t) + past_len + 1)[:, None]  # valid token count at each query
        complete_groups = q_pos // self.compress_ratio
        g_idx = mx.arange(n_groups)[None, :]
        scores = mx.where(g_idx[None, :, :] < complete_groups[None, :, :], scores, -1e9)
        g_budget = self.budget // self.compress_ratio
        # Build boolean allow mask in numpy for exact top-k group + tail expansion (rare long-context path).
        scores_np = np.array(scores)
        allow = np.zeros((b, 1, t, kv_len), dtype=np.bool_)
        for bi in range(b):
            for qi in range(t):
                q_count = past_len + qi + 1
                cg = q_count // self.compress_ratio
                if cg <= g_budget:
                    allow[bi, 0, qi, :q_count] = True
                else:
                    top_g = np.argpartition(scores_np[bi, qi, :cg], -g_budget)[-g_budget:]
                    for gi in top_g:
                        s = gi * self.compress_ratio
                        allow[bi, 0, qi, s : s + self.compress_ratio] = True
                    tail_s = cg * self.compress_ratio
                    if tail_s < q_count:
                        allow[bi, 0, qi, tail_s:q_count] = True
        return mx.where(mx.array(allow), 0.0, -1e9).astype(hidden_states.dtype)


class Qwen4Attention(nn.Module):
    def __init__(self, cfg: ThinkerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim * 2, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(cfg)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, cache: ThinkerCache) -> mx.array:
        b, t, _ = x.shape
        qg = self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim * 2)
        q, gate = mx.split(qg, 2, axis=-1)
        gate = gate.reshape(b, t, self.num_heads * self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k = _apply_partial_rope(q, k, cos, sin, unsqueeze_dim=1)

        prev = cache.kv_caches.get(self.layer_idx)
        if prev is not None:
            k = mx.concatenate([prev[0], k], axis=2)
            v = mx.concatenate([prev[1], v], axis=2)
        cache.kv_caches[self.layer_idx] = (k, v)
        kv_len = k.shape[2]

        sparse_mask = self.indexer.select_mask(x, cos, sin, kv_len, cache, self.layer_idx)
        if sparse_mask is not None:
            mask = sparse_mask
        elif t > 1:
            mask = "causal"
        else:
            mask = None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, -1)
        out = out * mx.sigmoid(gate)
        return self.o_proj(out)


class Qwen4MLP(nn.Module):
    def __init__(self, hidden_size: int, inter_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
        self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, cfg: ThinkerConfig):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = SwitchGLU(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, bias=False)
        self.shared_expert = Qwen4MLP(cfg.hidden_size, cfg.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gates = self.gate(x)
        probs = mx.softmax(gates.astype(mx.float32), axis=-1)
        inds = mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-12)
        y = self.experts(x, inds)
        y = mx.sum(y.astype(mx.float32) * scores[..., None], axis=-2).astype(x.dtype)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return y + shared


class Qwen4DecoderLayer(nn.Module):
    def __init__(self, cfg: ThinkerConfig, layer_idx: int):
        super().__init__()
        self.layer_type = cfg.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(cfg, layer_idx)
        else:
            self.self_attn = Qwen4Attention(cfg, layer_idx)
        self.mlp = Qwen4SparseMoeBlock(cfg)
        ple_idx = cfg.ple_layer_ids.index(layer_idx + 1) if (layer_idx + 1) in cfg.ple_layer_ids else None
        self.ple = Qwen4PLELayer(cfg, layer_idx, ple_idx) if ple_idx is not None else None
        self.attn_hyper_connection = Qwen4GatedResidual(cfg, use_combine=True)
        self.mlp_hyper_connection = Qwen4GatedResidual(cfg, use_combine=True)

    def __call__(
        self,
        h: mx.array,
        cos: mx.array,
        sin: mx.array,
        cache: ThinkerCache,
        ple_input_ids_np: np.ndarray,
    ) -> mx.array:
        if self.ple is not None:
            h = h + self.ple(h, ple_input_ids_np, cache)

        x, hyper, inj = self.attn_hyper_connection(h)
        if self.layer_type == "linear_attention":
            out = self.linear_attn(x, cache)
        else:
            out = self.self_attn(x, cos, sin, cache)
        b, t, _ = out.shape
        h = hyper + (out[:, :, None, :] * inj[:, :, :, None]).reshape(b, t, -1)

        x, hyper, inj = self.mlp_hyper_connection(h)
        out = self.mlp(x)
        return hyper + (out[:, :, None, :] * inj[:, :, :, None]).reshape(b, t, -1)


@dataclass
class ThinkerCache:
    num_layers: int
    offset: int = 0
    kv_caches: dict[int, tuple[mx.array, mx.array]] = field(default_factory=dict)
    conv_states: list[Optional[mx.array]] = field(default_factory=list)
    recurrent_states: list[Optional[mx.array]] = field(default_factory=list)
    ple_conv_state: Optional[mx.array] = None
    ple_ngram_ctx: Optional[np.ndarray] = None
    indexer_keys: dict[int, mx.array] = field(default_factory=dict)
    indexer_tails: dict[int, Optional[mx.array]] = field(default_factory=dict)

    @classmethod
    def create(cls, cfg: ThinkerConfig) -> ThinkerCache:
        return cls(
            num_layers=cfg.num_hidden_layers,
            conv_states=[None] * cfg.num_hidden_layers,
            recurrent_states=[None] * cfg.num_hidden_layers,
        )


class Qwen4ThinkerModel(nn.Module):
    def __init__(self, cfg: ThinkerConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [Qwen4DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        self.rotary_emb = Qwen4RotaryEmbedding(cfg)
        self.hyper_connection_mixer = Qwen4GatedResidual(cfg, use_combine=False)

    def __call__(
        self,
        input_ids_np: np.ndarray,
        cache: ThinkerCache,
        *,
        inputs_embeds: Optional[mx.array] = None,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        b, t = input_ids_np.shape
        if inputs_embeds is None:
            x = self.embed_tokens(mx.array(input_ids_np, dtype=mx.int32)).astype(dtype)
        else:
            x = inputs_embeds.astype(dtype)
        pos_1d = mx.arange(t, dtype=mx.int32)[None, :] + cache.offset
        cos, sin = self.rotary_emb(pos_1d, dtype=dtype)
        h = mx.concatenate([x] * self.cfg.hc_count, axis=-1)
        for layer in self.layers:
            h = layer(h, cos, sin, cache, input_ids_np)
        cache.offset += t
        return self.hyper_connection_mixer(h)


class Qwen4ThinkerForCausalLM(nn.Module):
    def __init__(self, cfg: ThinkerConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen4ThinkerModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def __call__(
        self,
        input_ids_np: np.ndarray,
        cache: ThinkerCache,
        *,
        inputs_embeds: Optional[mx.array] = None,
        logits_to_keep: int = 1,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        h = self.model(input_ids_np, cache, inputs_embeds=inputs_embeds, dtype=dtype)
        if logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        return self.lm_head(h)
