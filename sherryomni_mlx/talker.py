"""Pure MLX SherryTalker (20L MoE 128E top-6 + 5L CodePredictor + 6 voices)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from .config import CodePredictorConfig, SherryOmniConfig, TalkerConfig, TalkerTextConfig
from .switch_layers import SwitchGLU


def _rotate_half(x: mx.array) -> mx.array:
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class TalkerRMSNorm(nn.Module):
    """Standard `weight * rmsnorm(x)` (NOT zero-centered)."""

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class TalkerResizeMLP(nn.Module):
    def __init__(self, in_dim: int, inter_dim: int, out_dim: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(in_dim, inter_dim, bias=True)
        self.linear_fc2 = nn.Linear(inter_dim, out_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.silu(self.linear_fc1(x)))


class TalkerMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TalkerSparseMoeBlock(nn.Module):
    def __init__(self, cfg: TalkerTextConfig):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.experts = SwitchGLU(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, bias=False)
        self.shared_expert = TalkerMLP(cfg.hidden_size, cfg.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        probs = mx.softmax(self.gate(x).astype(mx.float32), axis=-1)
        inds = mx.argpartition(probs, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-12)
        y = self.experts(x, inds)
        y = mx.sum(y.astype(mx.float32) * scores[..., None], axis=-2).astype(x.dtype)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return y + shared


class TalkerAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        bias: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(hidden, num_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden, num_kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden, bias=bias)
        self.q_norm = TalkerRMSNorm(head_dim, eps=eps)
        self.k_norm = TalkerRMSNorm(head_dim, eps=eps)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        kv_cache: Optional[tuple[mx.array, mx.array]],
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        c = cos[:, None, :, :]
        s = sin[:, None, :, :]
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        if kv_cache is not None:
            k = mx.concatenate([kv_cache[0], k], axis=2)
            v = mx.concatenate([kv_cache[1], v], axis=2)
        mask = "causal" if t > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, t, -1)
        return self.o_proj(out), (k, v)


class CodePredictorLayer(nn.Module):
    def __init__(self, cfg: CodePredictorConfig):
        super().__init__()
        self.input_layernorm = TalkerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = TalkerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = TalkerAttention(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.attention_bias
        )
        self.mlp = TalkerMLP(cfg.hidden_size, cfg.intermediate_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, kv_cache):
        h, kv = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, kv


class CodePredictor(nn.Module):
    """5-layer dense Qwen3 predictor emitting residual codec layers 1..15 per audio frame."""

    def __init__(self, cfg: CodePredictorConfig):
        super().__init__()
        self.cfg = cfg
        n_res = cfg.num_code_groups - 1
        self.codec_embedding = [nn.Embedding(cfg.vocab_size, cfg.hidden_size) for _ in range(n_res)]
        self.layers = [CodePredictorLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = TalkerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = [nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) for _ in range(n_res)]
        dims = mx.arange(0, cfg.head_dim, 2, dtype=mx.float32)
        self._inv_freq = 1.0 / mx.power(cfg.rope_theta, dims / cfg.head_dim)

    def _rope(self, start: int, length: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        pos = mx.arange(start, start + length, dtype=mx.float32)
        freqs = pos[:, None] * self._inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb).astype(dtype)[None, :, :], mx.sin(emb).astype(dtype)[None, :, :]

    def predict_residuals(
        self,
        past_hidden: mx.array,
        first_code_embed: mx.array,
        *,
        do_sample: bool = True,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 0.8,
    ) -> tuple[list[mx.array], mx.array]:
        """Returns `(list of 15 [B,1] token ids, sum of 15 [B,1,D] embeddings)`."""
        x = mx.concatenate([past_hidden, first_code_embed], axis=1)  # [B, 2, D]
        dtype = x.dtype
        kvs: list[Optional[tuple[mx.array, mx.array]]] = [None] * len(self.layers)
        res_ids: list[mx.array] = []
        res_embs: list[mx.array] = []
        n_res = self.cfg.num_code_groups - 1
        offset = 0

        for step in range(n_res):
            cos, sin = self._rope(offset, x.shape[1], dtype)
            offset += x.shape[1]
            h = x
            for li, layer in enumerate(self.layers):
                h, kvs[li] = layer(h, cos, sin, kvs[li])
            h = self.norm(h[:, -1:, :])
            logits = self.lm_head[step](h)[:, 0, :]
            tok = sample_logits(logits, do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p)
            res_ids.append(tok)
            emb = self.codec_embedding[step](tok)  # [B, 1, D]
            res_embs.append(emb)
            x = emb
        return res_ids, sum(res_embs)


class TalkerDecoderLayer(nn.Module):
    def __init__(self, cfg: TalkerTextConfig):
        super().__init__()
        self.input_layernorm = TalkerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = TalkerRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = TalkerAttention(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.attention_bias
        )
        self.mlp = TalkerSparseMoeBlock(cfg)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, kv_cache):
        h, kv = self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        x = x + h
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, kv


def sample_logits(
    logits: mx.array,
    *,
    do_sample: bool = True,
    temperature: float = 0.9,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    history: Optional[list[int]] = None,
    suppress_mask: Optional[mx.array] = None,
) -> mx.array:
    """Sample next token `[B, 1]` int32 from `[B, V]` logits."""
    l = logits.astype(mx.float32)
    if repetition_penalty != 1.0 and history:
        import numpy as np

        uniq = sorted(set(history))
        l_np = np.array(l)
        for tid in uniq:
            v = l_np[:, tid]
            l_np[:, tid] = np.where(v > 0, v / repetition_penalty, v * repetition_penalty)
        l = mx.array(l_np, dtype=mx.float32)
    if suppress_mask is not None:
        l = mx.where(suppress_mask[None, :], -1e9, l)
    if not do_sample or temperature <= 0.0:
        return mx.argmax(l, axis=-1, keepdims=True).astype(mx.int32)
    l = l / temperature
    vocab = l.shape[-1]
    if 0 < top_k < vocab:
        kth_vals = mx.sort(l, axis=-1)[:, -top_k : -top_k + 1]
        l = mx.where(l < kth_vals, -1e9, l)
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(l, axis=-1)
        order = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, order, axis=-1)
        cumsum = mx.cumsum(sorted_probs, axis=-1)
        drop = (cumsum - sorted_probs) > top_p
        sorted_logits = mx.take_along_axis(l, order, axis=-1)
        sorted_logits = mx.where(drop, -1e9, sorted_logits)
        inv = mx.argsort(order, axis=-1)
        l = mx.take_along_axis(sorted_logits, inv, axis=-1)
    return mx.random.categorical(l)[:, None].astype(mx.int32)


@dataclass
class TalkerCache:
    offset: int = 0
    kvs: list[Optional[tuple[mx.array, mx.array]]] = field(default_factory=list)


class SherryTalker(nn.Module):
    def __init__(self, omni_cfg: SherryOmniConfig):
        super().__init__()
        self.omni_cfg = omni_cfg
        cfg: TalkerConfig = omni_cfg.talker_config
        self.cfg = cfg
        tcfg = cfg.text_config
        self.speech_embedding = nn.Embedding(omni_cfg.speech_vocab_size, cfg.thinker_hidden_size)
        self.text_projection = TalkerResizeMLP(cfg.thinker_hidden_size, tcfg.intermediate_size, tcfg.hidden_size)
        self.hidden_projection = TalkerResizeMLP(cfg.thinker_hidden_size, tcfg.intermediate_size, tcfg.hidden_size)
        self.codec_embedding = nn.Embedding(tcfg.vocab_size, tcfg.hidden_size)
        self.layers = [TalkerDecoderLayer(tcfg) for _ in range(tcfg.num_hidden_layers)]
        self.norm = TalkerRMSNorm(tcfg.hidden_size, tcfg.rms_norm_eps)
        self.codec_head = nn.Linear(tcfg.hidden_size, tcfg.vocab_size, bias=False)
        self.code_predictor = CodePredictor(cfg.code_predictor_config)
        dims = mx.arange(0, tcfg.head_dim, 2, dtype=mx.float32)
        self._inv_freq = 1.0 / mx.power(tcfg.rope_theta, dims / tcfg.head_dim)
        # Suppress reserved codec tokens [vocab-1024 .. vocab-1] except codec_eos_token_id.
        stop = cfg.codec_eos_token_id
        sup = [i >= (tcfg.vocab_size - 1024) and i != stop for i in range(tcfg.vocab_size)]
        self._suppress_mask = mx.array(sup, dtype=mx.bool_)

    def _rope(self, start: int, length: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        pos = mx.arange(start, start + length, dtype=mx.float32)
        freqs = pos[:, None] * self._inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb).astype(dtype)[None, :, :], mx.sin(emb).astype(dtype)[None, :, :]

    def _forward_backbone(self, inputs_embeds: mx.array, cache: TalkerCache) -> tuple[mx.array, mx.array]:
        cos, sin = self._rope(cache.offset, inputs_embeds.shape[1], inputs_embeds.dtype)
        cache.offset += inputs_embeds.shape[1]
        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            h, cache.kvs[i] = layer(h, cos, sin, cache.kvs[i])
        h = self.norm(h)
        logits = self.codec_head(h[:, -1:, :])[:, 0, :]
        return h[:, -1:, :], logits

    def build_prompt(
        self,
        ids: list[int],
        start: int,
        speaker: str,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Exact match to PR #52381 `_get_talker_assistant_parts`."""
        voice = speaker.strip().lower()
        if voice not in self.cfg.speaker_id:
            raise ValueError(f"Unknown speaker {speaker!r}; choose from {sorted(self.cfg.speaker_id)}")
        spk_id = self.cfg.speaker_id[voice]
        ids_mx = mx.array([ids], dtype=mx.int32)
        embeds = self.speech_embedding(ids_mx).astype(dtype)
        ctrl = mx.array([[self.omni_cfg.tts_bos_token_id, self.omni_cfg.tts_eos_token_id, self.omni_cfg.tts_pad_token_id]], dtype=mx.int32)
        ctrl_proj = self.text_projection(self.speech_embedding(ctrl).astype(dtype))
        bos, eos, pad = mx.split(ctrl_proj, 3, axis=1)

        assistant_hidden = self.text_projection(embeds[:, start:])
        assistant_text = mx.concatenate(
            [assistant_hidden[:, :3], mx.repeat(pad, 4, axis=1), bos, assistant_hidden[:, 3:4]],
            axis=1,
        )
        codec_special = mx.array(
            [[
                self.cfg.codec_nothink_id,
                self.cfg.codec_think_bos_id,
                self.cfg.codec_think_eos_id,
                spk_id,
                self.cfg.codec_pad_id,
                self.cfg.codec_bos_id,
            ]],
            dtype=mx.int32,
        )
        zeros = mx.zeros((1, 3, self.cfg.text_config.hidden_size), dtype=dtype)
        assistant_codec = mx.concatenate([zeros, self.codec_embedding(codec_special).astype(dtype)], axis=1)
        assistant = assistant_text + assistant_codec
        trailing = mx.concatenate([assistant_hidden[:, 4:], eos], axis=1)
        prompt = mx.concatenate([self.text_projection(embeds[:, :start]), assistant], axis=1)
        return prompt, trailing, pad

    def generate_codes(
        self,
        ids: list[int],
        start: int,
        speaker: str = "dave",
        *,
        max_new_tokens: int = 1024,
        do_sample: bool = True,
        temperature: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.05,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> mx.array:
        """Autoregressively synthesize `[1, 16, T_frames]` codec matrix."""
        prompt, trailing, pad = self.build_prompt(ids, start, speaker, dtype=dtype)
        cache = TalkerCache(kvs=[None] * len(self.layers))
        stop = self.cfg.codec_eos_token_id
        frames: list[mx.array] = []
        history: list[int] = []

        # Step 0: prefill
        past_h, logits = self._forward_backbone(prompt, cache)
        next_tok = sample_logits(
            logits,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            history=history,
            suppress_mask=self._suppress_mask,
        )
        mx.eval(next_tok, past_h)
        tok_id = int(next_tok.item())
        step = 0

        while tok_id != stop and step < max_new_tokens:
            history.append(tok_id)
            first_emb = self.codec_embedding(next_tok).astype(dtype)
            res_ids, res_emb_sum = self.code_predictor.predict_residuals(
                past_h, first_emb, do_sample=do_sample, temperature=temperature, top_k=50, top_p=0.8
            )
            frame_codes = mx.concatenate([next_tok] + res_ids, axis=1)  # [1, 16]
            mx.eval(frame_codes, res_emb_sum)
            frames.append(frame_codes)

            step_embed = (first_emb + res_emb_sum.astype(dtype))
            if step < trailing.shape[1]:
                step_embed = step_embed + trailing[:, step : step + 1, :]
            else:
                step_embed = step_embed + pad
            past_h, logits = self._forward_backbone(step_embed, cache)
            next_tok = sample_logits(
                logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                history=history,
                suppress_mask=self._suppress_mask,
            )
            mx.eval(next_tok, past_h)
            tok_id = int(next_tok.item())
            step += 1

        if not frames:
            return mx.zeros((1, self.cfg.num_code_groups, 0), dtype=mx.int32)
        # [T, 16] -> [1, 16, T]
        return mx.stack(frames, axis=0).transpose(1, 2, 0)
