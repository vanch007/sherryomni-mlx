"""Pure MLX Qwen3OmniMoeCode2Wav vocoder (exact match to upstream modeling_qwen3_omni_moe.py)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from .config import Code2WavConfig


def _rotate_half(x: mx.array) -> mx.array:
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class CausalConv1d(nn.Module):
    """Exact match to Qwen3OmniMoeCausalConvNet (NLC format `[B, T, C]`)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.stride = stride
        self.eff_kernel = (kernel_size - 1) * dilation + 1
        self.padding = self.eff_kernel - self.stride

    def __call__(self, x: mx.array) -> mx.array:
        length = x.shape[1]
        n_frames = (length - self.eff_kernel + self.padding) / self.stride + 1
        ideal = (math.ceil(n_frames) - 1) * self.stride + (self.eff_kernel - self.padding)
        extra_pad = ideal - length
        if self.padding > 0 or extra_pad > 0:
            x = mx.pad(x, [(0, 0), (self.padding, extra_pad), (0, 0)])
        return self.conv(x)


class CausalTransConv1d(nn.Module):
    """Exact match to Qwen3OmniMoeCausalTransConvNet (symmetric trim of `kernel - stride` on both sides)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, bias: bool = True):
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, bias=bias)
        pad = math.ceil(kernel_size - stride)
        self.left_pad = pad
        self.right_pad = pad

    def __call__(self, x: mx.array) -> mx.array:
        y = self.conv(x)
        if self.left_pad > 0 or self.right_pad > 0:
            end = y.shape[1] - self.right_pad
            y = y[:, self.left_pad : end, :]
        return y


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, kernel_size=7, groups=dim, dilation=1)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim, bias=True)
        self.pwconv2 = nn.Linear(4 * dim, dim, bias=True)
        self.gamma = mx.full((dim,), 1e-6, dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        residual = x
        h = self.dwconv(x)
        h = self.norm(h)
        h = nn.gelu(self.pwconv1(h))
        h = self.pwconv2(h) * self.gamma
        return residual + h


class SnakeBeta(nn.Module):
    """SnakeBeta in NLC format `[B, T, C]`."""

    def __init__(self, dim: int):
        super().__init__()
        self.alpha = mx.zeros((dim,), dtype=mx.bfloat16)
        self.beta = mx.zeros((dim,), dtype=mx.bfloat16)
        self.eps = 1e-9

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        a = mx.exp(self.alpha.astype(mx.float32))[None, None, :]
        b = mx.exp(self.beta.astype(mx.float32))[None, None, :]
        s = mx.sin(xf * a)
        return (xf + (1.0 / (b + self.eps)) * (s * s)).astype(x.dtype)


class Code2WavRMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class Code2WavLayerScale(nn.Module):
    def __init__(self, dims: int, init_scale: float = 0.01):
        super().__init__()
        self.scale = mx.full((dims,), init_scale, dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.scale


class Code2WavAttention(nn.Module):
    def __init__(self, cfg: Code2WavConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.scale = self.head_dim**-0.5
        self.sliding_window = cfg.sliding_window
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array) -> mx.array:
        b, t, _ = x.shape
        q = self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t, -1))


class Code2WavMLP(nn.Module):
    def __init__(self, cfg: Code2WavConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Code2WavTransformerLayer(nn.Module):
    def __init__(self, cfg: Code2WavConfig):
        super().__init__()
        self.input_layernorm = Code2WavRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = Code2WavRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Code2WavAttention(cfg)
        self.mlp = Code2WavMLP(cfg)
        self.self_attn_layer_scale = Code2WavLayerScale(cfg.hidden_size, cfg.layer_scale_initial_scale)
        self.mlp_layer_scale = Code2WavLayerScale(cfg.hidden_size, cfg.layer_scale_initial_scale)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array) -> mx.array:
        x = x + self.self_attn_layer_scale(self.self_attn(self.input_layernorm(x), cos, sin, mask))
        x = x + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(x)))
        return x


class Code2WavTransformer(nn.Module):
    def __init__(self, cfg: Code2WavConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.layers = [Code2WavTransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = Code2WavRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        t = x.shape[1]
        pos = mx.arange(t, dtype=mx.float32)
        dims = mx.arange(0, self.head_dim, 2, dtype=mx.float32)
        inv_freq = 1.0 / mx.power(self.cfg.rope_theta, dims / self.head_dim)
        freqs = pos[:, None] * inv_freq[None, :]
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
        sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]

        # Sliding-window causal mask: allow j <= i and (i - j) < sliding_window.
        idx = mx.arange(t)
        diff = idx[:, None] - idx[None, :]
        allow = (diff >= 0) & (diff < self.cfg.sliding_window)
        mask = mx.where(allow, 0.0, -1e9).astype(x.dtype)[None, None, :, :]

        h = x
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        return self.norm(h)


class DecoderResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv1d(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv1d(dim, dim, kernel_size=1)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv1(self.act1(x))
        h = self.conv2(self.act2(h))
        return x + h


class DecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int):
        super().__init__()
        self.act0 = SnakeBeta(in_dim)
        self.up = CausalTransConv1d(in_dim, out_dim, kernel_size=2 * upsample_rate, stride=upsample_rate)
        self.res1 = DecoderResidualUnit(out_dim, dilation=1)
        self.res2 = DecoderResidualUnit(out_dim, dilation=3)
        self.res3 = DecoderResidualUnit(out_dim, dilation=9)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.up(self.act0(x))
        h = self.res1(h)
        h = self.res2(h)
        return self.res3(h)


class UpsampleStage(nn.Module):
    def __init__(self, dim: int, factor: int):
        super().__init__()
        self.conv = CausalTransConv1d(dim, dim, kernel_size=factor, stride=factor)
        self.convnext = ConvNeXtBlock(dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.convnext(self.conv(x))


class Qwen3OmniCode2Wav(nn.Module):
    """Decodes `[B, 16, T_frames]` RVQ codes into 24 kHz waveform `[B, 1, T_samples]`."""

    def __init__(self, cfg: Code2WavConfig):
        super().__init__()
        self.cfg = cfg
        total = 1
        for r in cfg.upsample_rates + cfg.upsampling_ratios:
            total *= r
        self.total_upsample = total
        self.code_embedding = nn.Embedding(cfg.codebook_size * cfg.num_quantizers, cfg.hidden_size)
        self._code_offset = mx.arange(cfg.num_quantizers, dtype=mx.int32)[None, :, None] * cfg.codebook_size
        self.pre_transformer = Code2WavTransformer(cfg)
        self.upsample = [UpsampleStage(cfg.hidden_size, f) for f in cfg.upsampling_ratios]
        self.dec_in = CausalConv1d(cfg.hidden_size, cfg.decoder_dim, kernel_size=7)
        self.dec_blocks = [
            DecoderBlock(cfg.decoder_dim // (2**i), cfg.decoder_dim // (2 ** (i + 1)), rate)
            for i, rate in enumerate(cfg.upsample_rates)
        ]
        out_dim = cfg.decoder_dim // (2 ** len(cfg.upsample_rates))
        self.dec_act = SnakeBeta(out_dim)
        self.dec_out = CausalConv1d(out_dim, 1, kernel_size=7)

    def __call__(self, codes: mx.array) -> mx.array:
        # codes: [B, 16, T]
        if codes.shape[1] != self.cfg.num_quantizers:
            raise ValueError(f"Expected {self.cfg.num_quantizers} quantizers, got {codes.shape[1]}")
        shifted = codes.astype(mx.int32) + self._code_offset
        h = self.code_embedding(shifted).mean(axis=1)  # [B, T, D]
        h = self.pre_transformer(h)
        for stage in self.upsample:
            h = stage(h)
        h = self.dec_in(h)
        for blk in self.dec_blocks:
            h = blk(h)
        wav = self.dec_out(self.dec_act(h))  # [B, T_samples, 1]
        return mx.clip(wav.transpose(0, 2, 1), -1.0, 1.0)

    def chunked_decode(
        self,
        codes: mx.array,
        chunk_size: int = 300,
        left_context_size: int = 25,
    ) -> mx.array:
        wavs = []
        start = 0
        total_t = codes.shape[-1]
        while start < total_t:
            end = min(start + chunk_size, total_t)
            ctx = left_context_size if start - left_context_size > 0 else start
            chunk = codes[:, :, start - ctx : end]
            wav_chunk = self(chunk).astype(mx.float32)
            mx.eval(wav_chunk)
            wavs.append(wav_chunk[:, :, ctx * self.total_upsample :])
            start = end
        return mx.concatenate(wavs, axis=-1) if wavs else mx.zeros((codes.shape[0], 1, 0), dtype=mx.float32)
