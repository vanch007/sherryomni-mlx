"""Pure MLX CohereAsrV2 FastConformer Encoder + SwiGLU Acoustic Projector."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import AcousticConfig, SherryOmniConfig


class FastConformerRMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 2.44140625e-10):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class BatchNorm1dInference(nn.Module):
    """Inference-only BatchNorm1d in NLC format `[B, T, C]`."""

    def __init__(self, dims: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.bfloat16)
        self.bias = mx.zeros((dims,), dtype=mx.bfloat16)
        self.running_mean = mx.zeros((dims,), dtype=mx.bfloat16)
        self.running_var = mx.ones((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        inv = mx.rsqrt(self.running_var.astype(mx.float32) + self.eps)
        scale = self.weight.astype(mx.float32) * inv
        bias = self.bias.astype(mx.float32) - self.running_mean.astype(mx.float32) * scale
        return (x.astype(mx.float32) * scale + bias).astype(x.dtype)


class Subsampler(nn.Module):
    """3x stride-2 Conv2d subsampler operating in NHWC `[B, T, F, C]`."""

    def __init__(self, channels: int, num_mel_bins: int, hidden_size: int):
        super().__init__()
        # Layer indices mirror upstream ModuleList: 0=Conv, 1=SiLU, 2=DW, 3=PW, 4=SiLU, 5=DW, 6=PW, 7=SiLU
        self.conv0 = nn.Conv2d(1, channels, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels, bias=True)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv5 = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, groups=channels, bias=True)
        self.conv6 = nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.linear = nn.Linear(channels * (num_mel_bins // 8), hidden_size, bias=True)

    def _apply_conv(self, conv: nn.Conv2d, x: mx.array, lengths: mx.array, stride2: bool):
        x = conv(x)
        if stride2:
            lengths = (lengths + 1) // 2
        t_out = x.shape[1]
        mask = mx.arange(t_out)[None, :] < lengths[:, None]
        x = x * mask[:, :, None, None].astype(x.dtype)
        return x, lengths, mask

    def __call__(self, features: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
        # features: [B, T, F], mask: [B, T] bool
        lengths = mask.astype(mx.int32).sum(axis=1)
        x = (features * mask[:, :, None].astype(features.dtype))[..., None]  # [B, T, F, 1]
        x, lengths, _ = self._apply_conv(self.conv0, x, lengths, stride2=True)
        x = nn.silu(x)
        x, lengths, _ = self._apply_conv(self.conv2, x, lengths, stride2=True)
        x, lengths, _ = self._apply_conv(self.conv3, x, lengths, stride2=False)
        x = nn.silu(x)
        x, lengths, _ = self._apply_conv(self.conv5, x, lengths, stride2=True)
        x, lengths, out_mask = self._apply_conv(self.conv6, x, lengths, stride2=False)
        x = nn.silu(x)
        # PyTorch flatten(2) after transpose(1,2) is [B, T, C * F] (channel-major!).
        x = x.transpose(0, 1, 3, 2)  # [B, T, C, F]
        b, t, c, f = x.shape
        x = x.reshape(b, t, c * f)
        return self.linear(x), out_mask


class FastConformerMLP(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, inner, bias=True)
        self.up_proj = nn.Linear(width, inner, bias=True)
        self.down_proj = nn.Linear(inner, width, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class FastConformerAttention(nn.Module):
    def __init__(self, width: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=True)
        self.q_norm = FastConformerRMSNorm(self.head_dim, eps=eps)
        self.k_norm = FastConformerRMSNorm(self.head_dim, eps=eps)

    @staticmethod
    def _rotate(y: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        half = y.shape[-1] // 2
        left, right = y[..., :half], y[..., half:]
        rot = mx.concatenate([-right, left], axis=-1)
        return y * cos + rot * sin

    def __call__(
        self,
        x: mx.array,
        attn_mask: mx.array | None,
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, t, self.heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, t, self.heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self._rotate(q, cos, sin)
        k = self._rotate(k, cos, sin)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_mask)
        y = y.transpose(0, 2, 1, 3).reshape(b, t, -1)
        return self.o_proj(y)


class FastConformerConv(nn.Module):
    def __init__(self, width: int, kernel: int):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(width, 2 * width, kernel_size=1, bias=True)
        self.depthwise_conv = nn.Conv1d(
            width, width, kernel_size=kernel, padding=kernel // 2, groups=width, bias=True
        )
        self.norm = BatchNorm1dInference(width, eps=1e-5)
        self.pointwise_conv2 = nn.Conv1d(width, width, kernel_size=1, bias=True)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        # GLU along channel dim (last dim in NLC).
        p1 = self.pointwise_conv1(x)
        a, b = mx.split(p1, 2, axis=-1)
        y = a * mx.sigmoid(b)
        y = mx.where(mask[:, :, None], y, mx.zeros_like(y))
        y = self.depthwise_conv(y)
        y = nn.silu(self.norm(y))
        return self.pointwise_conv2(y)


class FastConformerBlock(nn.Module):
    def __init__(self, cfg: AcousticConfig):
        super().__init__()
        self.ff_scale = cfg.feed_forward_residual_scale
        self.norm_feed_forward1 = FastConformerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_feed_forward2 = FastConformerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_self_att = FastConformerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm_conv = FastConformerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.feed_forward1 = FastConformerMLP(cfg.hidden_size, cfg.intermediate_size)
        self.feed_forward2 = FastConformerMLP(cfg.hidden_size, cfg.intermediate_size)
        self.self_attn = FastConformerAttention(cfg.hidden_size, cfg.num_attention_heads, cfg.rms_norm_eps)
        self.conv = FastConformerConv(cfg.hidden_size, cfg.conv_kernel_size)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array,
        attn_mask: mx.array | None,
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        x = x + self.ff_scale * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), attn_mask, cos, sin)
        x = x + self.conv(self.norm_conv(x), mask)
        return x + self.ff_scale * self.feed_forward2(self.norm_feed_forward2(x))


class CohereAsrV2Encoder(nn.Module):
    def __init__(self, cfg: AcousticConfig):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.rope_theta = cfg.rope_theta
        self.subsampler = Subsampler(cfg.subsampling_conv_channels, cfg.num_mel_bins, cfg.hidden_size)
        self.layers = [FastConformerBlock(cfg) for _ in range(cfg.num_hidden_layers)]
        self.out_norm = FastConformerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        features: mx.array,
        mask: mx.array,
        *,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        x, valid = self.subsampler(features.astype(dtype), mask)
        seq_len = x.shape[1]
        # Match upstream: rates = (1 / theta**(dims/head_dim)).to(x.dtype).float()
        dims = mx.arange(0, self.head_dim, 2, dtype=mx.float32)
        rates = (1.0 / mx.power(self.rope_theta, dims / self.head_dim)).astype(dtype).astype(mx.float32)
        pos = mx.arange(seq_len, dtype=mx.float32)
        angles = mx.concatenate([pos[:, None] * rates[None, :]] * 2, axis=-1)  # [T, D]
        cos = mx.cos(angles).astype(dtype)[None, None, :, :]
        sin = mx.sin(angles).astype(dtype)[None, None, :, :]

        all_valid = bool(mx.all(valid).item())
        attn_mask = None if all_valid else valid[:, None, None, :]
        for layer in self.layers:
            x = layer(x, valid, attn_mask, cos, sin)
        return self.out_norm(x), valid


class FP32RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.eps)


class SherryAcousticProjector(nn.Module):
    """FP32 frame-pairing SwiGLU projector from FastConformer (1280*2) to Qwen4 (2048)."""

    def __init__(self, cfg: SherryOmniConfig):
        super().__init__()
        width = cfg.acoustic_config.hidden_size
        inner = cfg.projector_hidden_size
        out_dim = cfg.thinker_config.hidden_size
        self.scale = cfg.projector_scale
        self.norm0 = FP32RMSNorm(2 * width, eps=1e-6)
        self.linear1 = nn.Linear(2 * width, 2 * inner, bias=False)
        self.norm2 = FP32RMSNorm(inner, eps=1e-6)
        self.linear3 = nn.Linear(inner, out_dim, bias=False)
        self.norm4 = FP32RMSNorm(out_dim, eps=1e-6)

    def __call__(self, frames: mx.array) -> mx.array:
        # frames: [N, 1280] valid frames of one utterance.
        x = frames.astype(mx.float32)
        if x.shape[0] % 2 == 1:
            x = mx.pad(x, [(0, 1), (0, 0)])
        pairs = x.reshape(-1, 2 * frames.shape[-1])
        up = self.linear1(self.norm0(pairs))
        gate, val = mx.split(up, 2, axis=-1)
        h = self.norm2(nn.silu(gate) * val)
        return self.norm4(self.linear3(h)) * self.scale


class SherryAcousticTower(nn.Module):
    def __init__(self, cfg: SherryOmniConfig):
        super().__init__()
        self.encoder = CohereAsrV2Encoder(cfg.acoustic_config)
        self.projector = SherryAcousticProjector(cfg)

    def __call__(
        self,
        audio_features: mx.array,
        audio_mask: mx.array,
        *,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> list[mx.array]:
        encoded, valid = self.encoder(audio_features, audio_mask, dtype=dtype)
        valid_np = valid.tolist()
        clips: list[mx.array] = []
        for i, row_mask in enumerate(valid_np):
            n_valid = sum(1 for v in row_mask if v)
            clips.append(self.projector(encoded[i, :n_valid]).astype(dtype))
        return clips
