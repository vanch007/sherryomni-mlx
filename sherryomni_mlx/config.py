"""Typed configuration dataclasses for SherryOmni 1.0 (pure MLX)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ThinkerConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    layer_types: list[str] = field(default_factory=list)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str = "sigmoid"
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    num_experts: int = 256
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 1234
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    mrope_section: list[int] = field(default_factory=lambda: [11, 11, 10])
    bos_token_id: int = 248044
    eos_token_id: int = 248044

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ThinkerConfig:
        rp = d.get("rope_parameters") or {}
        layer_types = [
            "indexed_attention" if lt == "full_attention" else lt
            for lt in (d.get("layer_types") or [])
        ]
        if not layer_types:
            interval = int(d.get("full_attention_interval", 4))
            n = int(d.get("num_hidden_layers", 40))
            layer_types = [
                "linear_attention" if (i + 1) % interval else "indexed_attention"
                for i in range(n)
            ]
        eos = d.get("eos_token_id", 248044)
        if isinstance(eos, list):
            eos = int(eos[0])
        return cls(
            vocab_size=int(d.get("vocab_size", 248320)),
            hidden_size=int(d.get("hidden_size", 2048)),
            num_hidden_layers=int(d.get("num_hidden_layers", 40)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 2)),
            head_dim=int(d.get("head_dim", 256)),
            hidden_act=str(d.get("hidden_act", "silu")),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            attention_bias=bool(d.get("attention_bias", False)),
            max_position_embeddings=int(d.get("max_position_embeddings", 1048576)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            layer_types=layer_types,
            linear_conv_kernel_dim=int(d.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(d.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(d.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(d.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(d.get("linear_num_value_heads", 32)),
            output_gate_type=str(d.get("output_gate_type") or d.get("hidden_act", "sigmoid")),
            moe_intermediate_size=int(d.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(d.get("shared_expert_intermediate_size", 512)),
            num_experts=int(d.get("num_experts", 256)),
            num_experts_per_tok=int(d.get("num_experts_per_tok", 8)),
            norm_topk_prob=bool(d.get("norm_topk_prob", True)),
            hc_count=int(d.get("hc_count", 4)),
            hc_lowrank=int(d.get("hc_lowrank", 256)),
            ple_layer_ids=list(d.get("ple_layer_ids") or []),
            ple_embed_dim=int(d.get("ple_embed_dim") or d.get("hidden_size", 2048)),
            ple_conv_kernel_size=int(d.get("ple_conv_kernel_size", 4)),
            ngram_size=int(d.get("ngram_size", 3)),
            heads_per_ngram=int(d.get("heads_per_ngram", 8)),
            ngram_vocab_size_base=int(d.get("ngram_vocab_size_base", 10_000_000)),
            make_ngram_vocab_size_divisible_by=int(d.get("make_ngram_vocab_size_divisible_by", 512)),
            split_ngram_parts=int(d.get("split_ngram_parts", 128)),
            seed=int(d.get("seed", 1234)),
            indexer_n_heads=int(d.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(d.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(d.get("indexer_head_dim", 128)),
            indexer_budget=int(d.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(d.get("indexer_compress_ratio", 4)),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", d.get("partial_rotary_factor", 0.25))),
            rope_theta=float(rp.get("rope_theta", 10_000_000.0)),
            mrope_section=list(rp.get("mrope_section", [11, 11, 10])),
            bos_token_id=int(d.get("bos_token_id", 248044)),
            eos_token_id=int(eos),
        )


@dataclass
class AcousticConfig:
    hidden_size: int = 1280
    num_hidden_layers: int = 48
    num_attention_heads: int = 8
    intermediate_size: int = 3840
    hidden_act: str = "silu"
    rms_norm_eps: float = 2.44140625e-10
    rope_theta: float = 10000.0
    conv_kernel_size: int = 9
    subsampling_factor: int = 8
    subsampling_conv_channels: int = 256
    subsampling_conv_kernel_size: int = 3
    subsampling_conv_stride: int = 2
    num_mel_bins: int = 128
    feed_forward_residual_scale: float = 0.5
    qk_norm: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AcousticConfig:
        rp = d.get("rope_parameters") or {}
        return cls(
            hidden_size=int(d.get("hidden_size", 1280)),
            num_hidden_layers=int(d.get("num_hidden_layers", 48)),
            num_attention_heads=int(d.get("num_attention_heads", 8)),
            intermediate_size=int(d.get("intermediate_size", 3840)),
            hidden_act=str(d.get("hidden_act", "silu")),
            rms_norm_eps=float(d.get("rms_norm_eps", 2.44140625e-10)),
            rope_theta=float(rp.get("rope_theta", 10000.0)),
            conv_kernel_size=int(d.get("conv_kernel_size", 9)),
            subsampling_factor=int(d.get("subsampling_factor", 8)),
            subsampling_conv_channels=int(d.get("subsampling_conv_channels", 256)),
            subsampling_conv_kernel_size=int(d.get("subsampling_conv_kernel_size", 3)),
            subsampling_conv_stride=int(d.get("subsampling_conv_stride", 2)),
            num_mel_bins=int(d.get("num_mel_bins", 128)),
            feed_forward_residual_scale=float(d.get("feed_forward_residual_scale", 0.5)),
            qk_norm=bool(d.get("qk_norm", True)),
        )


@dataclass
class CodePredictorConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 5
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    vocab_size: int = 2048
    num_code_groups: int = 16
    attention_bias: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CodePredictorConfig:
        return cls(
            hidden_size=int(d.get("hidden_size", 1024)),
            intermediate_size=int(d.get("intermediate_size", 3072)),
            num_hidden_layers=int(d.get("num_hidden_layers", 5)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 8)),
            head_dim=int(d.get("head_dim", 128)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=float(d.get("rope_theta", 1_000_000.0)),
            vocab_size=int(d.get("vocab_size", 2048)),
            num_code_groups=int(d.get("num_code_groups", 16)),
            attention_bias=bool(d.get("attention_bias", False)),
        )


@dataclass
class TalkerTextConfig:
    hidden_size: int = 1024
    intermediate_size: int = 2048
    moe_intermediate_size: int = 384
    shared_expert_intermediate_size: int = 768
    num_hidden_layers: int = 20
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    num_experts: int = 128
    num_experts_per_tok: int = 6
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    mrope_section: list[int] = field(default_factory=lambda: [24, 20, 20])
    vocab_size: int = 3072
    max_position_embeddings: int = 65536
    attention_bias: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TalkerTextConfig:
        rs = d.get("rope_scaling") or {}
        return cls(
            hidden_size=int(d.get("hidden_size", 1024)),
            intermediate_size=int(d.get("intermediate_size", 2048)),
            moe_intermediate_size=int(d.get("moe_intermediate_size", 384)),
            shared_expert_intermediate_size=int(d.get("shared_expert_intermediate_size", 768)),
            num_hidden_layers=int(d.get("num_hidden_layers", 20)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 2)),
            head_dim=int(d.get("head_dim", 128)),
            num_experts=int(d.get("num_experts", 128)),
            num_experts_per_tok=int(d.get("num_experts_per_tok", 6)),
            norm_topk_prob=bool(d.get("norm_topk_prob", True)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
            rope_theta=float(d.get("rope_theta", 1_000_000.0)),
            mrope_section=list(rs.get("mrope_section", [24, 20, 20])),
            vocab_size=int(d.get("vocab_size", 3072)),
            max_position_embeddings=int(d.get("max_position_embeddings", 65536)),
            attention_bias=bool(d.get("attention_bias", False)),
        )


@dataclass
class TalkerConfig:
    text_config: TalkerTextConfig = field(default_factory=TalkerTextConfig)
    code_predictor_config: CodePredictorConfig = field(default_factory=CodePredictorConfig)
    thinker_hidden_size: int = 2048
    num_code_groups: int = 16
    codec_bos_id: int = 2149
    codec_eos_token_id: int = 2150
    codec_nothink_id: int = 2155
    codec_pad_id: int = 2148
    codec_think_bos_id: int = 2156
    codec_think_eos_id: int = 2157
    speaker_id: dict[str, int] = field(
        default_factory=lambda: {
            "dave": 2301,
            "alba": 2302,
            "bruno": 2303,
            "clara": 2304,
            "mateo": 2305,
            "piper": 2306,
        }
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TalkerConfig:
        return cls(
            text_config=TalkerTextConfig.from_dict(d.get("text_config") or {}),
            code_predictor_config=CodePredictorConfig.from_dict(d.get("code_predictor_config") or {}),
            thinker_hidden_size=int(d.get("thinker_hidden_size", 2048)),
            num_code_groups=int(d.get("num_code_groups", 16)),
            codec_bos_id=int(d.get("codec_bos_id", 2149)),
            codec_eos_token_id=int(d.get("codec_eos_token_id", 2150)),
            codec_nothink_id=int(d.get("codec_nothink_id", 2155)),
            codec_pad_id=int(d.get("codec_pad_id", 2148)),
            codec_think_bos_id=int(d.get("codec_think_bos_id", 2156)),
            codec_think_eos_id=int(d.get("codec_think_eos_id", 2157)),
            speaker_id={k.lower(): int(v) for k, v in (d.get("speaker_id") or {}).items()},
        )


@dataclass
class Code2WavConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 8
    num_attention_heads: int = 16
    num_key_value_heads: int = 16
    codebook_size: int = 2048
    decoder_dim: int = 1536
    num_quantizers: int = 16
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    layer_scale_initial_scale: float = 0.01
    sliding_window: int = 72
    upsample_rates: list[int] = field(default_factory=lambda: [8, 5, 4, 3])
    upsampling_ratios: list[int] = field(default_factory=lambda: [2, 2])
    attention_bias: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Code2WavConfig:
        return cls(
            hidden_size=int(d.get("hidden_size", 1024)),
            intermediate_size=int(d.get("intermediate_size", 3072)),
            num_hidden_layers=int(d.get("num_hidden_layers", 8)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 16)),
            codebook_size=int(d.get("codebook_size", 2048)),
            decoder_dim=int(d.get("decoder_dim", 1536)),
            num_quantizers=int(d.get("num_quantizers", 16)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            rope_theta=float(d.get("rope_theta", 10000.0)),
            layer_scale_initial_scale=float(d.get("layer_scale_initial_scale", 0.01)),
            sliding_window=int(d.get("sliding_window", 72)),
            upsample_rates=list(d.get("upsample_rates", [8, 5, 4, 3])),
            upsampling_ratios=list(d.get("upsampling_ratios", [2, 2])),
            attention_bias=bool(d.get("attention_bias", False)),
        )


@dataclass
class SherryOmniConfig:
    thinker_config: ThinkerConfig = field(default_factory=ThinkerConfig)
    acoustic_config: AcousticConfig = field(default_factory=AcousticConfig)
    talker_config: TalkerConfig = field(default_factory=TalkerConfig)
    code2wav_config: Code2WavConfig = field(default_factory=Code2WavConfig)
    audio_token_id: int = 248076
    chat_end_token_id: int = 248046
    im_start_token_id: int = 151644
    im_end_token_id: int = 151645
    user_token_id: int = 872
    assistant_token_id: int = 77091
    system_token_id: int = 8948
    tts_bos_token_id: int = 151672
    tts_eos_token_id: int = 151673
    tts_pad_token_id: int = 151671
    sherry_speaker: str = "dave"
    enable_audio_output: bool = True
    speech_context_length: int = 8192
    speech_vocab_size: int = 152064
    projector_hidden_size: int = 1536
    projector_scale: float = 0.0115
    acoustic_adapter_rank: int = 0
    eos_token_ids: list[int] = field(default_factory=lambda: [248044, 248046])

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SherryOmniConfig:
        thinker = ThinkerConfig.from_dict(d.get("thinker_config") or {})
        stops = [thinker.eos_token_id]
        chat_end = int(d.get("chat_end_token_id", 248046))
        if chat_end < thinker.vocab_size and chat_end not in stops:
            stops.append(chat_end)
        return cls(
            thinker_config=thinker,
            acoustic_config=AcousticConfig.from_dict(d.get("acoustic_config") or {}),
            talker_config=TalkerConfig.from_dict(d.get("talker_config") or {}),
            code2wav_config=Code2WavConfig.from_dict(d.get("code2wav_config") or {}),
            audio_token_id=int(d.get("audio_token_id", 248076)),
            chat_end_token_id=chat_end,
            im_start_token_id=int(d.get("im_start_token_id", 151644)),
            im_end_token_id=int(d.get("im_end_token_id", 151645)),
            user_token_id=int(d.get("user_token_id", 872)),
            assistant_token_id=int(d.get("assistant_token_id", 77091)),
            system_token_id=int(d.get("system_token_id", 8948)),
            tts_bos_token_id=int(d.get("tts_bos_token_id", 151672)),
            tts_eos_token_id=int(d.get("tts_eos_token_id", 151673)),
            tts_pad_token_id=int(d.get("tts_pad_token_id", 151671)),
            sherry_speaker=str(d.get("sherry_speaker", "dave")),
            enable_audio_output=bool(d.get("enable_audio_output", True)),
            speech_context_length=int(d.get("speech_context_length", 8192)),
            speech_vocab_size=int(d.get("speech_vocab_size", 152064)),
            projector_hidden_size=int(d.get("projector_hidden_size", 1536)),
            projector_scale=float(d.get("projector_scale", 0.0115)),
            acoustic_adapter_rank=int(d.get("acoustic_adapter_rank", 0)),
            eos_token_ids=stops,
        )

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> SherryOmniConfig:
        p = Path(model_dir) / "config.json"
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
