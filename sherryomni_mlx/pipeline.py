"""End-to-end pure MLX SherryOmni 1.0 inference pipeline with telemetry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from .acoustic import SherryAcousticTower
from .audio import OUT_SAMPLE_RATE, load_audio, save_wav
from .code2wav import Qwen3OmniCode2Wav
from .config import SherryOmniConfig
from .ngram import QuantizedNgramStore
from .processor import SherryOmniProcessor, parse_think_and_answer, parse_tool_calls
from .switch_layers import QuantizedSwitchLinear
from .talker import SherryTalker
from .thinker import Qwen4ThinkerForCausalLM, ThinkerCache


def _resolve_model_dir(model_dir: str | Path) -> Path:
    """Accept a local directory or a Hugging Face repo ID (`org/repo`) and download if needed."""
    p = Path(model_dir).expanduser()
    if p.exists():
        return p
    raw = str(model_dir).strip()
    if raw.count("/") == 1 and not raw.startswith(("/", ".", "~")):
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=raw))
    return p


def _replace_quantized_modules(root: nn.Module, weights: dict[str, mx.array], bits: int, group_size: int) -> None:
    """Upgrade Linear/Embedding/SwitchLinear leaves to quantized equivalents when `.scales` exists."""
    scales_bases = {k[: -len(".scales")] for k in weights if k.endswith(".scales")}
    updates: list[tuple[str, nn.Module]] = []

    for path, module in root.named_modules():
        if path not in scales_bases:
            continue
        if isinstance(module, nn.Linear):
            out_dim, in_dim = module.weight.shape
            ql = nn.QuantizedLinear(in_dim, out_dim, bias=("bias" in module), group_size=group_size, bits=bits, mode="affine")
            updates.append((path, ql))
        elif isinstance(module, nn.Embedding):
            num_emb, dims = module.weight.shape
            qe = nn.QuantizedEmbedding(num_emb, dims, group_size=group_size, bits=bits, mode="affine")
            updates.append((path, qe))
        elif type(module).__name__ == "SwitchLinear":
            n_exp, out_dim, in_dim = module.weight.shape
            qs = QuantizedSwitchLinear(in_dim, out_dim, n_exp, bias=("bias" in module), group_size=group_size, bits=bits, mode="affine")
            updates.append((path, qs))

    if updates:
        root.update_modules(updates) if hasattr(root, "update_modules") and isinstance(updates, dict) else _apply_module_updates(root, updates)


def _apply_module_updates(root: nn.Module, updates: list[tuple[str, nn.Module]]) -> None:
    for path, new_mod in updates:
        parts = path.split(".")
        parent: Any = root
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() and isinstance(parent, list) else getattr(parent, part)
        last = parts[-1]
        if last.isdigit() and isinstance(parent, list):
            parent[int(last)] = new_mod
        else:
            setattr(parent, last, new_mod)


def _load_safetensors_dir(folder: Path) -> dict[str, mx.array]:
    weights: dict[str, mx.array] = {}
    for p in sorted(folder.glob("*.safetensors")):
        if p.name.startswith("._"):
            continue
        weights.update(mx.load(str(p)))
    return weights


def _verify_and_load(module: nn.Module, weights: dict[str, mx.array], name: str) -> None:
    from mlx.utils import tree_flatten

    model_keys = {k for k, _ in tree_flatten(module.parameters())}
    extra = sorted(set(weights.keys()) - model_keys)
    missing = sorted(model_keys - set(weights.keys()))
    if missing or extra:
        raise RuntimeError(
            f"[{name}] weight mismatch: missing={len(missing)} (e.g. {missing[:5]}), extra={len(extra)} (e.g. {extra[:5]})"
        )
    module.load_weights(list(weights.items()), strict=True)
    mx.eval(module.parameters())


@dataclass
class GenerationResult:
    prompt: str
    raw_text: str
    reasoning: str
    answer: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    waveform: Optional[np.ndarray] = None
    sample_rate: int = OUT_SAMPLE_RATE
    metrics: dict[str, Any] = field(default_factory=dict)


class SherryOmniPipeline:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        mmap_ngram: bool = False,
        enable_audio_output: bool = True,
        dtype: mx.Dtype = mx.bfloat16,
    ):
        self.model_dir = _resolve_model_dir(model_dir)
        self.mmap_ngram = mmap_ngram
        self.dtype = dtype
        self.config = SherryOmniConfig.from_dir(self.model_dir)
        self.processor = SherryOmniProcessor.from_dir(self.model_dir, self.config)
        self.enable_audio_output = enable_audio_output and self.config.enable_audio_output

        t0 = time.perf_counter()
        mx.reset_peak_memory()

        # 1) Acoustic tower
        self.acoustic = SherryAcousticTower(self.config)
        ac_cfg = json.loads((self.model_dir / "acoustic" / "mlx_config.json").read_text())
        ac_w = _load_safetensors_dir(self.model_dir / "acoustic")
        _replace_quantized_modules(self.acoustic, ac_w, bits=ac_cfg["bits"], group_size=ac_cfg["group_size"])
        _verify_and_load(self.acoustic, ac_w, "acoustic")
        del ac_w

        # 2) Thinker + N-gram store
        self.thinker = Qwen4ThinkerForCausalLM(self.config.thinker_config)
        th_cfg = json.loads((self.model_dir / "thinker" / "mlx_config.json").read_text())
        th_w = _load_safetensors_dir(self.model_dir / "thinker")
        # Verify & strip deterministic PLE hash buffers stored in checkpoint.
        for li, layer in enumerate(self.thinker.model.layers):
            if layer.ple is None:
                continue
            ht = layer.ple.ple_embedding.hash_table
            prefix = f"model.layers.{li}.ple.ple_embedding."
            for bname, expected in (
                ("layer_multipliers", ht.multipliers),
                ("ngram_heads_offsets", ht.head_offsets),
                ("ngram_heads_vocab_sizes", ht.head_vocab_sizes),
            ):
                bk = prefix + bname
                if bk in th_w:
                    saved = np.array(th_w.pop(bk), dtype=np.int64)
                    if not np.array_equal(saved, expected):
                        raise RuntimeError(f"PLE buffer mismatch for {bk}: saved={saved} vs expected={expected}")
        _replace_quantized_modules(self.thinker, th_w, bits=th_cfg["bits"], group_size=th_cfg["group_size"])
        _verify_and_load(self.thinker, th_w, "thinker")
        del th_w

        self.ngram_store = QuantizedNgramStore.load(self.model_dir / "ngram", mmap=mmap_ngram)
        for layer in self.thinker.model.layers:
            if layer.ple is not None:
                layer.ple.ple_embedding.attach_store(self.ngram_store)
        if not mmap_ngram:
            mx.eval(self.ngram_store.weight, self.ngram_store.scales, self.ngram_store.biases)

        # 3) Talker & Code2Wav
        self.talker: Optional[SherryTalker] = None
        self.code2wav: Optional[Qwen3OmniCode2Wav] = None
        if self.enable_audio_output:
            self.talker = SherryTalker(self.config)
            tk_cfg = json.loads((self.model_dir / "talker" / "mlx_config.json").read_text())
            tk_w = _load_safetensors_dir(self.model_dir / "talker")
            _replace_quantized_modules(self.talker, tk_w, bits=tk_cfg["bits"], group_size=tk_cfg["group_size"])
            _verify_and_load(self.talker, tk_w, "talker")
            del tk_w

            self.code2wav = Qwen3OmniCode2Wav(self.config.code2wav_config)
            c2w_w = _load_safetensors_dir(self.model_dir / "code2wav")
            _verify_and_load(self.code2wav, c2w_w, "code2wav")
            del c2w_w

        self.load_time_s = time.perf_counter() - t0
        self.load_active_gb = mx.get_active_memory() / (1024**3)
        self.load_peak_gb = mx.get_peak_memory() / (1024**3)

    def _build_multimodal_embeds(self, inputs: dict[str, Any]) -> tuple[mx.array, float]:
        input_ids_np: np.ndarray = inputs["input_ids"]
        embeds = self.thinker.model.embed_tokens(mx.array(input_ids_np, dtype=mx.int32)).astype(self.dtype)
        t_enc = 0.0
        if inputs["audio_features"] is not None:
            t0 = time.perf_counter()
            clips = self.acoustic(inputs["audio_features"], inputs["audio_mask"], dtype=self.dtype)
            mx.eval(*clips)
            t_enc = time.perf_counter() - t0
            cat_clips = mx.concatenate(clips, axis=0)
            mask_np = input_ids_np[0] == self.processor.audio_token_id
            positions = np.nonzero(mask_np)[0]
            if len(positions) != cat_clips.shape[0]:
                raise ValueError(f"Audio clip length mismatch: {cat_clips.shape[0]} vs {len(positions)}")
            # Splice continuous audio embeddings into exact placeholder positions.
            e0 = embeds[0]
            pos_mx = mx.array(positions, dtype=mx.int32)
            # Build updated array cleanly via scatter-like piecewise concat for zero metal quirks.
            parts = []
            cur = 0
            clip_off = 0
            for cl in clips:
                # Find contiguous run starting at positions[clip_off]
                start = int(positions[clip_off])
                n = cl.shape[0]
                if start > cur:
                    parts.append(e0[cur:start])
                parts.append(cl)
                cur = start + n
                clip_off += n
            if cur < e0.shape[0]:
                parts.append(e0[cur:])
            embeds = mx.concatenate(parts, axis=0)[None, :, :]
        return embeds, t_enc

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        audio_paths: Optional[list[str | Path]] = None,
        audio_arrays: Optional[list[np.ndarray]] = None,
        reasoning_effort: Optional[str] = "low",
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        speaker: str = "dave",
        return_audio: bool = True,
        max_new_tokens: int = 512,
        talker_max_new_tokens: int = 1024,
        do_sample: bool = False,
        temperature: float = 0.0,
        talker_temperature: float = 0.9,
        output_wav: Optional[str | Path] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        mx.reset_peak_memory()
        t_start = time.perf_counter()

        waves: list[np.ndarray] = []
        if audio_arrays:
            waves.extend(audio_arrays)
        if audio_paths:
            waves.extend(load_audio(p) for p in audio_paths)

        inputs = self.processor.prepare_inputs(
            messages,
            audio=waves if waves else None,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
        )
        embeds, enc_s = self._build_multimodal_embeds(inputs)
        input_ids_np = inputs["input_ids"]
        prompt_tokens = int(input_ids_np.shape[1])

        cache = ThinkerCache.create(self.config.thinker_config)
        t_prefill0 = time.perf_counter()
        logits = self.thinker(input_ids_np, cache, inputs_embeds=embeds, logits_to_keep=1, dtype=self.dtype)
        mx.eval(logits)
        prefill_s = time.perf_counter() - t_prefill0

        stop_ids = set(self.config.eos_token_ids)
        gen_ids: list[int] = []
        t_dec0 = time.perf_counter()
        t_first_tok = None

        for step in range(max_new_tokens):
            if not do_sample or temperature <= 0.0:
                next_id = int(mx.argmax(logits[0, -1, :]).item())
            else:
                next_id = int(mx.random.categorical(logits[0, -1, :].astype(mx.float32) / temperature).item())
            if t_first_tok is None:
                t_first_tok = time.perf_counter() - t_start
            if next_id in stop_ids:
                break
            gen_ids.append(next_id)
            if on_token is not None:
                on_token(self.processor.tokenizer.decode([next_id], skip_special_tokens=False))
            next_np = np.array([[next_id]], dtype=np.int32)
            logits = self.thinker(next_np, cache, logits_to_keep=1, dtype=self.dtype)
            mx.eval(logits)
        decode_s = time.perf_counter() - t_dec0

        raw_text = self.processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
        reasoning, answer = parse_think_and_answer(raw_text, prompt=inputs["prompt"])
        tool_calls = parse_tool_calls(answer)

        waveform: Optional[np.ndarray] = None
        talker_s = 0.0
        code2wav_s = 0.0
        codec_frames = 0
        ttfa_ms: Optional[float] = None

        if return_audio and self.enable_audio_output and self.talker is not None and self.code2wav is not None and not tool_calls:
            sp_ids, sp_start = self.processor.speech_ids(
                inputs["prompt"],
                raw_text,
                max_prefill=self.config.speech_context_length - talker_max_new_tokens,
            )
            if sp_ids:
                t_tk0 = time.perf_counter()
                codes = self.talker.generate_codes(
                    sp_ids,
                    sp_start,
                    speaker=speaker,
                    max_new_tokens=talker_max_new_tokens,
                    do_sample=True,
                    temperature=talker_temperature,
                    dtype=self.dtype,
                )
                mx.eval(codes)
                talker_s = time.perf_counter() - t_tk0
                codec_frames = int(codes.shape[-1])
                if codec_frames > 0:
                    t_c2w0 = time.perf_counter()
                    wav_mx = self.code2wav.chunked_decode(codes, chunk_size=300, left_context_size=25)
                    mx.eval(wav_mx)
                    code2wav_s = time.perf_counter() - t_c2w0
                    waveform = np.array(wav_mx[0, 0], dtype=np.float32)
                    ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                    if output_wav is not None:
                        save_wav(output_wav, waveform, OUT_SAMPLE_RATE)

        total_s = time.perf_counter() - t_start
        audio_dur_s = (len(waveform) / OUT_SAMPLE_RATE) if waveform is not None else 0.0
        thinker_tok_s = (len(gen_ids) / decode_s) if decode_s > 0 else 0.0
        speech_rtf = ((talker_s + code2wav_s) / audio_dur_s) if audio_dur_s > 0 else None
        e2e_rtf = (total_s / audio_dur_s) if audio_dur_s > 0 else None

        metrics = {
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(gen_ids),
            "acoustic_encode_ms": round(enc_s * 1000, 1),
            "thinker_prefill_ms": round(prefill_s * 1000, 1),
            "thinker_ttft_ms": round((t_first_tok or 0.0) * 1000, 1),
            "thinker_decode_s": round(decode_s, 3),
            "thinker_tok_per_s": round(thinker_tok_s, 2),
            "talker_s": round(talker_s, 3),
            "codec_frames": codec_frames,
            "talker_frames_per_s": round(codec_frames / talker_s, 2) if talker_s > 0 else None,
            "code2wav_s": round(code2wav_s, 3),
            "audio_duration_s": round(audio_dur_s, 3),
            "ttfa_offline_ms": round(ttfa_ms, 1) if ttfa_ms is not None else None,
            "speech_rtf": round(speech_rtf, 3) if speech_rtf is not None else None,
            "e2e_rtf": round(e2e_rtf, 3) if e2e_rtf is not None else None,
            "total_s": round(total_s, 3),
            "peak_memory_gb": round(mx.get_peak_memory() / (1024**3), 3),
            "active_memory_gb": round(mx.get_active_memory() / (1024**3), 3),
            "mmap_ngram": self.mmap_ngram,
            "speaker": speaker,
            "reasoning_effort": reasoning_effort,
        }
        mx.clear_cache()
        return GenerationResult(
            prompt=inputs["prompt"],
            raw_text=raw_text,
            reasoning=reasoning,
            answer=answer,
            tool_calls=tool_calls,
            waveform=waveform,
            metrics=metrics,
        )
