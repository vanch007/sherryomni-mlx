"""Clean alba ES re-test (markdown-free, low reasoning) + 5-frame streaming TTFA measurement + 6-voice check."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from sherryomni_mlx.audio import OUT_SAMPLE_RATE, load_audio, save_wav
from sherryomni_mlx.pipeline import SherryOmniPipeline
from sherryomni_mlx.processor import parse_think_and_answer
from sherryomni_mlx.talker import TalkerCache, sample_logits

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = ROOT / "outputs"
BENCH = ROOT / "benchmarks"


def audio_stats(wav: np.ndarray) -> dict:
    arr = np.asarray(wav, dtype=np.float32)
    return {
        "duration_s": round(len(arr) / OUT_SAMPLE_RATE, 3),
        "rms": round(float(np.sqrt(np.mean(arr**2))), 4),
        "peak": round(float(np.max(np.abs(arr))), 4),
        "clip_pct": round(float(np.mean(np.abs(arr) >= 0.999) * 100.0), 4),
        "silence_pct": round(float(np.mean(np.abs(arr) < 0.005) * 100.0), 2),
        "finite": bool(np.isfinite(arr).all()),
    }


def measure_streaming_5frame(pipe: SherryOmniPipeline, sp_ids: list[int], sp_start: int, speaker: str, max_frames: int = 220):
    """Measure time to synthesize & Code2Wav-decode the first 5 codec frames (~0.4s PCM)."""
    t0 = time.perf_counter()
    talker = pipe.talker
    c2w = pipe.code2wav
    prompt, trailing, pad = talker.build_prompt(sp_ids, sp_start, speaker, dtype=pipe.dtype)
    cache = TalkerCache(kvs=[None] * len(talker.layers))
    stop = talker.cfg.codec_eos_token_id
    frames: list[mx.array] = []
    history: list[int] = []
    first5_ms = None

    past_h, logits = talker._forward_backbone(prompt, cache)
    next_tok = sample_logits(
        logits, do_sample=True, temperature=0.9, top_k=50, repetition_penalty=1.05,
        history=history, suppress_mask=talker._suppress_mask,
    )
    mx.eval(next_tok, past_h)
    tok_id = int(next_tok.item())
    step = 0
    while tok_id != stop and step < max_frames:
        history.append(tok_id)
        first_emb = talker.codec_embedding(next_tok).astype(pipe.dtype)
        res_ids, res_emb_sum = talker.code_predictor.predict_residuals(
            past_h, first_emb, do_sample=True, temperature=0.9, top_k=50, top_p=0.8
        )
        fc = mx.concatenate([next_tok] + res_ids, axis=1)
        mx.eval(fc, res_emb_sum)
        frames.append(fc)
        if len(frames) == 5 and first5_ms is None:
            codes5 = mx.stack(frames, axis=0).transpose(1, 2, 0)
            wav5 = c2w.chunked_decode(codes5, chunk_size=300, left_context_size=25)
            mx.eval(wav5)
            first5_ms = (time.perf_counter() - t0) * 1000.0
        step_embed = first_emb + res_emb_sum.astype(pipe.dtype)
        step_embed = step_embed + (trailing[:, step : step + 1, :] if step < trailing.shape[1] else pad)
        past_h, logits = talker._forward_backbone(step_embed, cache)
        next_tok = sample_logits(
            logits, do_sample=True, temperature=0.9, top_k=50, repetition_penalty=1.05,
            history=history, suppress_mask=talker._suppress_mask,
        )
        mx.eval(next_tok, past_h)
        tok_id = int(next_tok.item())
        step += 1

    codes = mx.stack(frames, axis=0).transpose(1, 2, 0)
    t_c2w = time.perf_counter()
    wav = c2w.chunked_decode(codes, chunk_size=300, left_context_size=25)
    mx.eval(wav)
    c2w_s = time.perf_counter() - t_c2w
    total_s = time.perf_counter() - t0
    return np.array(wav[0, 0], dtype=np.float32), {
        "frames": len(frames),
        "first_5frame_pcm_ms": round(first5_ms or total_s * 1000.0, 1),
        "talker_plus_c2w_s": round(total_s, 3),
        "c2w_decode_s": round(c2w_s, 3),
        "frames_per_s": round(len(frames) / max(total_s - c2w_s, 1e-6), 2),
        "speech_rtf": round(total_s / (len(frames) * 0.08), 3) if frames else None,
    }


def main():
    model_dir = os.environ.get("SHERRYOMNI_MODEL_DIR", "vanch007/SherryOmni-1.0-MLX-4bit")
    pipe = SherryOmniPipeline(model_dir, mmap_ngram=True)
    out = {}

    # 1) Clean ES alba with reasoning_effort="low" + plain text instruction
    r = pipe.generate(
        [
            {"role": "system", "content": "Conversa en español de España. Responde en texto plano sin Markdown y en una sola frase breve."},
            {"role": "user", "content": [{"type": "audio"}]},
        ],
        audio_paths=[SAMPLES / "es_chat.wav"],
        reasoning_effort="low",
        speaker="alba",
        return_audio=False,
        max_new_tokens=200,
    )
    print("ES alba think:", r.reasoning)
    print("ES alba answer:", r.answer)
    sp_ids, sp_start = pipe.processor.speech_ids(r.prompt, r.raw_text)
    wav_es, st_es = measure_streaming_5frame(pipe, sp_ids, sp_start, speaker="alba", max_frames=220)
    save_wav(OUT / "es_alba_low_clean.wav", wav_es, OUT_SAMPLE_RATE)
    out["es_alba_low_clean"] = {
        "reasoning": r.reasoning,
        "answer": r.answer,
        "thinker_metrics": r.metrics,
        "streaming_5frame": st_es,
        "audio": audio_stats(wav_es),
    }
    print("ES alba clean stats:", st_es, audio_stats(wav_es))

    # 2) Quick 5-frame streaming TTFA on EN dave (none/fast-path)
    r_en = pipe.generate(
        [
            {"role": "system", "content": "You are a concise voice assistant. Plain text only, one short sentence."},
            {"role": "user", "content": [{"type": "audio"}]},
        ],
        audio_paths=[SAMPLES / "en_question.wav"],
        reasoning_effort="none",
        speaker="dave",
        return_audio=False,
        max_new_tokens=100,
    )
    print("EN dave none answer:", r_en.answer)
    sp_ids2, sp_start2 = pipe.processor.speech_ids(r_en.prompt, r_en.raw_text)
    wav_en, st_en = measure_streaming_5frame(pipe, sp_ids2, sp_start2, speaker="dave", max_frames=200)
    save_wav(OUT / "en_dave_none_stream.wav", wav_en, OUT_SAMPLE_RATE)
    # Streaming TTFA = acoustic+prefill+thinker decode + first 5-frame talker+c2w (when Thinker finishes sentence)
    # Also compute theoretical async overlap TTFA if Talker starts on first token: acoustic+prefill+first_5frame_pcm
    e2e_stream_after_text_ms = round(r_en.metrics["total_s"] * 1000.0 + st_en["first_5frame_pcm_ms"], 1)
    overlap_ttfa_ms = round(r_en.metrics["thinker_ttft_ms"] + st_en["first_5frame_pcm_ms"], 1)
    out["en_dave_none_stream"] = {
        "answer": r_en.answer,
        "thinker_metrics": r_en.metrics,
        "streaming_5frame": st_en,
        "ttfa_after_text_5frame_ms": e2e_stream_after_text_ms,
        "ttfa_async_est_5frame_ms": overlap_ttfa_ms,
        "audio": audio_stats(wav_en),
    }
    print("EN dave stream stats:", st_en, "ttfa_after_text:", e2e_stream_after_text_ms, "ttfa_async_est:", overlap_ttfa_ms)

    # 3) Check remaining 4 voices (bruno, clara, mateo, piper) short sanity utterance
    short_prompt = "<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    short_ans = "Hello, ready to help."
    s_ids, s_start = pipe.processor.speech_ids(short_prompt, short_ans)
    voices = {}
    for v in ("bruno", "clara", "mateo", "piper"):
        wv, sv = measure_streaming_5frame(pipe, s_ids, s_start, speaker=v, max_frames=60)
        voices[v] = {**sv, **audio_stats(wv)}
        print(f"Voice {v}: {voices[v]}")
    out["extra_voices"] = voices

    (BENCH / "results_polish.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved -> benchmarks/results_polish.json")


if __name__ == "__main__":
    main()
