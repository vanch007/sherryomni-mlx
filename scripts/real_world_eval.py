"""Comprehensive real-world scenario evaluation for SherryOmni 1.0 (pure MLX 4-bit, --mmap-ngram)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from sherryomni_mlx.audio import OUT_SAMPLE_RATE, load_audio, save_wav
from sherryomni_mlx.pipeline import SherryOmniPipeline

ROOT = Path(__file__).resolve().parents[1]
RW = ROOT / "samples" / "real_world"
OUT = ROOT / "outputs" / "real_world"
BENCH = ROOT / "benchmarks"
MODEL_DIR = os.environ.get("SHERRYOMNI_MODEL_DIR", "vanch007/SherryOmni-1.0-MLX-4bit")

ECOMMERCE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up current status and details of a customer order.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Alphanumeric order ID, e.g. AB1234"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_order",
            "description": "Cancel an unshipped order after confirming with the customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
]

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]

MEMO_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": "Create an action item task for a team member with a due date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "assignee": {"type": "string"},
                    "task": {"type": "string"},
                    "due": {"type": "string"},
                },
                "required": ["assignee", "task", "due"],
            },
        },
    }
]


def audio_stats(wav: np.ndarray | None) -> dict[str, Any]:
    if wav is None or len(wav) == 0:
        return {"duration_s": 0.0}
    a = np.asarray(wav, dtype=np.float32)
    return {
        "duration_s": round(len(a) / OUT_SAMPLE_RATE, 3),
        "rms": round(float(np.sqrt(np.mean(a**2))), 4),
        "peak": round(float(np.max(np.abs(a))), 4),
        "clip_pct": round(float(np.mean(np.abs(a) >= 0.999) * 100.0), 4),
        "silence_pct": round(float(np.mean(np.abs(a) < 0.005) * 100.0), 2),
        "finite": bool(np.isfinite(a).all()),
    }


def wav_dur(path: Path) -> float:
    return round(len(load_audio(path)) / 16000.0, 2)


def run_case(pipe: SherryOmniPipeline, name: str, **kwargs) -> dict[str, Any]:
    print(f"\n=== [{name}] ===", flush=True)
    res = pipe.generate(**kwargs)
    if res.reasoning:
        print(f"  think:  {res.reasoning[:300]}", flush=True)
    print(f"  answer: {res.answer}", flush=True)
    if res.tool_calls:
        print(f"  tools:  {json.dumps(res.tool_calls, ensure_ascii=False)}", flush=True)
    m = res.metrics
    print(
        f"  stats:  prompt={m['prompt_tokens']} gen={m['generated_tokens']} "
        f"enc={m['acoustic_encode_ms']}ms ttft={m['thinker_ttft_ms']}ms "
        f"tok/s={m['thinker_tok_per_s']} peak={m['peak_memory_gb']}G "
        f"aud={m['audio_duration_s']}s sRTF={m['speech_rtf']}",
        flush=True,
    )
    return {
        "reasoning": res.reasoning,
        "answer": res.answer,
        "tool_calls": res.tool_calls,
        "metrics": m,
        "audio": audio_stats(res.waveform),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)

    print("Loading SherryOmniPipeline (--mmap-ngram)...", flush=True)
    pipe = SherryOmniPipeline(MODEL_DIR, mmap_ngram=True)
    print(f"Loaded in {pipe.load_time_s:.2f}s | active={pipe.load_active_gb:.2f} GiB", flush=True)

    report: dict[str, Any] = {
        "load_time_s": round(pipe.load_time_s, 3),
        "load_active_gb": round(pipe.load_active_gb, 3),
        "scenarios": {},
    }
    S = report["scenarios"]

    # ------------------------------------------------------------------
    # Scenario 1: E-commerce Support (Self-correction + Multi-tool + Confirmation)
    # ------------------------------------------------------------------
    w_s1a = load_audio(RW / "s1_order_selfcorrect.wav")
    w_s1b = load_audio(RW / "s1_confirm_cancel.wav")
    S["s1_turn1_selfcorrect_tool"] = run_case(
        pipe, "S1.1 Order Self-Correction -> Tool",
        messages=[
            {"role": "system", "content": "You are a helpful e-commerce voice agent. Always look up an order before cancelling it, and ask the customer to confirm before cancelling."},
            {"role": "user", "content": [{"type": "audio"}]},
        ],
        audio_arrays=[w_s1a],
        tools=ECOMMERCE_TOOLS,
        tool_choice="auto",
        reasoning_effort="low",
        speaker="clara",
        return_audio=True,
        max_new_tokens=256,
    )
    tc1 = (S["s1_turn1_selfcorrect_tool"]["tool_calls"] or [
        {"id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": {"order_id": "AB7492"}}}
    ])[0]
    S["s1_turn2_ask_confirm_voice"] = run_case(
        pipe, "S1.2 Tool Result -> Spoken Confirmation Prompt (clara)",
        messages=[
            {"role": "system", "content": "You are a helpful e-commerce voice agent. Be concise, plain text only. Ask the customer to confirm before cancelling."},
            {"role": "user", "content": [{"type": "audio"}]},
            {"role": "assistant", "content": "", "tool_calls": [tc1]},
            {"role": "tool", "tool_call_id": tc1["id"], "content": '{"order_id": "AB7492", "item": "Merino wool sweater (size M)", "status": "processing", "total_usd": 129.50, "cancellable": true}'},
        ],
        audio_arrays=[w_s1a],
        tools=ECOMMERCE_TOOLS,
        tool_choice="none",
        reasoning_effort="low",
        speaker="clara",
        return_audio=True,
        max_new_tokens=200,
        talker_max_new_tokens=320,
        output_wav=OUT / "s1_clara_confirm.wav",
    )
    S["s1_turn3_confirmed_cancel_tool"] = run_case(
        pipe, "S1.3 Voice Confirm -> cancel_order Tool",
        messages=[
            {"role": "system", "content": "You are a helpful e-commerce voice agent. Always execute cancellation only after explicit confirmation."},
            {"role": "user", "content": [{"type": "audio"}]},
            {"role": "assistant", "content": "", "tool_calls": [tc1]},
            {"role": "tool", "tool_call_id": tc1["id"], "content": '{"order_id": "AB7492", "item": "Merino wool sweater (size M)", "status": "processing", "total_usd": 129.50, "cancellable": true}'},
            {"role": "assistant", "content": S["s1_turn2_ask_confirm_voice"]["answer"]},
            {"role": "user", "content": [{"type": "audio"}]},
        ],
        audio_arrays=[w_s1a, w_s1b],
        tools=ECOMMERCE_TOOLS,
        tool_choice="auto",
        reasoning_effort="low",
        speaker="clara",
        return_audio=True,
        max_new_tokens=256,
    )

    # ------------------------------------------------------------------
    # Scenario 2: Multilingual (FR/DE/PT/IT/ES-MX + ZH encoder-only + Cross-lingual + Code-switch)
    # ------------------------------------------------------------------
    ml_cases = [
        ("s2_fr_travel", "s2_fr_travel.wav", "Réponds en français en une phrase brève et en texte brut sans Markdown.", "clara", "low", True),
        ("s2_de_schedule", "s2_de_schedule.wav", "Antworte kurz auf Deutsch, reiner Text ohne Markdown.", "dave", "low", False),
        ("s2_pt_bank", "s2_pt_bank.wav", "Responde em português em uma frase curta, texto simples sem Markdown.", "bruno", "low", False),
        ("s2_it_dining", "s2_it_dining.wav", "Rispondi in italiano in una breve frase, testo semplice senza Markdown.", "mateo", "low", False),
        ("s2_zh_mandarin_probe", "s2_zh_mandarin.wav", "请用简短的中文纯文本回答用户问题，不要使用 Markdown。", "dave", "low", True),
        ("s2_es_voice_to_en_voice", "s2_es_to_en.wav", "Always reply in clear English, plain text, one short sentence.", "dave", "low", True),
        ("s2_codeswitch_spanglish", "s2_codeswitch.wav", "Follow the user's English and Spanish mix naturally. Plain text only.", "alba", "low", False),
        ("s2_es_mx_math", "s2_es_mx.wav", "Responde en español brevemente, solo el resultado.", "mateo", "low", False),
    ]
    for cid, fn, sys_msg, spk, eff, synth in ml_cases:
        S[cid] = run_case(
            pipe, cid,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": [{"type": "audio"}]},
            ],
            audio_paths=[RW / fn],
            reasoning_effort=eff,
            speaker=spk,
            return_audio=synth,
            max_new_tokens=200,
            talker_max_new_tokens=300,
            output_wav=(OUT / f"{cid}_{spk}.wav") if synth else None,
        )

    # ------------------------------------------------------------------
    # Scenario 3: Spoken Math Discount Trap (none vs low vs high)
    # ------------------------------------------------------------------
    w_math = load_audio(RW / "s3_math_trap.wav")
    for eff in ("none", "low", "high"):
        S[f"s3_math_{eff}"] = run_case(
            pipe, f"S3 Math Trap ({eff})",
            messages=[
                {"role": "system", "content": "Answer accurately and concisely in plain text."},
                {"role": "user", "content": [{"type": "audio"}]},
            ],
            audio_arrays=[w_math],
            reasoning_effort=eff,
            speaker="dave",
            return_audio=(eff == "low"),
            max_new_tokens=512 if eff == "high" else 256,
            talker_max_new_tokens=300,
            output_wav=(OUT / "s3_math_low_dave.wav") if eff == "low" else None,
        )

    # ------------------------------------------------------------------
    # Scenario 4: Long ~22s Messy Founder Voice Memo -> JSON summary + token efficiency
    # ------------------------------------------------------------------
    memo_wav = RW / "s4_long_memo.wav"
    memo_dur = wav_dur(memo_wav)
    S["s4_long_memo_summary"] = run_case(
        pipe, f"S4 Long Voice Memo ({memo_dur}s) -> Structured Recap",
        messages=[
            {"role": "system", "content": "Extract exact facts from the spoken memo as concise JSON with keys: moq_units, unit_price_usd, ship_date, action_items (list of {assignee, task, due}). Output JSON only."},
            {"role": "user", "content": [{"type": "audio"}]},
        ],
        audio_paths=[memo_wav],
        reasoning_effort="low",
        return_audio=False,
        max_new_tokens=320,
    )
    S["s4_long_memo_summary"]["input_duration_s"] = memo_dur

    # ------------------------------------------------------------------
    # Scenario 5: Acoustic Robustness (SNR 10/5/0 dB, 1.35x fast, telephony bandpass, -18dB quiet)
    # ------------------------------------------------------------------
    robust_cases = [
        ("s5_snr10db", "s5_es_weather_snr10db.wav", WEATHER_TOOLS),
        ("s5_snr5db", "s5_es_weather_snr5db.wav", WEATHER_TOOLS),
        ("s5_snr0db", "s5_es_weather_snr0db.wav", WEATHER_TOOLS),
        ("s5_fast_135x", "s5_fast_135x.wav", WEATHER_TOOLS),
        ("s5_phone_bandpass", "s5_phone_bandpass.wav", WEATHER_TOOLS),
        ("s5_quiet_m18db", "s5_quiet.wav", WEATHER_TOOLS),
    ]
    for cid, fn, tools in robust_cases:
        S[cid] = run_case(
            pipe, cid,
            messages=[
                {"role": "system", "content": "Call tools when appropriate."},
                {"role": "user", "content": [{"type": "audio"}]},
            ],
            audio_paths=[RW / fn],
            tools=tools,
            tool_choice="auto",
            reasoning_effort="low",
            return_audio=False,
            max_new_tokens=160,
        )

    # ------------------------------------------------------------------
    # Scenario 6: Piper normal sentence diagnosis (temp=0.6 vs 0.9)
    # ------------------------------------------------------------------
    from sherryomni_mlx.processor import parse_think_and_answer
    from sherryomni_mlx.audio import save_wav as _save_wav
    sp_prompt = "<|im_start|>user\nPlease introduce yourself briefly.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    sp_ans = "Hi, I am Piper, your local voice assistant running completely offline on Apple Silicon."
    sp_ids, sp_start = pipe.processor.speech_ids(sp_prompt, sp_ans)
    piper_diag = {}
    for temp in (0.6, 0.9):
        t0 = time.perf_counter()
        codes = pipe.talker.generate_codes(sp_ids, sp_start, speaker="piper", max_new_tokens=220, temperature=temp, dtype=pipe.dtype)
        mx.eval(codes)
        wav = pipe.code2wav.chunked_decode(codes)
        mx.eval(wav)
        arr = np.array(wav[0, 0], dtype=np.float32)
        p_out = OUT / f"s6_piper_t{str(temp).replace('.','')}.wav"
        _save_wav(p_out, arr, OUT_SAMPLE_RATE)
        piper_diag[f"temp_{temp}"] = {"frames": int(codes.shape[-1]), "elapsed_s": round(time.perf_counter()-t0, 2), **audio_stats(arr)}
        print(f"  piper temp={temp}: {piper_diag[f'temp_{temp}']}", flush=True)
    S["s6_piper_diagnosis"] = piper_diag

    # ------------------------------------------------------------------
    # Scenario 7: Short-utterance probe ("What is your name?") + 30.0s boundary vs >30s rejection
    # ------------------------------------------------------------------
    S["s7_short_name_none"] = run_case(
        pipe, "S7 Short Utterance 'What is your name?' (none)",
        messages=[{"role": "user", "content": [{"type": "audio"}]}],
        audio_paths=[RW / "s7_short_name.wav"],
        reasoning_effort="none",
        return_audio=False,
        max_new_tokens=64,
    )
    S["s7_short_name_low"] = run_case(
        pipe, "S7 Short Utterance 'What is your name?' (low)",
        messages=[{"role": "user", "content": [{"type": "audio"}]}],
        audio_paths=[RW / "s7_short_name.wav"],
        reasoning_effort="low",
        return_audio=False,
        max_new_tokens=128,
    )
    S["s7_boundary"] = {}
    try:
        r30 = pipe.generate(
            [{"role": "user", "content": [{"type": "text", "text": "Briefly name the two people assigned action items in this memo."}, {"type": "audio"}]}],
            audio_paths=[RW / "s7_exact_30s.wav"],
            reasoning_effort="none",
            return_audio=False,
            max_new_tokens=64,
        )
        S["s7_boundary"]["exact_30s"] = {"ok": True, "answer": r30.answer, "prompt_tokens": r30.metrics["prompt_tokens"], "acoustic_encode_ms": r30.metrics["acoustic_encode_ms"]}
        print("  exact_30s OK:", S["s7_boundary"]["exact_30s"], flush=True)
    except Exception as e:
        S["s7_boundary"]["exact_30s"] = {"ok": False, "error": str(e)}
        print("  exact_30s ERR:", e, flush=True)
    try:
        pipe.generate(
            [{"role": "user", "content": [{"type": "audio"}]}],
            audio_paths=[RW / "s7_over_30s.wav"],
            reasoning_effort="none",
            return_audio=False,
            max_new_tokens=16,
        )
        S["s7_boundary"]["over_30s"] = {"ok": True}
    except Exception as e:
        S["s7_boundary"]["over_30s"] = {"rejected_as_expected": True, "error": str(e)}
        print("  over_30s rejected OK:", e, flush=True)

    out_path = BENCH / "real_world_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full real-world report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
