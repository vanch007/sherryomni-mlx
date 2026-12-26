"""Full M3 Max 128GB end-to-end benchmark & functional verification suite for SherryOmni 1.0 MLX."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from sherryomni_mlx.audio import OUT_SAMPLE_RATE, load_audio
from sherryomni_mlx.pipeline import SherryOmniPipeline

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = ROOT / "outputs"
BENCH = ROOT / "benchmarks"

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


def audio_stats(wav: np.ndarray | None) -> dict:
    if wav is None or len(wav) == 0:
        return {"duration_s": 0.0}
    arr = np.asarray(wav, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr**2)))
    peak = float(np.max(np.abs(arr)))
    clip_pct = float(np.mean(np.abs(arr) >= 0.999) * 100.0)
    silence_pct = float(np.mean(np.abs(arr) < 0.005) * 100.0)
    return {
        "duration_s": round(len(arr) / OUT_SAMPLE_RATE, 3),
        "rms": round(rms, 4),
        "peak": round(peak, 4),
        "clip_pct": round(clip_pct, 4),
        "silence_pct": round(silence_pct, 2),
        "finite": bool(np.isfinite(arr).all()),
    }


def run_suite(model_dir: Path, *, mmap_ngram: bool = False, tag: str = "ram"):
    OUT.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Loading SherryOmniPipeline (mmap_ngram={mmap_ngram}) ===", flush=True)
    pipe = SherryOmniPipeline(model_dir, mmap_ngram=mmap_ngram)
    print(f"Loaded in {pipe.load_time_s:.2f}s | active={pipe.load_active_gb:.2f} GiB | peak={pipe.load_peak_gb:.2f} GiB", flush=True)

    results = {
        "mode": tag,
        "mmap_ngram": mmap_ngram,
        "load_time_s": round(pipe.load_time_s, 3),
        "load_active_gb": round(pipe.load_active_gb, 3),
        "load_peak_gb": round(pipe.load_peak_gb, 3),
        "cases": {},
    }

    # 1) English S2S (voice: dave, reasoning: low)
    print("\n--- Case 1: EN S2S (dave, low) ---", flush=True)
    r1 = pipe.generate(
        [
            {"role": "system", "content": "You are a concise, helpful voice assistant."},
            {"role": "user", "content": [{"type": "audio"}]},
        ],
        audio_paths=[SAMPLES / "en_question.wav"],
        reasoning_effort="low",
        speaker="dave",
        max_new_tokens=256,
        talker_max_new_tokens=400,
        output_wav=OUT / f"en_dave_{tag}.wav",
    )
    print("  think:", r1.reasoning)
    print("  answer:", r1.answer)
    print("  metrics:", r1.metrics)
    results["cases"]["en_s2s_dave_low"] = {
        "reasoning": r1.reasoning,
        "answer": r1.answer,
        "metrics": r1.metrics,
        "audio": audio_stats(r1.waveform),
    }

    if not mmap_ngram:
        # 2) Spanish S2S (voice: alba, reasoning: none/off for low-latency check)
        print("\n--- Case 2: ES S2S (alba, none) ---", flush=True)
        r2 = pipe.generate(
            [
                {"role": "system", "content": "Conversa en español de España. Sé breve y natural."},
                {"role": "user", "content": [{"type": "audio"}]},
            ],
            audio_paths=[SAMPLES / "es_chat.wav"],
            reasoning_effort="none",
            speaker="alba",
            max_new_tokens=200,
            talker_max_new_tokens=400,
            output_wav=OUT / "es_alba_none.wav",
        )
        print("  answer:", r2.answer)
        print("  metrics:", r2.metrics)
        results["cases"]["es_s2s_alba_none"] = {
            "reasoning": r2.reasoning,
            "answer": r2.answer,
            "metrics": r2.metrics,
            "audio": audio_stats(r2.waveform),
        }

        # 3) Spanish Voice -> Tool Call (get_weather) -> Tool Result -> Spoken Answer -> Multi-turn follow-up
        print("\n--- Case 3a: ES Voice -> Tool Call ---", flush=True)
        es_w_wav = load_audio(SAMPLES / "es_weather.wav")
        r3a = pipe.generate(
            [
                {"role": "system", "content": "Conversa en español de España. Usa herramientas cuando corresponda."},
                {"role": "user", "content": [{"type": "audio"}]},
            ],
            audio_arrays=[es_w_wav],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            reasoning_effort="low",
            speaker="dave",
            max_new_tokens=256,
            return_audio=True,
        )
        print("  think:", r3a.reasoning)
        print("  answer:", r3a.answer)
        print("  tool_calls:", r3a.tool_calls)
        print("  metrics:", r3a.metrics)
        results["cases"]["es_tool_call_turn1"] = {
            "reasoning": r3a.reasoning,
            "answer": r3a.answer,
            "tool_calls": r3a.tool_calls,
            "metrics": r3a.metrics,
            "silent": r3a.waveform is None,
        }

        tc = r3a.tool_calls[0] if r3a.tool_calls else {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Madrid"}},
        }
        print("\n--- Case 3b: Tool Result -> Spoken Forecast ---", flush=True)
        r3b = pipe.generate(
            [
                {"role": "system", "content": "Conversa en español de España. Sé breve y natural."},
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": "", "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": tc["id"], "content": '{"city": "Madrid", "temperature_c": 14, "condition": "soleado"}'},
            ],
            audio_arrays=[es_w_wav],
            tools=WEATHER_TOOLS,
            tool_choice="none",
            reasoning_effort="low",
            speaker="dave",
            max_new_tokens=200,
            talker_max_new_tokens=300,
            output_wav=OUT / "es_weather_reply_dave.wav",
        )
        print("  answer:", r3b.answer)
        print("  metrics:", r3b.metrics)
        results["cases"]["es_tool_reply_turn1"] = {
            "answer": r3b.answer,
            "metrics": r3b.metrics,
            "audio": audio_stats(r3b.waveform),
        }

        print("\n--- Case 3c: Multi-turn ES Follow-up (Bilbao) ---", flush=True)
        es_f_wav = load_audio(SAMPLES / "es_followup.wav")
        r3c = pipe.generate(
            [
                {"role": "system", "content": "Conversa en español de España. Usa herramientas cuando corresponda."},
                {"role": "user", "content": [{"type": "audio"}]},
                {"role": "assistant", "content": "", "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": tc["id"], "content": '{"city": "Madrid", "temperature_c": 14, "condition": "soleado"}'},
                {"role": "assistant", "content": r3b.answer},
                {"role": "user", "content": [{"type": "audio"}]},
            ],
            audio_arrays=[es_w_wav, es_f_wav],
            tools=WEATHER_TOOLS,
            tool_choice="auto",
            reasoning_effort="low",
            speaker="dave",
            max_new_tokens=256,
            return_audio=True,
        )
        print("  tool_calls:", r3c.tool_calls)
        print("  answer:", r3c.answer)
        print("  metrics:", r3c.metrics)
        results["cases"]["es_multiturn_followup"] = {
            "answer": r3c.answer,
            "tool_calls": r3c.tool_calls,
            "metrics": r3c.metrics,
        }

    out_json = BENCH / f"results_{tag}.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    model_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SHERRYOMNI_MODEL_DIR", "vanch007/SherryOmni-1.0-MLX-4bit")
    mmap_flag = "--mmap" in sys.argv
    run_suite(model_dir, mmap_ngram=mmap_flag, tag="mmap" if mmap_flag else "ram")
