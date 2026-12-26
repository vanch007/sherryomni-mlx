"""Check acoustic/talker/code2wav real converted weights end-to-end before thinker finishes."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from sherryomni_mlx.acoustic import SherryAcousticTower
from sherryomni_mlx.audio import extract_audio_features, load_audio, save_wav
from sherryomni_mlx.code2wav import Qwen3OmniCode2Wav
from sherryomni_mlx.config import SherryOmniConfig
from sherryomni_mlx.pipeline import _load_safetensors_dir, _replace_quantized_modules, _verify_and_load
from sherryomni_mlx.processor import SherryOmniProcessor
from sherryomni_mlx.talker import SherryTalker


def main():
    root = Path(__file__).resolve().parents[1]
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SHERRYOMNI_MODEL_DIR", str(root / "models/sherryomni-1.0-mlx-4bit")))
    out_wav = Path(sys.argv[2] if len(sys.argv) > 2 else str(root / "outputs/smoke_talker_dave.wav"))
    cfg = SherryOmniConfig.from_dir(model_dir)
    proc = SherryOmniProcessor.from_dir(model_dir, cfg)

    # 1) Acoustic tower real-weight load + forward
    t0 = time.perf_counter()
    acoustic = SherryAcousticTower(cfg)
    ac_cfg = json.loads((model_dir / "acoustic/mlx_config.json").read_text())
    ac_w = _load_safetensors_dir(model_dir / "acoustic")
    _replace_quantized_modules(acoustic, ac_w, bits=ac_cfg["bits"], group_size=ac_cfg["group_size"])
    _verify_and_load(acoustic, ac_w, "acoustic")
    del ac_w
    wav_in = load_audio(root / "samples/en_question.wav")
    feats, mask, lens = extract_audio_features([wav_in])
    clips = acoustic(feats, mask)
    mx.eval(*clips)
    print(f"[acoustic] OK! loaded+encoded {len(wav_in)/16000:.2f}s audio -> shape {clips[0].shape} finite={bool(mx.all(mx.isfinite(clips[0])).item())} ({time.perf_counter()-t0:.2f}s)")

    # 2) Talker + Code2Wav real-weight load + forward
    t1 = time.perf_counter()
    talker = SherryTalker(cfg)
    tk_cfg = json.loads((model_dir / "talker/mlx_config.json").read_text())
    tk_w = _load_safetensors_dir(model_dir / "talker")
    _replace_quantized_modules(talker, tk_w, bits=tk_cfg["bits"], group_size=tk_cfg["group_size"])
    _verify_and_load(talker, tk_w, "talker")
    del tk_w

    c2w = Qwen3OmniCode2Wav(cfg.code2wav_config)
    c2w_w = _load_safetensors_dir(model_dir / "code2wav")
    _verify_and_load(c2w, c2w_w, "code2wav")
    del c2w_w

    prompt = "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    answer = "Hello! SherryOmni is running locally in pure Apple Silicon MLX on your Mac."
    sp_ids, sp_start = proc.speech_ids(prompt, answer)
    t_gen = time.perf_counter()
    codes = talker.generate_codes(sp_ids, sp_start, speaker="dave", max_new_tokens=200)
    mx.eval(codes)
    tk_s = time.perf_counter() - t_gen
    t_dec = time.perf_counter()
    wav = c2w.chunked_decode(codes, chunk_size=300, left_context_size=25)
    mx.eval(wav)
    c2w_s = time.perf_counter() - t_dec
    wav_np = np.array(wav[0, 0], dtype=np.float32)
    save_wav(out_wav, wav_np, 24000)
    dur = len(wav_np) / 24000.0
    rms = float(np.sqrt(np.mean(wav_np**2)))
    peak = float(np.max(np.abs(wav_np)))
    print(f"[speech] OK! frames={codes.shape[-1]} dur={dur:.2f}s talker={tk_s:.2f}s ({codes.shape[-1]/tk_s:.1f} f/s) c2w={c2w_s:.2f}s rms={rms:.4f} peak={peak:.4f} saved={out_wav}")


if __name__ == "__main__":
    main()
