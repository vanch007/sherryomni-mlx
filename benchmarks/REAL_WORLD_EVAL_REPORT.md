# SherryOmni 1.0 (`valendra/sherryomni-1.0`) — Deep Research & Real-World Test Report

Date: 2026-12-26 | Hardware: Apple M3 Max (128 GiB Unified Memory) | Runtime: Pure MLX 4-bit (`sherryomni-1.0-mlx-4bit`, `35 GiB` disk, `--mmap-ngram` `24.1–26.5 GiB` RAM)

## 1. Architecture & Differentiation (Grounded in `arXiv:2612.40932`, HF Card, PR #52381 & PR #12975)

- **Parameter-efficient speech adaptation**: Only **`14.95M` acoustic interface parameters** (`transfer210`, step 1,000) trained on **1× RTX PRO 6000 Blackwell**; `Qwen4-35B-A3B` backbone kept frozen.
- **Continuous speech at `6.25 Hz` (no ASR)**: 48L Cohere Transcribe 2.0 FastConformer + frame-pairing FP32 SwiGLU projector → 1 token per `160 ms` of audio (`24.4s` memo = `~153` audio tokens; `30.0s` max clip = `224` total prompt tokens including user text).
- **Host-resident / mmap'd PLE N-gram table**: `160,003,584 × 128` rows (`38.15 GiB` BF16 → `10.73 GiB` 4-bit g64), accessed sparsely (16 rows/token). Enables `24.1 GiB` active / `26.5 GiB` peak RAM on Apple Silicon.
- **Native reasoning + silent tool gating**: Supports `none`/`off`, `low`, `high`, `xhigh`. `<think>...</think>` and `<tool_call>` XML never enter Talker speech synthesis.
- **Critical prompt-order discovery (`arXiv:2612.40932`)**: Preserving exact `[text, audio]` order (`--chat-template-content-format openai`) raised BBH from `771` → `933/1,000` (`+16.2%`) on identical weights.
- **Official evaluation baselines (BF16 / FP8 / NVFP4)**:
  - Size: `122.75 GB` / `70.08 GB` / `55.99 GB` (our MLX 4-bit: `35 GiB`)
  - BBH (1,000): `93.70%` / `93.20%` / `92.00%` (first BF16 run: `93.80%`)
  - OpenBookQA (455): `91.87%` / `92.75%` / `92.75%`
  - MMSU dev (300): `234/300` (`78.0%`)
  - MINDS-14 Spain extra (273): `95.97%` / `94.51%` / `95.97%` (speech `262/273` vs text `263/273`)
  - Synthetic function calling (20): `8/8` weather (`7/8` exact city), `8/8` time (`5/8` exact city), `4/4` non-call skip.

## 2. Real-World Scenario Results (Local Pure MLX 4-bit, `--mmap-ngram`)

Raw log: `benchmarks/real_world_results.json`

| Scenario | Result | Key Metrics | Audio Verification |
|---|---|---|---|
| **S1.1** EN E-Commerce order self-correction (`AB7429` → `AB7492`) | PASS: `lookup_order(order_id="AB7492")`, silent | `prompt=361`, `enc=242.7ms`, `peak=25.15G` | Silent (`0.0s`) |
| **S1.2** Tool result → confirmation prompt (`clara`) | PASS: read back item/size/price & asked confirmation | `14.78s`, `sRTF=0.833`, `peak=26.27G` | Minor glitch reading written symbols (`$129.50` / `AB7492`) |
| **S1.3** Spoken confirmation → cancel tool | PASS: `cancel_order(order_id="AB7492", reason="Customer ordered the wrong size")`, silent | `prompt=530`, `enc=338.7ms`, `peak=25.22G` | Silent (`0.0s`) |
| **S2 FR** (`fr_FR` CDG→Paris) | PASS: *"Le RER B est le plus rapide..."* | `5.02s`, `sRTF=0.878` | Clean natural French (`clara`) |
| **S2 DE** (`de_DE` flight check-in) | PASS: *"spätestens um 6 Uhr..."* | `enc=224.7ms`, `tok/s=11.06` | Text-only |
| **S2 PT** (`pt_PT` lost credit card) | PASS: *"Ligue imediatamente para o banco..."* | `enc=198.0ms`, `tok/s=11.30` | Text-only |
| **S2 IT** (`it_IT` Bologna dish) | PASS: *"tortellini in brodo..."* | `enc=154.3ms`, `tok/s=11.77` | Text-only |
| **S2 ZH** (`zh_CN` Mandarin — **encoder-only!**) | PASS: *"从上海到北京坐高铁大约需要4到6小时..."* | `6.30s`, `sRTF=0.894`, `clip=0%` | **Clean, natural Mandarin (`dave`)!** |
| **S2 ES→EN** (cross-lingual S2S) | PASS: REST vs GraphQL explained in English | `11.10s`, `sRTF=0.868`, `clip=0%` | Clean (`GraphQL` read as *"Graph curl"*) |
| **S2 Code-Switch** (EN+ES draft) | PASS: Polite Spanish reschedule message | `186` gen tok | Text-only |
| **S2 ES-MX** (`150 - 20%`) | PASS: `120` | `enc=171.5ms` | Text-only |
| **S3 Math Trap** (`$80` after `20%` off, `en_GB`) | PASS at `none` (`2.62s`), `low` (`8.54s` think), `high` (`25.43s` think): `$100` / `$200` | `low` `12.94s`, `sRTF=0.768` | **Badly stumbled on `÷`, `=`, `$`, `(` symbols** |
| **S4 Long Memo** (`24.4s` founder recap) | PASS: Exact JSON (`500`, `14.5`, `Dec 30` corrected from Tuesday, Maya/Friday noon, David/<$2000) | `prompt=222` (~`153` audio tok), `enc=1.10s` | Text-only |
| **S5 Robustness** (`SNR 10/5/0 dB`, `1.35×` fast, `300–3400Hz` phone, `-18dB` quiet) | **6/6 PASS** (`Madrid`, `Madrid`, `Madrid`, `Seville`, `London`, `Tokyo`) | Warm cache **`18.15–26.32 tok/s`**, `enc=83.8ms` | Silent tool calls |
| **S6 `piper` diagnosis** (full sentence) | PASS at `temp=0.6` (`7.98s`, `silence=7.89%`) & `temp=0.9` (`8.46s`, `silence=7.99%`) | `clip=0.0%` | Clean natural English (`t=0.6` verified) |
| **S7 Short probe** (`"What is your name?"`, `1.02s`) | Heard accurately, **persona leak**: replies *"I am Qwen... Tongyi Lab / Alibaba Group"* without system prompt | `prompt=29-30` | Text-only |
| **S7 30s Boundary** | `30.00s` PASS (`"Maya and David."`, `224` tok, `280.5ms` enc); `30.50s` rejected (`488000 > 480000`) | Expected contract | Text-only |

## 3. Production Recommendations & Known Limitations
1. **Normalize TTS text before Talker**: Always instruct the Thinker (or run a regex normalizer) to spell out `$`, `%`, `÷`, `=`, Markdown, and technical acronyms (`GraphQL` → `"Graph Q L"`), eliminating Talker stumbles observed in `s1_clara_confirm.wav` and `s3_math_low_dave.wav`.
2. **Set explicit system identity**: Frozen Qwen4 weights self-identify as "Qwen / Tongyi Lab" unless given a persona system prompt.
3. **Cache / SSD placement**: Under `--mmap-ngram` on external USB exFAT SSD, Thinker decode swings `4.3–11.8 tok/s` (cold pages) vs **`18.15–26.32 tok/s`** (warm OS page cache). Internal NVMe SSD or 48 GB+ RAM mode avoids jitter.
4. **Hard boundaries**: Audio-only+text (no image/video); fixed 6 voices (no zero-shot voice cloning); 20 ms–30 s per clip (split longer recordings into chunks); tool calls support one automatic call per turn (`qwen3_xml` format).
