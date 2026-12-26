# SherryOmni 1.0 — Pure Apple Silicon MLX Port

Native Apple Silicon MLX port of [`valendra/sherryomni-1.0`](https://huggingface.co/valendra/sherryomni-1.0) (**Qwen4-35B-A3B Thinker + Cohere Transcribe 2.0 FastConformer + MoE Talker + Code2Wav**) with **zero CUDA, zero vLLM, and zero runtime PyTorch/`transformers`**.

Shrinks **`122.75 GB` BF16 → `35 GiB` MLX 4-bit** (`3.27×` compression), and sparse `--mmap-ngram` lookup cuts peak unified memory to **`26.05 GiB`** so **`36–48 GB` Macs** run full end-to-end Speech-to-Speech locally.

## Key Features
- **One-Command Hugging Face Inference**: Pass `--model-dir vanch007/SherryOmni-1.0-MLX-4bit` (the CLI default) and `huggingface_hub` automatically downloads and runs the pre-quantized weights.
- **Continuous `6.25 Hz` Speech Input (No ASR)**: 48L FastConformer (`8-bit g64`) + FP32 SwiGLU frame-pairing projector → `160 ms`/token (`24.4s` memo = `~153` audio tokens; `30.0s` max clip).
- **Full Qwen4-Exp Thinker in Pure MLX**: 4-stream Hyper-Connections, PLE layer 2 (`160M × 128` 4-bit n-gram lookup, bit-exact hash buffers), GatedDeltaNet Metal kernel, QSA block-compressed sparse indexer, 256-expert top-8 `SwitchGLU` MoE.
- **Silent Tool Calling & Speech Normalization**: `<think>...</think>` and XML `<tool_call>` never leak into Talker audio; built-in `normalize_for_speech()` converts `$`, `%`, `÷`, `×`, `=`, arrows, Markdown, and `GraphQL` into clean spoken English.
- **6 Voices + Native Multilingual (incl. Undocumented Mandarin S2S)**: `dave`, `alba`, `bruno`, `clara`, `mateo`, `piper`. Tested across EN/ES/FR/DE/PT/IT/ES-MX plus encoder-native Mandarin Chinese speech-to-speech.
- **Disk-Safe Shard-Streaming Converter**: Streams one BF16 shard at a time via `aria2c`, quantizes immediately, deletes raw shards, and supports resume.

## Quick Start

```bash
# Install editable package inside a Python 3.12+ venv
uv pip install -e .

# One-command offline Speech-to-Speech (auto-downloads vanch007/SherryOmni-1.0-MLX-4bit)
sherryomni-mlx infer \
  --audio samples/en_question.wav \
  --speaker dave \
  --reasoning-effort low \
  --mmap-ngram \
  --output-wav outputs/reply.wav

# Or pass a local directory / custom system prompt (pass --system "" to omit default persona)
sherryomni-mlx infer \
  --model-dir /path/to/sherryomni-1.0-mlx-4bit \
  --audio samples/es_weather.wav \
  --speaker dave \
  --mmap-ngram \
  --output-wav outputs/reply_es.wav

# Dry-run shard-streaming BF16 -> MLX conversion plan
sherryomni-mlx convert \
  --output-dir /path/to/sherryomni-1.0-mlx-4bit \
  --staging-dir /path/to/.staging \
  --dry-run
```

## Mac Unified Memory Tier Guide

| Mac Unified RAM | Verdict | Notes |
| :--- | :--- | :--- |
| **16–24 GB** | Too tight | Needs `~26.1 GiB` peak even with `--mmap-ngram` |
| **32 GB** | Swap risk | Borderline under default macOS Metal GPU memory cap |
| **36–48 GB** | Recommended | Smooth offline S2S with `--mmap-ngram` (`24.1 GiB` active / `26.1 GiB` peak) |
| **64–128 GB+** | Full speed | Full RAM mode (`34.8 GiB` active / `35.4–37.3 GiB` peak), zero paging jitter |

## Verified M3 Max (128 GiB) Benchmarks

| Metric | RAM Mode | `--mmap-ngram` Mode |
| :--- | ---: | ---: |
| Disk size (`sherryomni-1.0-mlx-4bit`) | `35 GiB` | `35 GiB` |
| Active / Peak Unified Memory | `34.79` / `35.41–37.33 GiB` | **`24.13` / `26.05 GiB`** |
| Acoustic encode (`1.4s` – `30.0s` clip) | — | **`83.8 ms` – `280.5 ms`** |
| Thinker TTFT (`none` / `low`) | — | **`401–408 ms`** / `496.5 ms` |
| Thinker decode (cold USB SSD → warm cache) | `15.68–16.61 tok/s` | `4.3–11.8` → **`18.15–26.32 tok/s`** |
| Talker / Code2Wav / Speech RTF | `17.5–19.3 f/s` / `~35×` RT / `0.676–0.743` | `0.767` |
| 5-frame (`0.4s` PCM) streaming latency | — | `270–403 ms` (`313.6 ms` EN `dave`) |

### 7-Scenario Real-World Audit Highlights
- **E-commerce self-correction**: Heard `"AB7429... wait, AB7492"` → called `lookup_order("AB7492")` → spoken confirmation → `cancel_order("AB7492")` with **`0.0s` tool-call audio leak**.
- **Acoustic robustness (`6/6 PASS`)**: `0 dB SNR` cafe noise, `1.35×` speed, `300–3400 Hz` telephony bandpass, and `-18 dB` quiet input all triggered accurate silent tool calls.
- **Multilingual + hidden Mandarin**: `5/5` European languages (`FR/DE/PT/IT/ES-MX`), `ES→EN` cross-lingual S2S, plus **undocumented native Mandarin Chinese speech-to-speech** (backed by Cohere Transcribe 2.0's 14-language encoder).
- **24.4s founder voice memo → JSON**: Parsed MOQ, unit price, corrected ship date, and dual assignees in `222` total prompt tokens (`~153` audio tokens) with zero ASR step.

### Known Limitations
- Audio + text only (no image/video input).
- Fixed 6 voices (no zero-shot voice cloning).
- `30.0s` max audio clip per turn (`> 30.0s` raises a clean error).
- External USB exFAT SSD under `--mmap-ngram` sees cold-page slowdown (`4.3–11.8 tok/s`); use internal NVMe SSD or `64 GB+` RAM mode for consistent `16–26 tok/s`.

## Verification

```bash
.venv/bin/pytest -v tests/
```

## Licensing & Attribution
- Port code: **MIT** ([LICENSE](LICENSE))
- Pre-quantized weights: [`vanch007/SherryOmni-1.0-MLX-4bit`](https://huggingface.co/vanch007/SherryOmni-1.0-MLX-4bit) — retains upstream licenses from [`valendra/sherryomni-1.0`](https://huggingface.co/valendra/sherryomni-1.0) (Valendra additions: MIT; Qwen4-35B-A3B / Qwen3-Omni / Cohere Transcribe 2.0: Apache 2.0).

## Author
- **X (Twitter)**: [@vanchYe](https://x.com/vanchYe) — Mac Local AI / Apple Silicon MLX benchmarks & ports
- **GitHub**: [vanch007](https://github.com/vanch007)
