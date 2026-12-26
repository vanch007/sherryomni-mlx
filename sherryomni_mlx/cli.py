"""CLI entrypoint for SherryOmni 1.0 pure MLX converter and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .convert import (
    DEFAULT_REPO,
    ConversionConfig,
    convert_acoustic,
    convert_ngram_and_thinker,
    convert_speech,
    fetch_meta,
    format_dry_run,
)

DEFAULT_MLX_REPO = "vanch007/SherryOmni-1.0-MLX-4bit"
DEFAULT_SYSTEM_PROMPT = (
    "You are SherryOmni, a helpful, concise voice assistant running locally on Apple Silicon. "
    "Speak naturally in plain sentences without Markdown or math symbols."
)


def _cmd_convert(args: argparse.Namespace) -> int:
    cfg = ConversionConfig(
        repo_id=args.repo_id,
        output_dir=Path(args.output_dir),
        staging_dir=Path(args.staging_dir),
        thinker_bits=args.thinker_bits,
        ngram_bits=args.ngram_bits,
        acoustic_bits=args.acoustic_bits,
        talker_bits=args.talker_bits,
        group_size=args.group_size,
        min_free_gb=args.min_free_gb,
        force=args.force,
    )
    if args.dry_run:
        print(format_dry_run(cfg))
        return 0
    fetch_meta(cfg)
    parts = set(args.components.split(","))
    if "all" in parts or "acoustic" in parts:
        convert_acoustic(cfg)
    if "all" in parts or "speech" in parts:
        convert_speech(cfg)
    if "all" in parts or "thinker" in parts or "ngram" in parts:
        convert_ngram_and_thinker(cfg)
    print("[done] conversion finished.", flush=True)
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    from .pipeline import SherryOmniPipeline

    pipe = SherryOmniPipeline(
        args.model_dir,
        mmap_ngram=args.mmap_ngram,
        enable_audio_output=not args.no_audio,
    )
    content: list[dict] = []
    if args.prompt:
        content.append({"type": "text", "text": args.prompt})
    for _ in (args.audio or []):
        content.append({"type": "audio"})
    messages = []
    sys_prompt = DEFAULT_SYSTEM_PROMPT if args.system is None else args.system
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})
    messages.append({"role": "user", "content": content if args.audio else (args.prompt or "")})
    tools = json.loads(Path(args.tools_json).read_text()) if args.tools_json else None

    res = pipe.generate(
        messages,
        audio_paths=args.audio,
        reasoning_effort=args.reasoning_effort,
        tools=tools,
        speaker=args.speaker,
        return_audio=not args.no_audio,
        max_new_tokens=args.max_new_tokens,
        talker_max_new_tokens=args.talker_max_new_tokens,
        output_wav=args.output_wav,
    )
    if res.reasoning:
        print(f"[think] {res.reasoning}")
    print(f"[answer] {res.answer}")
    if res.tool_calls:
        print(f"[tool_calls] {json.dumps(res.tool_calls, ensure_ascii=False)}")
    print(f"[metrics] {json.dumps(res.metrics, ensure_ascii=False)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="sherryomni-mlx", description="Pure MLX SherryOmni 1.0 converter & inference")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("convert", help="Stream-convert HF BF16 shards to MLX")
    pc.add_argument("--repo-id", default=DEFAULT_REPO)
    pc.add_argument("--output-dir", required=True)
    pc.add_argument("--staging-dir", required=True)
    pc.add_argument("--components", default="all", help="Comma list: all,acoustic,speech,thinker,ngram")
    pc.add_argument("--thinker-bits", type=int, default=4, choices=[4, 8, 16])
    pc.add_argument("--ngram-bits", type=int, default=4, choices=[4, 8, 16])
    pc.add_argument("--acoustic-bits", type=int, default=8, choices=[4, 8, 16])
    pc.add_argument("--talker-bits", type=int, default=4, choices=[4, 8, 16])
    pc.add_argument("--group-size", type=int, default=64)
    pc.add_argument("--min-free-gb", type=float, default=6.0)
    pc.add_argument("--dry-run", action="store_true")
    pc.add_argument("--force", action="store_true")
    pc.set_defaults(func=_cmd_convert)

    pi = sub.add_parser("infer", help="Run offline end-to-end inference")
    pi.add_argument(
        "--model-dir",
        default=DEFAULT_MLX_REPO,
        help=f"Local MLX model dir or Hugging Face repo ID (default: {DEFAULT_MLX_REPO})",
    )
    pi.add_argument(
        "--system",
        default=None,
        help="System prompt (defaults to concise SherryOmni persona; pass '' to omit)",
    )
    pi.add_argument("--prompt", default=None)
    pi.add_argument("--audio", action="append", default=[])
    pi.add_argument("--speaker", default="dave")
    pi.add_argument("--reasoning-effort", default="low", choices=["none", "off", "low", "high", "xhigh"])
    pi.add_argument("--tools-json", default=None)
    pi.add_argument("--max-new-tokens", type=int, default=512)
    pi.add_argument("--talker-max-new-tokens", type=int, default=1024)
    pi.add_argument("--mmap-ngram", action="store_true")
    pi.add_argument("--no-audio", action="store_true")
    pi.add_argument("--output-wav", default=None)
    pi.set_defaults(func=_cmd_infer)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
