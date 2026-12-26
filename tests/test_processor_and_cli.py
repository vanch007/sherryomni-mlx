"""Unit tests for speech normalization, CLI defaults, and HF/local model_dir resolution."""

from __future__ import annotations

from pathlib import Path

from sherryomni_mlx.cli import DEFAULT_MLX_REPO, DEFAULT_SYSTEM_PROMPT
from sherryomni_mlx.pipeline import _resolve_model_dir
from sherryomni_mlx.processor import normalize_for_speech


def test_normalize_for_speech_currency_math_markdown_acronyms() -> None:
    raw = "## Summary: **Total** is $129.50 (20% off $80, so 100 ÷ 5 × 4 = 80 -> `GraphQL` API)."
    out = normalize_for_speech(raw)
    assert "**" not in out and "`" not in out and "#" not in out
    assert "129 dollars and 50 cents" in out
    assert "20 percent" in out
    assert "80 dollars" in out
    assert "divided by" in out
    assert "times" in out
    assert "equals" in out
    assert " to " in out
    assert "Graph Q L" in out
    assert "(" not in out and ")" not in out


def test_normalize_for_speech_preserves_multilingual_text() -> None:
    zh = "从上海到北京坐高铁大约需要4到5小时。"
    es = "Hoy en Madrid hay 14 grados y está soleado."
    assert normalize_for_speech(zh) == zh
    assert normalize_for_speech(es) == es


def test_cli_defaults_and_resolve_local_model_dir(tmp_path: Path) -> None:
    assert DEFAULT_MLX_REPO == "vanch007/SherryOmni-1.0-MLX-4bit"
    assert "SherryOmni" in DEFAULT_SYSTEM_PROMPT
    assert _resolve_model_dir(tmp_path) == tmp_path
