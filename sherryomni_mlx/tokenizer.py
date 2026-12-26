"""Pure tokenizers + Jinja2 chat template wrapper (zero transformers runtime dependency)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment
from tokenizers import Tokenizer


def _tojson_filter(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class SherryTokenizer:
    """Thin wrapper over Hugging Face Rust `tokenizers` + Jinja2 template."""

    def __init__(self, tok: Tokenizer, template_str: str | None = None, eos_token: str = "<|im_end|>"):
        self._tok = tok
        self.eos_token = eos_token
        self.template_str = template_str
        self._env = Environment(loader=BaseLoader(), autoescape=False, trim_blocks=False, lstrip_blocks=False)
        self._env.filters["tojson"] = _tojson_filter
        self._env.globals["raise_exception"] = self._raise_template_error
        self._compiled_tpl = self._env.from_string(template_str) if template_str else None

    @staticmethod
    def _raise_template_error(msg: str) -> None:
        raise ValueError(f"Chat template error: {msg}")

    @classmethod
    def from_file(cls, tokenizer_json: str | Path, chat_template_path: str | Path | None = None) -> SherryTokenizer:
        tok = Tokenizer.from_file(str(tokenizer_json))
        tpl = Path(chat_template_path).read_text(encoding="utf-8") if chat_template_path and Path(chat_template_path).exists() else None
        return cls(tok, tpl)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = "low",
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> str:
        if self._compiled_tpl is None:
            raise RuntimeError("Chat template not loaded.")
        return self._compiled_tpl.render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            tools=tools,
            tool_choice=tool_choice,
        )


def load_speech_tokenizer(speech_tok_dir: str | Path) -> SherryTokenizer:
    """Build Qwen2 BPE speech tokenizer purely from `vocab.json` + `merges.txt` + `tokenizer_config.json`."""
    d = Path(speech_tok_dir)
    if (d / "tokenizer.json").exists():
        return SherryTokenizer.from_file(d / "tokenizer.json")
    from tokenizers import AddedToken, decoders, models, pre_tokenizers

    tok = Tokenizer(models.BPE.from_file(str(d / "vocab.json"), str(d / "merges.txt")))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    cfg_path = d / "tokenizer_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        added = cfg.get("added_tokens_decoder") or {}
        tokens = []
        for idx_str, meta in sorted(added.items(), key=lambda kv: int(kv[0])):
            tokens.append(
                AddedToken(
                    content=meta["content"],
                    single_word=bool(meta.get("single_word", False)),
                    lstrip=bool(meta.get("lstrip", False)),
                    rstrip=bool(meta.get("rstrip", False)),
                    normalized=bool(meta.get("normalized", False)),
                    special=bool(meta.get("special", False)),
                )
            )
        if tokens:
            tok.add_special_tokens(tokens)
    return SherryTokenizer(tok)
