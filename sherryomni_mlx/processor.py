"""Pure Python SherryOmniProcessor: audio expansion, speech IDs, and XML tool-call parsing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .audio import SAMPLE_RATE, extract_audio_features
from .config import SherryOmniConfig
from .tokenizer import SherryTokenizer, load_speech_tokenizer

_SPEECH_BOUNDARY = re.compile(r"[，。！？、；]|[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]{8}")
_TOOL_MARKUP = re.compile(r"</?(?:tool_call|tool_response|function|parameter)\b")
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def normalize_for_speech(text: str) -> str:
    """Normalize Markdown, currency, percentages, math symbols, and acronyms for clean Talker speech."""
    s = " ".join(text.split())
    # Strip inline Markdown and leading heading markers
    s = re.sub(r"(?:^|\s)#{1,6}\s+", " ", s)
    s = re.sub(r"[*_`]+", "", s)
    # Acronyms & arrows
    s = re.sub(r"\bGraphQL\b", "Graph Q L", s)
    s = s.replace("->", " to ").replace("→", " to ")
    # Currency: $129.50 -> 129 dollars and 50 cents; $80 -> 80 dollars
    def _fmt_usd(m: re.Match[str]) -> str:
        whole = m.group(1)
        cents = m.group(2)
        if cents and int(cents) > 0:
            return f"{whole} dollars and {int(cents)} cents"
        return f"{whole} dollars"
    s = re.sub(r"\$(\d+)(?:\.(\d{1,2}))?", _fmt_usd, s)
    # Percentages & math operators
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", s)
    s = s.replace("÷", " divided by ").replace("×", " times ").replace("=", " equals ")
    # Clean parentheses without merging adjacent words
    s = s.replace("(", ", ").replace(")", " ")
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r",\s*,+", ", ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def parse_think_and_answer(raw_text: str, prompt: str = "") -> tuple[str, str]:
    """Split `<think>...</think>` reasoning from visible answer."""
    text = raw_text.partition("<|im_end|>")[0].partition("<|endoftext|>")[0]
    if prompt.rsplit("<|im_start|>assistant", 1)[-1].rstrip().endswith("<think>") and not text.startswith("<think>"):
        text = "<think>" + text
    if text.lstrip().startswith("<think>"):
        stripped = text.lstrip()[len("<think>") :]
        reasoning, sep, rest = stripped.partition("</think>")
        if not sep:
            return reasoning.strip(), ""
        return reasoning.strip(), rest.strip()
    return "", text.strip()


def parse_tool_calls(visible_text: str) -> list[dict[str, Any]]:
    """Parse Qwen4 XML `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`."""
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_TOOL_CALL_RE.finditer(visible_text), start=1):
        name = m.group(1).strip()
        body = m.group(2)
        args: dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(body):
            key = pm.group(1).strip()
            val_raw = pm.group(2).strip()
            try:
                args[key] = json.loads(val_raw)
            except Exception:
                args[key] = val_raw
        calls.append(
            {
                "id": f"call_{idx}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return calls


class SherryOmniProcessor:
    def __init__(
        self,
        config: SherryOmniConfig,
        tokenizer: SherryTokenizer,
        speech_tokenizer: SherryTokenizer,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.speech_tokenizer = speech_tokenizer
        self.audio_token = "<|audio_pad|>"
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)
        if self.audio_token_id is None:
            self.audio_token_id = config.audio_token_id

    @classmethod
    def from_dir(cls, model_dir: str | Path, config: SherryOmniConfig | None = None) -> SherryOmniProcessor:
        d = Path(model_dir)
        cfg = config or SherryOmniConfig.from_dir(d)
        tok = SherryTokenizer.from_file(d / "tokenizer.json", d / "chat_template.jinja")
        sp_tok = load_speech_tokenizer(d / "speech_tokenizer")
        return cls(cfg, tok, sp_tok)

    def prepare_inputs(
        self,
        messages: list[dict[str, Any]],
        *,
        audio: list[np.ndarray] | np.ndarray | None = None,
        sampling_rate: int = SAMPLE_RATE,
        reasoning_effort: str | None = "low",
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        preserve_thinking: bool | None = None,
    ) -> dict[str, Any]:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            tools=tools,
            tool_choice=tool_choice,
            preserve_thinking=preserve_thinking,
        )
        if audio is None:
            waves: list[np.ndarray] = []
        elif isinstance(audio, np.ndarray) and audio.ndim == 1:
            waves = [audio]
        else:
            waves = list(audio)

        n_markers = prompt.count(self.audio_token)
        if n_markers != len(waves):
            raise ValueError(f"Expected {n_markers} audio clips matching <|audio_pad|> markers, got {len(waves)}")

        audio_features = audio_mask = audio_lengths = None
        if waves:
            audio_features, audio_mask, audio_lengths = extract_audio_features(waves, sampling_rate=sampling_rate)
            sizes = iter([int(v) for v in audio_lengths.tolist()])
            expanded_prompt = re.sub(
                re.escape(self.audio_token),
                lambda _: self.audio_token * next(sizes),
                prompt,
            )
            input_ids = self.tokenizer.encode(expanded_prompt, add_special_tokens=False)
            n_audio_ids = sum(1 for tid in input_ids if tid == self.audio_token_id)
            if n_audio_ids != int(audio_lengths.sum().item()):
                raise ValueError(
                    f"Audio placeholder mismatch: tokenized {n_audio_ids} vs expected {int(audio_lengths.sum().item())}"
                )
        else:
            input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)

        return {
            "prompt": prompt,
            "input_ids": np.array([input_ids], dtype=np.int32),
            "audio_features": audio_features,
            "audio_mask": audio_mask,
            "audio_lengths": audio_lengths,
        }

    def speech_ids(self, prompt: str, raw_answer: str, max_prefill: int = 4096) -> tuple[list[int], int]:
        """Retokenize final user turn + visible answer in speech vocabulary (matching PR #52381)."""
        _, answer = parse_think_and_answer(raw_answer, prompt=prompt)
        if not answer.strip():
            return [], 0
        last_tag = answer.rfind("<")
        if _TOOL_MARKUP.search(answer) or (last_tag >= 0 and "<tool_call>".startswith(answer[last_tag:])):
            return [], 0
        if any(tag in answer for tag in ("<think>", "</think>", "<|")):
            return [], 0

        question = prompt.rpartition("<|im_start|>user\n")[2].partition("<|im_end|>")[0]
        if "<|" in question:
            question = ""
        head = self.speech_tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
        tail = self.speech_tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        budget = max_prefill - len(head) - len(tail) - 9
        if budget < 0:
            raise ValueError("Insufficient Talker context for speech controls")
        context = self.speech_tokenizer.encode(question, add_special_tokens=False)
        user = head + context[max(0, len(context) - budget) :] + tail
        assistant = self.speech_tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        text = normalize_for_speech(answer)
        visible: list[int] = []
        start = 0
        for boundary in _SPEECH_BOUNDARY.finditer(text):
            visible.extend(self.speech_tokenizer.encode(text[start : boundary.end()], add_special_tokens=False))
            start = boundary.end()
        if start < len(text):
            visible.extend(self.speech_tokenizer.encode(text[start:], add_special_tokens=False))
        return user + assistant + visible, len(user)
