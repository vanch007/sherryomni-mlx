"""Disk-safe shard-streaming quantizing converter for SherryOmni 1.0 -> Pure MLX."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import huggingface_hub.constants as _hf_constants
import mlx.core as mx
import numpy as np
from huggingface_hub import HfApi, get_token, hf_hub_download
from safetensors import safe_open

GB = 1024**3
DEFAULT_REPO = "valendra/sherryomni-1.0"
META_FILES = [
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "checksums.json",
    "LICENSE",
    "LICENSE-Qwen4",
    "speech_tokenizer/merges.txt",
    "speech_tokenizer/tokenizer_config.json",
    "speech_tokenizer/vocab.json",
]


class _NoExternalRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never forward Hugging Face Bearer tokens to external CDN domains."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = (urllib.parse.urlparse(newurl).hostname or "").lower()
        if host == "huggingface.co" or host.endswith(".huggingface.co"):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def _resolve_hf_cdn_url(repo_id: str, filename: str, revision: str = "main") -> str | None:
    quoted_file = urllib.parse.quote(filename.lstrip("/"), safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    url = f"https://huggingface.co/{repo_id}/resolve/{quoted_rev}/{quoted_file}"
    headers = {"User-Agent": "sherryomni-mlx/0.1"}
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    opener = urllib.request.build_opener(_NoExternalRedirectHandler())
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with opener.open(req, timeout=30) as resp:
            host = (urllib.parse.urlparse(resp.geturl()).hostname or "").lower()
            if host and host != "huggingface.co" and not host.endswith(".huggingface.co"):
                return resp.geturl()
            return None
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            loc = exc.headers.get("Location")
            if loc:
                host = (urllib.parse.urlparse(loc).hostname or "").lower()
                if host and host != "huggingface.co" and not host.endswith(".huggingface.co"):
                    return loc
        return None
    except Exception:
        return None


def fast_download_file(repo_id: str, filename: str, local_dir: Path, revision: str = "main") -> Path:
    """Download one HF file with aria2c (-x 16 -s 16) CDN acceleration, fallback to hf_hub_download."""
    dest = Path(local_dir) / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    aria2c = shutil.which("aria2c")
    if aria2c is not None:
        cdn_url = _resolve_hf_cdn_url(repo_id, filename, revision=revision)
        if cdn_url:
            if dest.is_symlink():
                dest.unlink()
            print(f"[download] {filename} via aria2c (-x 16 -s 16)...", flush=True)
            res = subprocess.run(
                [
                    aria2c,
                    "-x", "16", "-s", "16", "-k", "8M",
                    "--file-allocation=none",
                    "--continue=true",
                    "--auto-file-renaming=false",
                    "--max-tries=5",
                    "--retry-wait=2",
                    "--summary-interval=10",
                    "--console-log-level=warn",
                    "-d", str(dest.parent),
                    "-o", dest.name,
                    cdn_url,
                ],
                check=False,
            )
            if res.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
                return dest
            print(f"[download] aria2c exit={res.returncode}, falling back to hf_hub_download", flush=True)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    _hf_constants.HF_HUB_ENABLE_HF_TRANSFER = True
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_dir=str(local_dir)))


def check_disk_space(target_dir: Path, min_free_gb: float, *, force: bool = False) -> float:
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / GB
    if free_gb < min_free_gb and not force:
        raise RuntimeError(
            f"Insufficient free space at {probe}: {free_gb:.2f} GiB < {min_free_gb:.2f} GiB safety margin"
        )
    return free_gb


def _np_to_mx(arr: np.ndarray, *, cast_bf16: bool = False) -> mx.array:
    """Zero-torch safetensors tensor to mx.array."""
    if arr.dtype == np.uint16:
        # safetensors numpy fallback sometimes returns uint16 raw BF16 bits
        return mx.array(arr).view(mx.bfloat16)
    x = mx.array(arr)
    if cast_bf16 and x.dtype in (mx.float32, mx.float16):
        x = x.astype(mx.bfloat16)
    return x


def _read_tensor_mx(sf_handle: Any, key: str, *, keep_fp32: bool = False) -> mx.array:
    """Read tensor via PyTorch safe_open (for BF16 fidelity) or numpy fallback -> mx.array."""
    t = sf_handle.get_tensor(key)
    if hasattr(t, "dtype"):
        import torch

        if t.dtype == torch.bfloat16:
            return mx.array(t.view(torch.uint16).cpu().numpy()).view(mx.bfloat16)
        arr = t.cpu().numpy()
        x = mx.array(arr)
        if not keep_fp32 and x.dtype in (mx.float32, mx.float16):
            return x.astype(mx.bfloat16)
        return x
    return _np_to_mx(t, cast_bf16=not keep_fp32)


def _quantize_to_dict(out: dict[str, mx.array], key_base: str, w: mx.array, bits: int, group_size: int) -> None:
    wq, sc, bi = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    out[f"{key_base}.weight"] = wq
    out[f"{key_base}.scales"] = sc
    out[f"{key_base}.biases"] = bi


def _should_quantize_thinker_linear(key: str, shape: tuple[int, ...], group_size: int) -> bool:
    if len(shape) != 2 or shape[1] % group_size != 0 or not key.endswith(".weight"):
        return False
    # Quantize large dense matrices + embeddings/lm_head; keep sensitive tiny norms/routers/gates/indexer/HC/PLE in BF16.
    if key in ("model.embed_tokens.weight", "lm_head.weight"):
        return True
    if any(
        tag in key
        for tag in (
            ".linear_attn.in_proj_qkv.weight",
            ".linear_attn.in_proj_z.weight",
            ".linear_attn.out_proj.weight",
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.shared_expert.gate_proj.weight",
            ".mlp.shared_expert.up_proj.weight",
            ".mlp.shared_expert.down_proj.weight",
        )
    ):
        return True
    return False


def _map_acoustic_key(k: str) -> str | None:
    if k.endswith(".num_batches_tracked"):
        return None
    if k.startswith("projector.project."):
        return k.replace("projector.project.0.", "projector.norm0.").replace(
            "projector.project.1.", "projector.linear1."
        ).replace("projector.project.2.", "projector.norm2.").replace(
            "projector.project.3.", "projector.linear3."
        ).replace("projector.project.4.", "projector.norm4.")
    if k.startswith("encoder.subsampler.layers."):
        parts = k.split(".")
        idx = parts[3]
        return f"encoder.subsampler.conv{idx}.{'.'.join(parts[4:])}"
    return k


def _map_code2wav_key(k: str, num_dec_blocks: int = 4) -> str | None:
    if k.startswith("code2wav.upsample."):
        parts = k.split(".")
        stage = parts[2]
        sub = parts[3]
        rest = ".".join(parts[4:])
        if sub == "0":
            return f"upsample.{stage}.conv.{rest}"
        return f"upsample.{stage}.convnext.{rest}"
    if k.startswith("code2wav.decoder.0."):
        return "dec_in." + k[len("code2wav.decoder.0.") :]
    act_idx = str(num_dec_blocks + 1)
    out_idx = str(num_dec_blocks + 2)
    if k.startswith(f"code2wav.decoder.{act_idx}."):
        return "dec_act." + k[len(f"code2wav.decoder.{act_idx}.") :]
    if k.startswith(f"code2wav.decoder.{out_idx}."):
        return "dec_out." + k[len(f"code2wav.decoder.{out_idx}.") :]
    if k.startswith("code2wav.decoder."):
        parts = k.split(".")
        bi = int(parts[2]) - 1
        elem = parts[4]
        rest = ".".join(parts[5:])
        elem_map = {"0": "act0", "1": "up", "2": "res1", "3": "res2", "4": "res3"}
        return f"dec_blocks.{bi}.{elem_map[elem]}.{rest}"
    if k.startswith("code2wav."):
        return k[len("code2wav.") :]
    return None


@dataclass
class ConversionConfig:
    repo_id: str = DEFAULT_REPO
    output_dir: Path = Path("models/sherryomni-1.0-mlx-4bit")
    staging_dir: Path = Path("models/.staging")
    thinker_bits: int = 4
    ngram_bits: int = 4
    acoustic_bits: int = 8
    talker_bits: int = 4
    group_size: int = 64
    min_free_gb: float = 6.0
    force: bool = False


def fetch_meta(cfg: ConversionConfig) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for fn in META_FILES:
        dest = cfg.output_dir / fn
        if dest.exists() and dest.stat().st_size > 0:
            continue
        fast_download_file(cfg.repo_id, fn, cfg.output_dir)
    cache_dir = cfg.output_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    print("[meta] tokenizer & config assets ready.", flush=True)


def convert_acoustic(cfg: ConversionConfig, *, src_path: Path | None = None) -> Path:
    out_dir = cfg.output_dir / "acoustic"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_file = out_dir / "acoustic.safetensors"
    if done_file.exists() and done_file.stat().st_size > 0:
        print(f"[acoustic] already converted: {done_file}", flush=True)
        return done_file

    check_disk_space(cfg.output_dir, cfg.min_free_gb, force=cfg.force)
    delete_after = False
    if src_path is None:
        cfg.staging_dir.mkdir(parents=True, exist_ok=True)
        src_path = fast_download_file(cfg.repo_id, "acoustic.safetensors", cfg.staging_dir)
        delete_after = True

    out: dict[str, mx.array] = {}
    try:
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                mk = _map_acoustic_key(k)
                if mk is None:
                    continue
                is_proj = mk.startswith("projector.")
                w = _read_tensor_mx(f, k, keep_fp32=is_proj)
                if w.ndim == 4:
                    # Conv2d: OIHW -> OHWI
                    w = w.transpose(0, 2, 3, 1)
                elif w.ndim == 3:
                    # Conv1d: OIK -> OKI
                    w = w.transpose(0, 2, 1)
                elif (
                    cfg.acoustic_bits in (4, 8)
                    and not is_proj
                    and mk.startswith("encoder.layers.")
                    and mk.endswith(".weight")
                    and w.ndim == 2
                    and w.shape[1] % cfg.group_size == 0
                ):
                    _quantize_to_dict(out, mk[: -len(".weight")], w, cfg.acoustic_bits, cfg.group_size)
                    continue
                out[mk] = w
        mx.eval(*out.values())
        mx.save_safetensors(str(done_file), out)
        (out_dir / "mlx_config.json").write_text(
            json.dumps({"bits": cfg.acoustic_bits, "group_size": cfg.group_size}, indent=2),
            encoding="utf-8",
        )
        print(f"[acoustic] saved {done_file} ({done_file.stat().st_size / GB:.3f} GiB)", flush=True)
    finally:
        if delete_after and src_path.exists():
            src_path.unlink()
        del out
        gc.collect()
        mx.clear_cache()
    return done_file


def convert_speech(cfg: ConversionConfig, *, src_path: Path | None = None) -> tuple[Path, Path]:
    t_dir = cfg.output_dir / "talker"
    c_dir = cfg.output_dir / "code2wav"
    t_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    t_done = t_dir / "talker.safetensors"
    c_done = c_dir / "code2wav.safetensors"
    if t_done.exists() and t_done.stat().st_size > 0 and c_done.exists() and c_done.stat().st_size > 0:
        print("[speech] already converted.", flush=True)
        return t_done, c_done

    check_disk_space(cfg.output_dir, cfg.min_free_gb + 4.0, force=cfg.force)
    delete_after = False
    if src_path is None:
        cfg.staging_dir.mkdir(parents=True, exist_ok=True)
        src_path = fast_download_file(cfg.repo_id, "speech.safetensors", cfg.staging_dir)
        delete_after = True

    talker_out: dict[str, mx.array] = {}
    code2wav_out: dict[str, mx.array] = {}
    try:
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            # 1) Code2Wav (keep pristine BF16, ~0.40 GiB)
            for k in sorted(keys):
                if not k.startswith("code2wav."):
                    continue
                mk = _map_code2wav_key(k)
                if mk is None:
                    continue
                w = _read_tensor_mx(f, k)
                if w.ndim == 3:
                    # Distinguish ConvTranspose1d (upsample.*.conv / dec_blocks.*.up.conv) vs Conv1d.
                    is_transconv = ".up.conv.weight" in mk or (
                        mk.startswith("upsample.") and ".convnext." not in mk and mk.endswith(".conv.weight")
                    )
                    if is_transconv:
                        # PyTorch ConvTranspose1d: (C_in, C_out, K) -> MLX (C_out, K, C_in)
                        w = w.transpose(1, 2, 0)
                    else:
                        # PyTorch Conv1d: (C_out, C_in/g, K) -> MLX (C_out, K, C_in/g)
                        w = w.transpose(0, 2, 1)
                code2wav_out[mk] = w
            mx.eval(*code2wav_out.values())
            mx.save_safetensors(str(c_done), code2wav_out)
            del code2wav_out
            gc.collect()
            mx.clear_cache()
            print(f"[code2wav] saved {c_done} ({c_done.stat().st_size / GB:.3f} GiB)", flush=True)

            # 2) Talker non-expert weights (BF16; ~0.9 GiB total for speech_emb + code_predictor + dense norms/proj)
            for k in sorted(keys):
                if not (k.startswith("talker.") or k == "speech_embedding.weight"):
                    continue
                if ".mlp.experts." in k:
                    continue
                mk = k
                if mk.startswith("talker.code_predictor.model."):
                    mk = "code_predictor." + mk[len("talker.code_predictor.model.") :]
                elif mk.startswith("talker.model."):
                    mk = mk[len("talker.model.") :]
                elif mk.startswith("talker."):
                    mk = mk[len("talker.") :]
                w = _read_tensor_mx(f, k)
                if (
                    cfg.talker_bits in (4, 8)
                    and mk.startswith("layers.")
                    and any(
                        s in mk
                        for s in (
                            ".self_attn.q_proj.weight",
                            ".self_attn.k_proj.weight",
                            ".self_attn.v_proj.weight",
                            ".self_attn.o_proj.weight",
                            ".mlp.shared_expert.gate_proj.weight",
                            ".mlp.shared_expert.up_proj.weight",
                            ".mlp.shared_expert.down_proj.weight",
                        )
                    )
                    and w.shape[1] % cfg.group_size == 0
                ):
                    _quantize_to_dict(talker_out, mk[: -len(".weight")], w, cfg.talker_bits, cfg.group_size)
                else:
                    talker_out[mk] = w

            # 3) Stack Talker 128 per-layer experts into SwitchGLU [128, out, in] & quantize
            for li in range(20):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    arrs = [
                        _read_tensor_mx(f, f"talker.model.layers.{li}.mlp.experts.{e}.{proj}.weight")
                        for e in range(128)
                    ]
                    stacked = mx.stack(arrs, axis=0)
                    base = f"layers.{li}.mlp.experts.{proj}"
                    if cfg.talker_bits in (4, 8) and stacked.shape[-1] % cfg.group_size == 0:
                        _quantize_to_dict(talker_out, base, stacked, cfg.talker_bits, cfg.group_size)
                    else:
                        talker_out[f"{base}.weight"] = stacked
                    mx.eval(*[talker_out[x] for x in list(talker_out.keys())[-3:]])
                    del arrs, stacked

        mx.eval(*talker_out.values())
        mx.save_safetensors(str(t_done), talker_out)
        (t_dir / "mlx_config.json").write_text(
            json.dumps({"bits": cfg.talker_bits, "group_size": cfg.group_size}, indent=2),
            encoding="utf-8",
        )
        print(f"[talker] saved {t_done} ({t_done.stat().st_size / GB:.3f} GiB)", flush=True)
    finally:
        if delete_after and src_path.exists():
            src_path.unlink()
        gc.collect()
        mx.clear_cache()
    return t_done, c_done


def convert_ngram_and_thinker(cfg: ConversionConfig) -> tuple[Path, Path]:
    """Stream model-00001..00033 one shard at a time -> packed ngram 4-bit bins + thinker 4-bit shards."""
    idx_path = cfg.output_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        fast_download_file(cfg.repo_id, "model.safetensors.index.json", cfg.output_dir)
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    wm: dict[str, str] = idx_data["weight_map"]
    shards = sorted({sh for sh in wm.values() if sh.startswith("model-")})

    # Setup ngram flat binary store (exact order shard_0 .. shard_127!)
    ng_dir = cfg.output_dir / "ngram"
    ng_dir.mkdir(parents=True, exist_ok=True)
    ng_meta_path = ng_dir / "ngram_meta.json"
    ng_rows_per_shard = 1_250_028
    ng_shards_total = 128
    ng_dim = 128
    ng_total_rows = ng_rows_per_shard * ng_shards_total
    ng_packed_cols = (ng_dim * cfg.ngram_bits) // 32
    ng_groups = ng_dim // cfg.group_size
    ng_done_set_path = ng_dir / "progress.json"
    ng_done_shards: set[int] = set(json.loads(ng_done_set_path.read_text()) if ng_done_set_path.exists() else [])

    # Setup thinker output dir with per-input-shard resume tracking
    th_dir = cfg.output_dir / "thinker"
    th_dir.mkdir(parents=True, exist_ok=True)
    th_index_path = th_dir / "model.safetensors.index.json"
    th_weight_map: dict[str, str] = (
        json.loads(th_index_path.read_text())["weight_map"] if th_index_path.exists() else {}
    )
    th_done_path = th_dir / "progress.json"
    th_done_shards: set[str] = set(json.loads(th_done_path.read_text()) if th_done_path.exists() else [])

    w_bin = ng_dir / "ngram_weight.bin"
    s_bin = ng_dir / "ngram_scales.bin"
    b_bin = ng_dir / "ngram_biases.bin"
    if len(ng_done_shards) < ng_shards_total:
        # Pre-open r+b or create empty files of exact byte length? On exFAT sparse allocation is slow;
        # create sequentially since model-00001..00011 arrive in exact shard_0..shard_127 order!
        for p in (w_bin, s_bin, b_bin):
            if not p.exists():
                p.touch()

    def _write_ngram_shard(shard_idx: int, w_u32: np.ndarray, s_u16: np.ndarray, b_u16: np.ndarray) -> None:
        w_off = shard_idx * ng_rows_per_shard * ng_packed_cols * 4
        s_off = shard_idx * ng_rows_per_shard * ng_groups * 2
        b_off = shard_idx * ng_rows_per_shard * ng_groups * 2
        for path, off, arr in ((w_bin, w_off, w_u32), (s_bin, s_off, s_u16), (b_bin, b_off, b_u16)):
            with open(path, "r+b") as fp:
                fp.seek(off)
                fp.write(np.ascontiguousarray(arr).tobytes())

    for si, shard_name in enumerate(shards, start=1):
        keys_in_shard = [k for k, sh in wm.items() if sh == shard_name]
        ng_keys = [k for k in keys_in_shard if ".ngram_embedding.shard_" in k]
        th_keys = [k for k in keys_in_shard if ".ngram_embedding.shard_" not in k]
        need_ng = any(int(k.split("shard_")[1].split(".")[0]) not in ng_done_shards for k in ng_keys)
        need_th = bool(th_keys) and shard_name not in th_done_shards
        if not need_ng and not need_th:
            print(f"[{si:02d}/{len(shards)}] skip already converted {shard_name}", flush=True)
            continue

        free_gb = check_disk_space(cfg.output_dir, cfg.min_free_gb, force=cfg.force)
        print(f"[{si:02d}/{len(shards)}] {shard_name} (free={free_gb:.2f} GiB, ng={need_ng}, th={need_th})", flush=True)
        cfg.staging_dir.mkdir(parents=True, exist_ok=True)
        cand = cfg.staging_dir / shard_name
        reuse = False
        if cand.exists() and cand.stat().st_size > 0 and not Path(str(cand) + ".aria2").exists():
            try:
                with safe_open(str(cand), framework="pt", device="cpu") as _chk:
                    _ = list(_chk.keys())
                reuse = True
                print(f"[reuse] valid staged shard {shard_name}", flush=True)
            except Exception:
                cand.unlink(missing_ok=True)
        shard_path = cand if reuse else fast_download_file(cfg.repo_id, shard_name, cfg.staging_dir)
        completed_ok = False

        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                # Handle ngram shards
                for k in sorted(ng_keys, key=lambda s: int(s.split("shard_")[1].split(".")[0])):
                    n_idx = int(k.split("shard_")[1].split(".")[0])
                    if n_idx in ng_done_shards:
                        continue
                    t_bf = _read_tensor_mx(f, k)
                    wq, sc, bi = mx.quantize(t_bf, group_size=cfg.group_size, bits=cfg.ngram_bits, mode="affine")
                    mx.eval(wq, sc, bi)
                    _write_ngram_shard(
                        n_idx,
                        np.array(wq, dtype=np.uint32),
                        np.array(sc.view(mx.uint16), dtype=np.uint16),
                        np.array(bi.view(mx.uint16), dtype=np.uint16),
                    )
                    del t_bf, wq, sc, bi
                    ng_done_shards.add(n_idx)
                    ng_done_set_path.write_text(json.dumps(sorted(ng_done_shards)), encoding="utf-8")
                    mx.clear_cache()

                # Handle thinker keys in this shard
                if need_th:
                    out_tensors: dict[str, mx.array] = {}
                    for k in sorted(th_keys):
                        w = _read_tensor_mx(f, k)
                        if k.endswith(".mlp.experts.gate_up_proj"):
                            # Fused [256, 1024, 2048] -> split gate_proj [256, 512, 2048] + up_proj [256, 512, 2048]
                            base = k[: -len(".gate_up_proj")]
                            gate, up = mx.split(w, 2, axis=1)
                            mx.eval(gate, up)
                            if cfg.thinker_bits in (4, 8):
                                _quantize_to_dict(out_tensors, f"{base}.gate_proj", gate, cfg.thinker_bits, cfg.group_size)
                                _quantize_to_dict(out_tensors, f"{base}.up_proj", up, cfg.thinker_bits, cfg.group_size)
                            else:
                                out_tensors[f"{base}.gate_proj.weight"] = gate
                                out_tensors[f"{base}.up_proj.weight"] = up
                            del w, gate, up
                        elif k.endswith(".mlp.experts.down_proj"):
                            base = k[: -len(".down_proj")]
                            if cfg.thinker_bits in (4, 8):
                                _quantize_to_dict(out_tensors, f"{base}.down_proj", w, cfg.thinker_bits, cfg.group_size)
                            else:
                                out_tensors[f"{base}.down_proj.weight"] = w
                            del w
                        elif k.endswith((".linear_attn.conv1d.weight", ".ple.conv1d.weight")):
                            # Store flattened [C, K] as `conv_weight`
                            new_k = k[: -len("conv1d.weight")] + "conv_weight"
                            out_tensors[new_k] = w.squeeze(1)
                        elif cfg.thinker_bits in (4, 8) and _should_quantize_thinker_linear(k, w.shape, cfg.group_size):
                            _quantize_to_dict(out_tensors, k[: -len(".weight")], w, cfg.thinker_bits, cfg.group_size)
                            del w
                        else:
                            out_tensors[k] = w
                    if out_tensors:
                        out_shard_name = f"thinker-{si:05d}.safetensors"
                        mx.eval(*out_tensors.values())
                        mx.save_safetensors(str(th_dir / out_shard_name), out_tensors)
                        for tk in out_tensors:
                            th_weight_map[tk] = out_shard_name
                        th_index_path.write_text(
                            json.dumps({"metadata": {"format": "mlx"}, "weight_map": th_weight_map}, indent=2),
                            encoding="utf-8",
                        )
                        print(
                            f"    saved {out_shard_name} ({(th_dir / out_shard_name).stat().st_size / GB:.3f} GiB, {len(out_tensors)} tensors)",
                            flush=True,
                        )
                        del out_tensors
                    th_done_shards.add(shard_name)
                    th_done_path.write_text(json.dumps(sorted(th_done_shards)), encoding="utf-8")
            completed_ok = True
        finally:
            if completed_ok and shard_path.exists():
                shard_path.unlink()
            st_cache = cfg.staging_dir / ".cache"
            if completed_ok and st_cache.exists():
                shutil.rmtree(st_cache, ignore_errors=True)
            gc.collect()
            mx.clear_cache()

    if len(ng_done_shards) == ng_shards_total:
        ng_meta_path.write_text(
            json.dumps(
                {
                    "total_rows": ng_total_rows,
                    "rows_per_shard": ng_rows_per_shard,
                    "num_shards": ng_shards_total,
                    "dim": ng_dim,
                    "bits": cfg.ngram_bits,
                    "group_size": cfg.group_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    (th_dir / "mlx_config.json").write_text(
        json.dumps({"bits": cfg.thinker_bits, "group_size": cfg.group_size}, indent=2),
        encoding="utf-8",
    )
    if cfg.staging_dir.exists():
        shutil.rmtree(cfg.staging_dir, ignore_errors=True)
    return th_dir, ng_dir


def format_dry_run(cfg: ConversionConfig) -> str:
    info = HfApi().model_info(cfg.repo_id, files_metadata=True)
    total_raw = sum(int(s.size or 0) for s in info.siblings)
    max_shard = max(int(s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
    est_th = 64.26 * (cfg.thinker_bits / 16.0) * 1.12 if cfg.thinker_bits in (4, 8) else 64.26
    est_ng = 38.15 * (cfg.ngram_bits / 16.0) * 1.125 if cfg.ngram_bits in (4, 8) else 38.15
    est_ac = 3.72 * (cfg.acoustic_bits / 16.0) * 1.12 if cfg.acoustic_bits in (4, 8) else 3.72
    est_sp = 0.40 + 0.26 + 0.58 + 5.93 * (cfg.talker_bits / 16.0) * 1.12 if cfg.talker_bits in (4, 8) else 7.18
    est_total = est_th + est_ng + est_ac + est_sp
    free_out = check_disk_space(cfg.output_dir, 0.0, force=True)
    return "\n".join(
        [
            "=== SherryOmni 1.0 MLX Streaming Conversion Plan ===",
            f"Source repo:    {cfg.repo_id} ({total_raw / GB:.2f} GiB total raw, 51 files)",
            f"Output dir:     {cfg.output_dir} (free: {free_out:.2f} GiB)",
            f"Staging dir:    {cfg.staging_dir} (max 1 shard: {max_shard / GB:.2f} GiB)",
            f"Thinker bits:   {cfg.thinker_bits} (est {est_th:.2f} GiB)",
            f"N-gram bits:    {cfg.ngram_bits} (est {est_ng:.2f} GiB, RAM or --mmap-ngram)",
            f"Acoustic bits:  {cfg.acoustic_bits} (est {est_ac:.2f} GiB, projector FP32)",
            f"Talker bits:    {cfg.talker_bits} (est {est_sp:.2f} GiB, code2wav/code_predictor/speech_emb BF16)",
            f"Est final size: {est_total:.2f} GiB | Peak disk (final + 1 shard): {est_total + max_shard / GB:.2f} GiB",
        ]
    )
