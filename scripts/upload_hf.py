"""Clean, zero-sidecar Hugging Face uploader for vanch007/SherryOmni-1.0-MLX-4bit."""

from __future__ import annotations

import os
from pathlib import Path

# Enable fast Xet/transfer upload
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from huggingface_hub import HfApi

REPO_ID = "vanch007/SherryOmni-1.0-MLX-4bit"
MODEL_DIR = Path(os.environ.get("SHERRYOMNI_MODEL_DIR", "models/sherryomni-1.0-mlx-4bit"))


def collect_clean_files(root: Path) -> list[str]:
    clean: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if p.name.startswith("._") or p.name in ("progress.json", ".DS_Store"):
            continue
        if rel.startswith(".cache/") or "/.cache/" in rel:
            continue
        # Exclude original BF16 root manifests (keep thinker/model.safetensors.index.json!)
        if rel in ("checksums.json", "model.safetensors.index.json"):
            continue
        clean.append(rel)
    return clean


def main() -> None:
    clean_files = collect_clean_files(MODEL_DIR)
    total_gb = sum((MODEL_DIR / r).stat().st_size for r in clean_files) / (1024**3)
    print(f"[check] {len(clean_files)} clean files, {total_gb:.3f} GiB", flush=True)
    assert "thinker/model.safetensors.index.json" in clean_files, "missing thinker index!"
    assert "model.safetensors.index.json" not in clean_files, "root BF16 index leaked!"
    assert not any("/._" in r or r.startswith("._") for r in clean_files), "._ sidecar leaked!"
    assert "README.md" in clean_files and "THIRD_PARTY_NOTICES.md" in clean_files, "missing model card!"
    assert "ngram/ngram_weight.bin" in clean_files and "ngram/ngram_meta.json" in clean_files, "missing ngram!"

    api = HfApi()
    url = api.create_repo(repo_id=REPO_ID, repo_type="model", private=False, exist_ok=True)
    print(f"[repo] ready: {url}", flush=True)

    # Use upload_large_folder with exact allow_patterns so every shard resumes cleanly via hf-xet
    # and zero exFAT ._* / progress.json files are ever uploaded.
    api.upload_large_folder(
        repo_id=REPO_ID,
        folder_path=str(MODEL_DIR),
        repo_type="model",
        allow_patterns=clean_files,
        num_workers=4,
        print_report=True,
        print_report_every=30,
    )
    # Post-upload remote audit
    remote = api.list_repo_files(repo_id=REPO_ID, repo_type="model")
    bad = [f for f in remote if f.startswith("._") or "/._" in f or "progress.json" in f or ".DS_Store" in f]
    print(f"[verify] remote files={len(remote)}, bad_sidecars={bad}", flush=True)
    if bad:
        raise RuntimeError(f"Unexpected sidecars on HF: {bad}")
    print(f"[done] uploaded cleanly to https://huggingface.co/{REPO_ID}", flush=True)


if __name__ == "__main__":
    main()
