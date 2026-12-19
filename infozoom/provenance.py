# -*- coding: utf-8 -*-
"""Reproducibility metadata for InfoZoom runs.

The manifest records code, environment, model and dataset fingerprints without
copying model weights or image data.  It is intentionally stdlib-only so every
CLI can write it even when optional analysis dependencies are missing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence


_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

_PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "numpy",
    "pandas",
    "Pillow",
    "scipy",
    "statsmodels",
    "scikit-learn",
    "peft",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(Path(__file__).resolve().parents[1]),
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def collect_git() -> Dict[str, Any]:
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
    }


def collect_environment() -> Dict[str, Any]:
    versions: Dict[str, str] = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
    }


def model_fingerprint(model_path: str | Path) -> Dict[str, Any]:
    """Hash small metadata files, never the weight shards themselves."""
    path = Path(model_path) if model_path else None
    if path is None or not path.exists():
        return {"path": str(model_path or ""), "exists": False, "sha256": ""}
    files: Dict[str, str] = {}
    for name in _MODEL_FILES:
        candidate = path / name
        if candidate.is_file():
            try:
                files[name] = sha256_file(candidate)
            except OSError:
                continue
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(files[name].encode("utf-8"))
    return {
        "path": str(path),
        "exists": True,
        "sha256": digest.hexdigest() if files else "",
        "files": files,
        "revision": os.environ.get("INFOZOOM_MODEL_REVISION", "").strip(),
    }


def dataset_fingerprint(
    ground_truth_path: Optional[str | Path] = None,
    image_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    ids = sorted(str(value) for value in (image_ids or []))
    id_digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    result: Dict[str, Any] = {
        "n_images": len(ids),
        "image_ids_sha256": id_digest,
    }
    if ground_truth_path:
        path = Path(ground_truth_path)
        result["ground_truth_path"] = str(path)
        result["ground_truth_sha256"] = (
            sha256_file(path) if path.is_file() else ""
        )
    return result


_SECRET_KEYS = {
    "api_key",
    "apikey",
    "secret",
    "password",
    "credential",
    "authorization",
    "auth_token",
    "access_token",
    "hf_token",
}
_SECRET_SUFFIXES = ("_api_key", "_secret", "_password", "_credential")


def _is_secret_key(name: str) -> bool:
    lowered = name.lower()
    return lowered in _SECRET_KEYS or lowered.endswith(_SECRET_SUFFIXES)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # json.dumps would emit invalid JSON tokens (NaN/Infinity) otherwise.
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            name = str(key)
            if _is_secret_key(name):
                result[name] = "***"
            else:
                result[name] = _jsonable(item)
        return result
    return str(value)


def build_run_manifest(
    *,
    command: str,
    args: Any = None,
    model: Optional[str] = None,
    model_revision: Optional[str] = None,
    dataset: Optional[Dict[str, Any]] = None,
    prompt_path: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    model_info = model_fingerprint(model) if model else {}
    if model_revision:
        model_info["revision"] = str(model_revision)
    prompt_info: Dict[str, Any] = {}
    if prompt_path:
        prompt = Path(prompt_path)
        prompt_info = {
            "path": str(prompt),
            "sha256": sha256_file(prompt) if prompt.is_file() else "",
        }
    raw_args = vars(args) if hasattr(args, "__dict__") else args
    code_snapshot = os.environ.get("INFOZOOM_CODE_SNAPSHOT_SHA256", "").strip()
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "code_snapshot_sha256": code_snapshot or None,
        "args": _jsonable(raw_args),
        "git": collect_git(),
        "environment": collect_environment(),
        "model": model_info or None,
        "dataset": _jsonable(dataset or {}),
        "prompt": prompt_info,
        "output_dir": str(output_dir) if output_dir else None,
        "extra": _jsonable(extra or {}),
    }
    return manifest


def write_run_manifest(
    output_dir: str | Path,
    *,
    filename: str = "run_manifest.json",
    overwrite: bool = False,
    **kwargs: Any,
) -> Path:
    """Write a run manifest, preserving earlier manifests by default.

    Several commands write into the same output directory.  Overwriting
    ``run_manifest.json`` would silently destroy the provenance of the
    previous run, so an existing file is numbered instead
    (``run_manifest.1.json``, ``run_manifest.2.json``, ...).
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = build_run_manifest(output_dir=directory, **kwargs)
    target = directory / filename
    if target.exists() and not overwrite:
        stem, suffix = target.stem, target.suffix
        index = 1
        while True:
            candidate = directory / f"{stem}.{index}{suffix}"
            if not candidate.exists():
                target = candidate
                break
            index += 1
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def append_run_index(
    index_path: str | Path,
    *,
    run_id: str,
    manifest_path: str | Path,
    model: str = "",
    dataset: str = "",
    n_images: int = 0,
    command: str = "",
    output: str = "",
    status: str = "completed",
) -> Path:
    """Append one row to the tracked experiment index."""
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_id", "created_at", "git_commit", "model", "dataset",
        "n_images", "command", "output", "manifest", "status",
    ]
    exists = path.is_file()
    manifest = {}
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    row = {
        "run_id": run_id,
        "created_at": manifest.get("created_at", ""),
        "git_commit": manifest.get("git", {}).get("commit", ""),
        "model": model,
        "dataset": dataset,
        "n_images": n_images,
        "command": command,
        "output": output,
        "manifest": str(manifest_path),
        "status": status,
    }
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return path
