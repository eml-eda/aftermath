"""Artifact paths, provenance manifests, and legacy metadata readers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArtifactPaths:
    root: Path
    state: Path
    models: Path
    results: Path
    logs: Path

    @classmethod
    def for_method(cls, output_root: Path, experiment: str, method_id: str) -> ArtifactPaths:
        root = output_root / experiment / method_id
        return cls(
            root=root,
            state=root / "state",
            models=root / "models",
            results=root / "results",
            logs=root / "logs",
        )

    def create(self) -> None:
        for path in (self.state, self.models, self.results, self.logs):
            path.mkdir(parents=True, exist_ok=True)


def _git_commit(repo_root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _package_versions() -> dict[str, str]:
    names = ("torch", "transformers", "datasets", "accelerate", "peft", "lm-eval")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checksums(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in {"run_manifest.json", "artifact.json"}
    }


def write_run_manifest(context: Any, status: str) -> Path:
    manifest_path = context.paths.root / "run_manifest.json"
    payload = {
        "schema_version": 1,
        "status": status,
        "created_at": datetime.now(UTC).isoformat(),
        "method": context.method.method_id,
        "config": context.config.to_dict(),
        "source_config": str(context.config.source_path) if context.config.source_path else None,
        "software": {
            "git_commit": _git_commit(context.repo_root),
            "source_sha256": source_digest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
        },
        "hardware": context.hardware_info(),
        "checksums": checksums(context.paths.root) if status == "complete" else {},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return manifest_path


def source_digest() -> str:
    """Include actual source bytes, including unpublished local edits."""
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_artifact_manifest(
    path: Path,
    *,
    artifact_type: str,
    method_id: str,
    model_id: str,
    model_revision: str | None,
    rank_config: list[list[int]] | None = None,
    method_config: dict[str, Any] | None = None,
) -> Path:
    payload = {
        "schema_version": 1,
        "artifact_type": artifact_type,
        "method": method_id,
        "model": {"id": model_id, "revision": model_revision},
        "rank_config": rank_config,
        "method_config": method_config,
    }
    target = path / "artifact.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return target


def load_method_config(model_path: str | Path, method_id: str) -> dict[str, Any] | None:
    """Load method-specific metadata without changing legacy rank readers."""
    model_path = Path(model_path)
    artifact_path = model_path / "artifact.json"
    if artifact_path.exists():
        payload = json.loads(artifact_path.read_text())
        if payload.get("method") == method_id and payload.get("method_config") is not None:
            return dict(payload["method_config"])
    method_path = model_path / f"{method_id}_config.json"
    return json.loads(method_path.read_text()) if method_path.exists() else None


def load_rank_config(model_path: str | Path) -> list[list[int]] | None:
    """Load new JSON metadata or the two legacy PyTorch metadata names."""
    model_path = Path(model_path)
    artifact_path = model_path / "artifact.json"
    if artifact_path.exists():
        payload = json.loads(artifact_path.read_text())
        ranks = payload.get("rank_config")
        return [[int(k), int(v)] for k, v in ranks] if ranks is not None else None

    json_path = model_path / "rank_config.json"
    if json_path.exists():
        ranks = json.loads(json_path.read_text())
        return [[int(k), int(v)] for k, v in ranks]

    for legacy_name in ("learned_qr_config.pt", "low_rank_config.pt"):
        legacy_path = model_path / legacy_name
        if legacy_path.exists():
            import torch

            ranks = torch.load(legacy_path, map_location="cpu", weights_only=True)
            return [[int(k), int(v)] for k, v in ranks]
    return None
