#!/usr/bin/env python3
"""Export a reviewed source snapshot without publishing research Git history."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def audit(root: Path) -> list[str]:
    """Report paths only; never print a matched credential value."""
    problems = []
    binary = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin", ".npy", ".npz",
              ".arrow", ".parquet", ".db", ".sqlite3", ".log", ".ipynb", ".zip", ".gz"}
    generated = {"artifacts", "checkpoints", "wandb", "runs", "lightning_logs", "outputs",
                 "__pycache__", ".ipynb_checkpoints", "HF_cache", ".venv"}
    credentials = re.compile(rb"hf_[A-Za-z0-9]{25,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{24,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
    for raw in git(root, "ls-files", "-z").split(b"\0"):
        if not raw:
            continue
        relative = Path(raw.decode())
        path = root / relative
        if path.is_symlink():
            problems.append(f"Review symlink before export: {relative}")
            continue
        if relative.suffix in binary or generated.intersection(relative.parts) or relative.parts[0].startswith("artifacts_"):
            problems.append(f"Generated/binary file: {relative}")
            continue
        if path.stat().st_size > 10 * 1024**2:
            problems.append(f"File exceeds 10 MiB source limit: {relative}")
            continue
        data = path.read_bytes()
        if credentials.search(data):
            problems.append(f"Potential credential literal: {relative}")
        if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
            problems.append(f"Review LFS object before export: {relative}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if git(root, "status", "--porcelain", "--untracked-files=normal").strip():
        parser.error("Commit/review changes first: only a clean snapshot can be exported")
    problems = audit(root)
    if problems:
        parser.error("Source audit failed:\n" + "\n".join(problems))
    output = args.output.expanduser().resolve()
    checksum = output.with_name(output.name + ".sha256")
    if output.exists() or checksum.exists():
        parser.error("Output or checksum already exists; choose a new name")
    if output.is_relative_to(root):
        parser.error("Export outside the checkout to avoid adding archives to Git")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tar.gz") as temporary:
        subprocess.run(["git", "-C", str(root), "archive", "--format=tar.gz",
                        "--prefix=aftermath-kv/", f"--output={temporary.name}", "HEAD"], check=True)
        with output.open("xb") as destination:
            destination.write(Path(temporary.name).read_bytes())
    checksum.write_text(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}\n")
    print(f"Source-only archive: {output}\nChecksum: {checksum}\nNo history or remote refs were changed.")


if __name__ == "__main__":
    main()
