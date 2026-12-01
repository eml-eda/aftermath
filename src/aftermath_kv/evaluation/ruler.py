"""Native, resumable RULER v1 evaluation for repository model variants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

RULER_COMMIT = "c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a"
RULER_URL = "https://github.com/NVIDIA/RULER.git"
RULER_LFS_ASSETS = {
    "scripts/data/synthetic/json/english_words.json": (
        "https://media.githubusercontent.com/media/NVIDIA/RULER/"
        f"{RULER_COMMIT}/scripts/data/synthetic/json/english_words.json",
        "affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca",
    )
}
TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)
CATEGORIES = {
    **{task: "retrieval" for task in TASKS[:8]},
    "vt": "multi_hop",
    "cwe": "aggregation",
    "fwe": "aggregation",
    "qa_1": "qa",
    "qa_2": "qa",
}
MAX_NEW_TOKENS = {
    **{task: 128 for task in TASKS[:8]},
    "vt": 30,
    "cwe": 120,
    "fwe": 50,
    "qa_1": 32,
    "qa_2": 32,
}

RULER_PROMPT_PROTOCOL = "official_paired_v3"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def score_prediction(
    prediction: str, references: list[str], *, any_reference: bool = False
) -> float:
    """Match the official RULER v1 case-insensitive inclusion metric."""
    text = prediction.lower().strip()
    valid = [str(reference).lower().strip() for reference in references if reference is not None]
    matches = [reference in text for reference in valid]
    if not matches:
        return 0.0
    return float(any(matches)) if any_reference else sum(matches) / len(matches)


def paired_examples(examples: list[dict]) -> list[dict]:
    """NIAH's upstream index is a character offset, not a unique sample ID."""
    return [{**row, "official_index": row.get("official_index", row["index"]), "index": i}
            for i, row in enumerate(examples)]


def example_hash(example: dict) -> str:
    return hashlib.sha256(json.dumps(example, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def official_task_score(rows: list[dict], task: str, scorer) -> float:
    """Call the pinned scorer and require parity before reporting a task mean."""
    if not rows or any(not row["references"] for row in rows):
        raise ValueError("Official scoring requires examples with nonempty references")
    predictions = [r["prediction"] for r in rows]
    references = [r["references"] for r in rows]
    metric = scorer.string_match_part if task in {"qa_1", "qa_2"} else scorer.string_match_all
    value = metric(predictions, references)
    partial = [([str(ref).lower() in text.lower() for ref in refs], task in {"qa_1", "qa_2"})
               for text, refs in zip(predictions, references, strict=True)]
    scores = [float(any(hits)) if any_ref else sum(hits) / len(hits) for hits, any_ref in partial]
    if value != round(sum(scores) / len(scores) * 100, 2):
        raise ValueError(f"Official scorer parity failed: {task}")
    return value / 100


def _check_prepare_dependencies() -> None:
    import importlib

    required = {
        "bs4": "beautifulsoup4",
        "html2text": "html2text",
        "nltk": "nltk",
        "scipy": "scipy",
        "tenacity": "tenacity",
        "wonderwords": "wonderwords",
        "yaml": "pyyaml",
    }
    missing = []
    for module, package in required.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        packages = " ".join(sorted(missing))
        raise RuntimeError(
            "Missing RULER preparation dependencies. Install them before retrying with: "
            f"uv pip install --python .venv/bin/python {packages}"
        )


def _ensure_lfs_assets(source: Path) -> None:
    import urllib.request

    for relative, (url, expected_hash) in RULER_LFS_ASSETS.items():
        destination = source / relative
        valid = destination.is_file() and (
            hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash
        )
        if valid:
            continue
        temporary = destination.with_suffix(destination.suffix + ".download")
        try:
            urllib.request.urlretrieve(url, temporary)
            digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            if digest != expected_hash:
                raise RuntimeError(f"RULER asset checksum mismatch for {relative}: {digest}")
            json.loads(temporary.read_text())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_data(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    _check_prepare_dependencies()
    source = Path(args.source_dir).resolve()
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", RULER_URL, str(source)], check=True)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=source, check=True, capture_output=True, text=True
    ).stdout.strip()
    if not revision.startswith(RULER_COMMIT):
        subprocess.run(["git", "fetch", "origin", RULER_COMMIT], cwd=source, check=True)
        subprocess.run(["git", "checkout", "--detach", RULER_COMMIT], cwd=source, check=True)
    _ensure_lfs_assets(source)

    source_data = source / "scripts/data/synthetic/json"
    if not (source_data / "PaulGrahamEssays.json").is_file():
        subprocess.run([args.python, "download_paulgraham_essay.py"], cwd=source_data, check=True)
    if not all((source_data / name).is_file() for name in ("squad.json", "hotpotqa.json")):
        subprocess.run(["bash", "download_qa_dataset.sh"], cwd=source_data, check=True)

    tokenizer_path = snapshot_download(
        repo_id=args.tokenizer,
        revision=args.tokenizer_revision,
        cache_dir=args.cache_dir,
        allow_patterns=("*.json", "*.model", "*.txt", "tokenizer.*"),
    )
    output = Path(args.output_dir).resolve()
    for length in args.lengths:
        length_dir = output / str(length)
        for task in TASKS:
            command = [
                args.python,
                str(source / "scripts/data/prepare.py"),
                "--save_dir",
                str(length_dir),
                "--benchmark",
                "synthetic",
                "--task",
                task,
                "--tokenizer_path",
                tokenizer_path,
                "--tokenizer_type",
                "hf",
                "--max_seq_length",
                str(length),
                "--model_template_type",
                "base",
                "--num_samples",
                str(args.samples),
                "--random_seed",
                str(args.seed),
            ]
            subprocess.run(command, cwd=source / "scripts/data", check=True)
    expected_files = {
        output / str(length) / task / "validation.jsonl"
        for length in args.lengths
        for task in TASKS
    }
    failures = {
        str(path): len(_jsonl(path)) if path.is_file() else 0
        for path in expected_files
        if not path.is_file() or len(_jsonl(path)) != args.samples
    }
    if failures:
        raise RuntimeError(f"RULER preparation produced incomplete datasets: {failures}")
    manifest: dict[str, Any] = {
        "ruler_url": RULER_URL,
        "ruler_commit": RULER_COMMIT,
        "tokenizer": args.tokenizer,
        "tokenizer_revision": args.tokenizer_revision,
        "seed": args.seed,
        "samples": args.samples,
        "lengths": args.lengths,
        "model_template_type": "base",
        "evaluation_prompt_wrapper": "none",
        "files": {},
        "source_files": {},
    }
    for path in sorted(output.glob("*/*/validation.jsonl")):
        examples = paired_examples(_jsonl(path))
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples))
        manifest["files"][str(path.relative_to(output))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    for path in (
        source_data / "PaulGrahamEssays.json",
        source_data / "squad.json",
        source_data / "hotpotqa.json",
    ):
        manifest["source_files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    scorer = source / "scripts/eval/synthetic/constants.py"
    manifest["protocol"] = RULER_PROMPT_PROTOCOL
    manifest["scorer"] = {"path": str(scorer), "sha256": hashlib.sha256(scorer.read_bytes()).hexdigest()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _load_model(
    model_path: str, model_type: str, revision: str | None, cache_dir: str, device: str
):
    from argparse import Namespace

    from aftermath_kv.evaluation.evaluate import load_model

    return load_model(
        Namespace(
            model_path=model_path,
            model_type=model_type,
            revision=revision,
            cache_dir=cache_dir,
            device=device,
            multigpu=False,
            devices="",
        )
    )


def _prompt(tokenizer: Any, text: str) -> str:
    """Use the raw base-template prompt, matching RULER's Hugging Face wrapper."""
    return text


def _example_prompt(example: dict[str, Any]) -> str:
    """Match RULER's prediction runner: input followed by its answer prefix."""
    return str(example["input"]) + str(example.get("answer_prefix", ""))


def chunked_greedy_generate(
    model: Any,
    tokenizer: Any,
    text: str,
    device: Any,
    *,
    chunk_size: int,
    max_new_tokens: int,
    context_length: int,
) -> tuple[str, int, float]:
    import torch

    encoded = tokenizer(_prompt(tokenizer, text), return_tensors="pt", add_special_tokens=False)
    input_ids = encoded.input_ids
    if input_ids.shape[1] + max_new_tokens > context_length:
        raise ValueError(
            f"Prompt has {input_ids.shape[1]} tokens plus {max_new_tokens} output tokens, "
            f"exceeding context length {context_length}"
        )
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    past = None
    output = None
    started = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, input_ids.shape[1], chunk_size):
            chunk = input_ids[:, offset : offset + chunk_size]
            output = model(
                input_ids=chunk,
                attention_mask=attention_mask[:, : offset + chunk.shape[1]],
                past_key_values=past,
                use_cache=True,
            )
            past = output.past_key_values
        assert output is not None
        generated: list[int] = []
        token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        eos_ids = {tokenizer.eos_token_id}
        for _ in range(max_new_tokens):
            value = int(token.item())
            if value in eos_ids:
                break
            generated.append(value)
            attention_mask = torch.cat((attention_mask, torch.ones_like(token)), dim=1)
            output = model(
                input_ids=token, attention_mask=attention_mask, past_key_values=past, use_cache=True
            )
            past = output.past_key_values
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
    return (
        tokenizer.decode(generated, skip_special_tokens=True),
        input_ids.shape[1],
        time.monotonic() - started,
    )


def evaluate(args: argparse.Namespace) -> None:
    import torch

    manifest = json.loads((Path(args.data_dir) / "manifest.json").read_text())
    if manifest.get("protocol") != RULER_PROMPT_PROTOCOL:
        raise ValueError("Prepare a new paired-v3 cohort; do not reuse pilot predictions")
    scorer_path = Path(manifest["scorer"]["path"])
    if hashlib.sha256(scorer_path.read_bytes()).hexdigest() != manifest["scorer"]["sha256"]:
        raise ValueError("Official scorer changed")
    spec = importlib.util.spec_from_file_location("ruler_official_scorer", scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    model, tokenizer, _, device = _load_model(
        args.model_path, args.model_type, args.revision, args.cache_dir, args.device
    )
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    rows = _jsonl(destination / "predictions.jsonl")
    completed = {(int(row["length"]), row["task"], int(row["index"])) for row in rows}
    if len(completed) != len(rows):
        raise ValueError("Duplicate saved RULER predictions")
    previous = {(int(row["length"]), row["task"], int(row["index"])): row for row in rows}
    with (destination / "predictions.jsonl").open("a", buffering=1) as handle:
        for length in args.lengths:
            for task in args.tasks:
                data = _jsonl(Path(args.data_dir) / str(length) / task / "validation.jsonl")
                relative = f"{length}/{task}/validation.jsonl"
                if hashlib.sha256((Path(args.data_dir) / relative).read_bytes()).hexdigest() != manifest["files"][relative]:
                    raise ValueError("RULER cohort content changed")
                if [row["index"] for row in data] != list(range(args.samples)):
                    raise ValueError("Expected unique paired row ordinals")
                if len(data) != args.samples:
                    raise ValueError(
                        f"Expected {args.samples} rows for {task}/{length}, found {len(data)}"
                    )
                for example in data:
                    key = (length, task, int(example["index"]))
                    if key in completed:
                        saved = previous[key]
                        if (saved.get("example_sha256") != example_hash(example)
                                or saved["references"] != example["outputs"]
                                or saved.get("prompt_protocol") != RULER_PROMPT_PROTOCOL):
                            raise ValueError("Saved prediction belongs to a different RULER cohort")
                        continue
                    prediction, prompt_tokens, seconds = chunked_greedy_generate(
                        model,
                        tokenizer,
                        _example_prompt(example),
                        device,
                        chunk_size=args.chunk_size,
                        max_new_tokens=MAX_NEW_TOKENS[task],
                        context_length=length,
                    )
                    row = {
                        "length": length,
                        "task": task,
                        "category": CATEGORIES[task],
                        "prompt_protocol": RULER_PROMPT_PROTOCOL,
                        "index": int(example["index"]),
                        "example_sha256": example_hash(example),
                        "prediction": prediction,
                        "references": example["outputs"],
                        "score": score_prediction(
                            prediction, example["outputs"], any_reference=task in {"qa_1", "qa_2"}
                        ),
                        "prompt_tokens": prompt_tokens,
                        "seconds": seconds,
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    completed.add(key)
    expected = len(args.lengths) * len(args.tasks) * args.samples
    rows = _jsonl(destination / "predictions.jsonl")
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete RULER evaluation: {len(rows)}/{expected}")
    fields = (
        "length",
        "task",
        "category",
        "samples",
        "score",
        "mean_prompt_tokens",
        "total_seconds",
        "peak_gpu_memory_gib",
    )
    with (destination / "task_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for length in args.lengths:
            for task in args.tasks:
                selected = [row for row in rows if row["length"] == length and row["task"] == task]
                writer.writerow(
                    {
                        "length": length,
                        "task": task,
                        "category": CATEGORIES[task],
                        "samples": len(selected),
                        "score": official_task_score(selected, task, scorer),
                        "mean_prompt_tokens": sum(x["prompt_tokens"] for x in selected)
                        / len(selected),
                        "total_seconds": sum(x["seconds"] for x in selected),
                        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30
                        if torch.cuda.is_available()
                        else 0,
                    }
                )
    (destination / "COMPLETE").touch()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare or evaluate RULER v1")
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--source-dir", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--tokenizer", required=True)
    prepare.add_argument("--tokenizer-revision", required=True)
    prepare.add_argument("--cache-dir", required=True)
    prepare.add_argument("--python", default="python")
    prepare.add_argument("--samples", type=int, default=50)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    evaluate_parser = sub.add_parser("evaluate")
    for name in ("model-path", "model-type", "cache-dir", "data-dir", "output-dir"):
        evaluate_parser.add_argument(f"--{name}", required=True)
    evaluate_parser.add_argument("--revision")
    evaluate_parser.add_argument("--device", default="0")
    evaluate_parser.add_argument("--samples", type=int, default=50)
    evaluate_parser.add_argument("--chunk-size", type=int, default=512)
    evaluate_parser.add_argument(
        "--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768]
    )
    evaluate_parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    (prepare_data if args.action == "prepare" else evaluate)(args)


if __name__ == "__main__":
    main()
