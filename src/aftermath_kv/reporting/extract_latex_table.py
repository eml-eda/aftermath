#!/usr/bin/env python3
"""Generate a LaTeX table from per-task evaluation result folders."""

import argparse
import json
import re
from pathlib import Path

TASKS = ("wikitext2", "c4", "hellaswag", "piqa", "mmlu")
TASK_HEADERS = {
    "wikitext2": "WikiText",
    "c4": "C4",
    "hellaswag": "HellaSwag",
    "piqa": "PIQA",
    "mmlu": "MMLU",
}


def task_aliases(task: str) -> list[str]:
    aliases = [task]
    if task == "wikitext2":
        aliases.append("wikitext")
    if task == "wikitext":
        aliases.append("wikitext2")
    return aliases


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def find_task_json(row_dir: Path, task: str) -> Path | None:
    for alias in task_aliases(task):
        path = row_dir / f"results_{alias}.json"
        if path.exists():
            return path
    return next(iter(sorted(row_dir.glob(f"results_*{task}*.json"))), None)


def extract_metric(data: dict, task: str) -> float | None:
    for alias in task_aliases(task):
        if alias in data.get("ppl", {}):
            return float(data["ppl"][alias])

    for block_name in ("lm_eval", "results"):
        block = data.get(block_name, {})
        for alias in task_aliases(task):
            task_key = next((key for key in block if alias.lower() in key.lower()), None)
            if task_key is None:
                continue
            metrics = block[task_key]
            value = metrics.get("acc,none", metrics.get("acc_norm,none"))
            if value is not None:
                return float(value)

    return None


def extract_ratio(data: dict) -> float | None:
    ratio = data.get("compression", {}).get("ratio")
    return float(ratio) if ratio is not None else None


def load_row(row_dir: Path, tasks: tuple[str, ...] = TASKS) -> dict:
    metrics = {}
    ratio = None

    for task in tasks:
        path = find_task_json(row_dir, task)
        if path is None:
            metrics[task] = None
            continue

        data = load_json(path)
        metrics[task] = extract_metric(data, task)
        if ratio is None:
            ratio = extract_ratio(data)

    return {"ratio": ratio, "metrics": metrics}


def target_value(row_dir: Path) -> float:
    match = re.search(r"target_kv_ratio_([0-9.]+)$", row_dir.name)
    if match is None:
        raise ValueError(f"Cannot parse target ratio from {row_dir.name}")
    return float(match.group(1))


def fmt(value: float | None, digits: int) -> str:
    if value is None:
        return "--"
    return f"{value:.{digits}f}"


def make_table(args, rows: list[tuple[float | None, dict]], baseline: dict | None) -> str:
    method = args.method
    model = args.model_name

    lines = [
        r"\begin{table*}[!htbp]",
        r"\small",
        r"\centering",
        r"\caption{",
        (
            rf"End-to-end performance of {method} on {model} as a function of the target "
            rf"KV-cache ratio $\rho$. The table reports both the requested target ratio "
            rf"and the actual relative KV-cache size induced by the selected ranks."
        ),
        r"}",
        rf"\label{{{args.label}}}",
        rf"\resizebox{{{args.resizebox}\textwidth}}{{!}}{{%",
        r"\begin{tabular}{l c c cc ccc}",
        r"\toprule",
        (
            r"\multirow{2}{*}{Method} & \multirow{2}{*}{$\rho$} "
            r"& \multirow{2}{*}{KV cache (rel.) $\downarrow$} "
            r"& \multicolumn{2}{c}{Perplexity $\downarrow$} "
            r"& \multicolumn{3}{c}{Zero-shot Acc. $\uparrow$} \\"
        ),
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"& & & WikiText & C4 & HellaSwag & PIQA & MMLU \\",
        r"\midrule",
    ]

    if baseline is not None:
        metrics = baseline["metrics"]
        lines.append(
            "FP16 (no compression) & -- & "
            f"{fmt(baseline['ratio'], 2)} & "
            f"{fmt(metrics['wikitext2'], args.ppl_digits)} & "
            f"{fmt(metrics['c4'], args.ppl_digits)} & "
            f"{fmt(metrics['hellaswag'], args.acc_digits)} & "
            f"{fmt(metrics['piqa'], args.acc_digits)} & "
            f"{fmt(metrics['mmlu'], args.acc_digits)} \\\\"
        )
        lines.append(r"\midrule")

    for idx, (target, row) in enumerate(rows):
        metrics = row["metrics"]
        method_cell = method if idx == len(rows) // 2 else ""
        lines.append(
            f"{method_cell} & {fmt(target, 2)} & {fmt(row['ratio'], 2)} & "
            f"{fmt(metrics['wikitext2'], args.ppl_digits)} & "
            f"{fmt(metrics['c4'], args.ppl_digits)} & "
            f"{fmt(metrics['hellaswag'], args.acc_digits)} & "
            f"{fmt(metrics['piqa'], args.acc_digits)} & "
            f"{fmt(metrics['mmlu'], args.acc_digits)} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Extract a LaTeX table from evaluation result folders")
    parser.add_argument("--results_dir", type=str, required=True, help="Folder containing target_kv_ratio_* result dirs")
    parser.add_argument("--baseline_dir", type=str, default="", help="Optional baseline result folder")
    parser.add_argument("--method", type=str, default=r"\methodname")
    parser.add_argument("--model_name", type=str, default="Llama-3-8B")
    parser.add_argument("--label", type=str, default="tab:main_results")
    parser.add_argument("--resizebox", type=float, default=0.8)
    parser.add_argument("--ppl_digits", type=int, default=2)
    parser.add_argument("--acc_digits", type=int, default=2)
    parser.add_argument("--output", type=str, default="", help="Optional .tex output path")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"--results_dir does not exist: {results_dir}")

    baseline_dir = Path(args.baseline_dir) if args.baseline_dir else results_dir.parent / "baseline"
    baseline = load_row(baseline_dir) if baseline_dir.exists() else None

    target_dirs = sorted(
        (path for path in results_dir.glob("target_kv_ratio_*") if path.is_dir()),
        key=target_value,
    )
    if not target_dirs:
        raise FileNotFoundError(f"No target_kv_ratio_* directories found in {results_dir}")

    rows = [(target_value(path), load_row(path)) for path in target_dirs]
    rows.sort(key=lambda item: item[1]["ratio"] if item[1]["ratio"] is not None else -1.0, reverse=True)
    table = make_table(args, rows, baseline)

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(table + "\n")
        print(f"Saved {output}")
    else:
        print(table)


if __name__ == "__main__":
    main()
