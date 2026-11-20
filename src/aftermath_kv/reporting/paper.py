"""Explicit-input tables/figures; never select a result archive by directory priority."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.campaign.longbench import LONGBENCH_TASKS
from aftermath_kv.reporting.plot_method_overview import STYLES, plot_group
from aftermath_kv.reporting.utils import save_paper_figure, set_style

SHORT_TASKS = ("hellaswag", "mmlu", "piqa", "wikitext2", "c4")


def _csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _latex(path: Path, rows: list[dict], fields: list[str]) -> None:
    replacements = {"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#",
                    "$": r"\$", "{": r"\{", "}": r"\}", "\\": r"\textbackslash{}"}
    def cell(value):
        if value is None:
            return "--"
        if isinstance(value, float):
            return f"{value:.4f}"
        return "".join(replacements.get(c, c) for c in str(value))
    lines = [r"\begin{tabular}{" + "l" * len(fields) + "}", r"\hline",
             " & ".join(map(cell, fields)) + r" \\", r"\hline"]
    lines.extend(" & ".join(cell(row.get(field)) for field in fields) + r" \\" for row in rows)
    lines += [r"\hline", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def short_report(roots: list[Path], output: Path) -> dict:
    indexed, sources, protocols = {}, {}, set()
    pattern = re.compile(r"(?P<model>.+)-seed_(?P<seed>\d+)-(?P<method>.+)")
    for root in roots:
        for file in sorted((root / "experiments").glob("*/**/results_*.json")):
            if file.name.endswith(".meta.json"):
                continue
            experiment = file.relative_to(root / "experiments").parts[0]
            match = pattern.fullmatch(experiment)
            if match is None:
                continue
            payload = json.loads(file.read_text())
            task = file.stem.removeprefix("results_")
            if task not in SHORT_TASKS:
                continue
            value = payload.get("ppl", {}).get(task) if task in {"wikitext2", "c4"} else payload.get("lm_eval", {}).get(task, {}).get("acc,none")
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"Missing/non-finite metric: {file}")
            evaluation = payload.get("evaluation", {})
            if evaluation.get("limit") is not None:
                raise ValueError(f"Limited test run is not a full paper result: {file}")
            protocols.add(tuple(evaluation.get(k) for k in ("dtype", "max_length", "num_fewshot", "ppl_inputs_sha256")))
            method = match["method"]
            ratio = 1.0 if method == "baseline" else float(file.parent.name.removeprefix("target_kv_ratio_"))
            key = match["model"], method, int(match["seed"]), ratio
            row = indexed.setdefault(key, {"model": key[0], "method": method, "seed": key[2],
                "requested_ratio": ratio, "achieved_ratio": float(payload["compression"]["ratio"])})
            if task in row:
                raise ValueError(f"Duplicate result for {key}/{task}; supply one cohort only")
            achieved = float(payload["compression"]["ratio"])
            if not math.isclose(achieved, row["achieved_ratio"], abs_tol=1e-12):
                raise ValueError(f"Inconsistent cache ratio across tasks for {key}")
            row[task] = float(value)
            sources[str(file)] = sha256_file(file)
    if not indexed:
        raise ValueError("No release short-run results found; use plot_method_overview for legacy CSVs")
    if len({key[0] for key in indexed}) != 1 or len(protocols) > 1:
        raise ValueError("Mixed models or evaluation protocols: report each cohort separately")
    complete = [row for row in indexed.values() if all(task in row for task in SHORT_TASKS)]
    partial = [{"key": list(key), "missing": [t for t in SHORT_TASKS if t not in row]}
               for key, row in indexed.items() if not all(t in row for t in SHORT_TASKS)]
    output.mkdir(parents=True, exist_ok=True)
    fields = ["model", "method", "seed", "requested_ratio", "achieved_ratio", *SHORT_TASKS]
    _csv(output / "method_overview.csv", complete, fields)
    display = [{**row, "method": STYLES.get(row["method"], {}).get("label", row["method"]),
                **{task: 100 * row[task] for task in SHORT_TASKS[:3]}} for row in complete]
    _latex(output / "short_table.tex", display, fields)
    if complete:
        plot_group(complete, SHORT_TASKS[:3], output, "accuracy_tasks", accuracy=True)
        plot_group(complete, SHORT_TASKS[3:], output, "perplexity_tasks", accuracy=False)
    metadata = {"complete_rows": len(complete), "partial_rows": partial,
                "uncertainty": "sample standard deviation across seeds, not a confidence interval",
                "accuracy_csv_units": "fraction", "accuracy_latex_units": "percent",
                "sources": sources}
    (output / "coverage.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def longbench_report(roots: list[Path], output: Path, model: str) -> dict:
    if not model:
        raise ValueError("Specify --model; LongBench legacy reports do not reliably identify their base model")
    indexed, sources, protocols = {}, {}, set()
    for root in roots:
        for path in sorted((root / "reports").glob("*/*/results_longbench_*.json")):
            payload = json.loads(path.read_text())
            evaluation = payload.get("evaluation", {})
            if evaluation.get("limit") is not None:
                raise ValueError(f"Limited evaluation is not a full LongBench result: {path}")
            protocols.add(tuple(evaluation.get(k) for k in (
                "dtype", "max_length", "num_fewshot", "longbench_protocol", "truncation",
                "chat_template", "qwen_thinking",
            )))
            method = path.parents[1].name
            ratio = float(payload.get("compression", {}).get("ratio", 1.0 if method == "baseline" else float("nan")))
            if not math.isfinite(ratio) or not 0 < ratio <= 1:
                raise ValueError(f"Missing/invalid achieved cache ratio: {path}")
            for task, values in payload.get("lm_eval", {}).items():
                if task not in LONGBENCH_TASKS:
                    continue
                score = values.get("score,none")
                if score is None or not math.isfinite(float(score)) or not 0 <= float(score) <= 1:
                    raise ValueError(f"Invalid LongBench score: {path}")
                key = method, ratio, task
                if key in indexed:
                    raise ValueError(f"Duplicate LongBench result: {key}")
                indexed[key] = {"model": model, "method": method, "achieved_ratio": ratio,
                                "task": task, "score": 100 * float(score)}
            sources[str(path)] = sha256_file(path)
    if not indexed:
        raise ValueError("No LongBench result files found")
    if len(protocols) > 1:
        raise ValueError("Mixed precision/context protocols; report separate cohorts")
    grouped = defaultdict(list)
    for (method, ratio, _), row in indexed.items():
        grouped[(method, ratio)].append(row)
    summary = [{"model": model, "method": method, "achieved_ratio": ratio,
                "tasks_complete": len(rows), "tasks_expected": len(LONGBENCH_TASKS),
                "macro_score": mean(r["score"] for r in rows) if len(rows) == len(LONGBENCH_TASKS) else None}
               for (method, ratio), rows in sorted(grouped.items())]
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / "longbench_tasks.csv", list(indexed.values()), list(next(iter(indexed.values()))))
    _csv(output / "longbench_summary.csv", summary, list(summary[0]))
    display = [{**row, "method": STYLES.get(row["method"], {}).get("label", row["method"])}
               for row in summary]
    _latex(output / "longbench_table.tex", display, list(summary[0]))
    complete = [r for r in summary if r["macro_score"] is not None]
    if complete:
        import matplotlib.pyplot as plt
        set_style()
        fig, axis = plt.subplots(figsize=(6.5, 2.7))
        for method in sorted({r["method"] for r in complete}):
            rows = sorted((r for r in complete if r["method"] == method), key=lambda r: r["achieved_ratio"])
            style = STYLES.get(method, {"label": method, "color": "#555555", "marker": "o", "ls": "-"})
            if method == "baseline":
                axis.axhline(rows[0]["macro_score"], color=style["color"], ls="--", label=style["label"])
            else:
                axis.plot([100 * r["achieved_ratio"] for r in rows], [r["macro_score"] for r in rows],
                          label=style["label"], color=style["color"], marker=style["marker"])
        axis.set(xlabel="Retained KV-cache (%)", ylabel="LongBench macro score (0–100)")
        axis.legend()
        save_paper_figure(fig, output / "longbench.png")
        plt.close(fig)
    metadata = {"model": model, "sources": sources,
                "complete": len(complete) == len(summary), "groups": summary,
                "aggregation": "macro mean only with all 21 distinct tasks"}
    (output / "coverage.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("short", "longbench"))
    parser.add_argument("--root", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="Required for legacy LongBench result roots")
    args = parser.parse_args(argv)
    result = (short_report(args.root, args.output) if args.kind == "short" else
              longbench_report(args.root, args.output, args.model))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
