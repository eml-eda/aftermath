#!/usr/bin/env python3
# filepath: plots/plot_results.py
"""Visualization script for KV Cache Compression results."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from aftermath_kv.reporting.utils import set_style

colors = set_style()

TASKS = { 
    "hellaswag": ("HellaSwag", "acc"), "piqa": ("PIQA", "acc"), "mmlu": ("MMLU", "acc"), 
    "wikitext2": ("WikiText-2", "ppl"), "c4": ("C4", "ppl"),
}

STYLES = {
    "baseline": {"color": colors['palette'][4], "marker": "s", "label": "Baseline", "ls": "--"},
    "eigen": {"color": colors['palette'][3], "marker": "o", "label": "EigenAttention", "ls": "-"},
    "learned_qr": {"color": colors['palette'][1], "marker": "^", "label": "LearnedQR", "ls": "-"},
    "palu": {"color": colors["palette"][0], "marker": "P", "label": "Palu", "ls": "-"},
    "eigen_uniform": {"color": colors['palette'][5], "marker": "v", "label": "EigenAttention\n(uniform)", "ls": "-"},
    "learned_qr_uniform": {"color": colors['palette'][2], "marker": "D", "label": "LearnedQR\n(uniform)", "ls": "-"},
}

UNIFORM_RANKS = [512, 608, 712, 816, 920]


def _extract_result_key(parts, method, ratio):
    if method == "baseline":
        return "baseline"

    for prefix in ("budget_", "target_kv_ratio_"):
        match = next((p for p in parts if p.startswith(prefix)), None)
        if match:
            return float(match.replace(prefix, ""))

    rank_folder = next((p for p in parts if p.startswith("uniform_rank_")), None)
    if rank_folder:
        return int(rank_folder.replace("uniform_rank_", ""))

    return ratio


def load_method_results(base: Path, method: str) -> dict:
    """Load result JSON files from a concrete method folder."""
    results = defaultdict(dict)

    files = [base] if base.is_file() else list(base.rglob("results_*.json"))
    for f in files:
        try:
            if method in {"eigen", "learned_qr"} and any(part.startswith("uniform_rank_") for part in f.parts):
                continue

            with open(f) as handle:
                data = json.load(handle)

            ratio = data.get("compression", {}).get("ratio", 1.0)
            budget = _extract_result_key(f.parts, method, ratio)
            kv_pct = 100.0 if method == "baseline" else ratio * 100

            # New combined-output format from eval/evaluate.py
            for task, val in data.get("ppl", {}).items():
                results[task][budget] = {"val": val, "ppl": True, "kv": kv_pct}

            for task, task_metrics in data.get("lm_eval", {}).items():
                val = task_metrics.get("acc,none", task_metrics.get("acc_norm,none"))
                if val is None:
                    continue
                results[task][budget] = {"val": val, "ppl": False, "kv": kv_pct}

            # Backward compatibility for older single-task result files
            if "ppl" in data or "lm_eval" in data:
                continue

            task = f.stem.replace("results_", "")
            is_ppl = "wikitext" in task.lower() or "c4" in task.lower()
            val = None

            task_key = next((k for k in data.get("results", {}) if task in k.lower()), None)
            if not task_key and len(data.get("results", {})) == 1:
                task_key = list(data["results"].keys())[0]
            if task_key:
                tr = data["results"][task_key]
                val = tr.get("word_perplexity,none", tr.get("acc,none", tr.get("acc_norm,none")))

            if val is None:
                continue

            results[task][budget] = {"val": val, "ppl": is_ppl, "kv": kv_pct}
        except Exception as e:
            print(f"Error: {f}: {e}")

    return dict(results)


def merge_results(all_results: dict, method: str, results: dict):
    if not results:
        return
    all_results.setdefault(method, {})
    for task, values in results.items():
        all_results[method].setdefault(task, {}).update(values)


def load_uniform_results(base_dir: str, method: str) -> dict:
    merged = {}
    for rank in UNIFORM_RANKS:
        rank_dir = Path(base_dir) / f"uniform_rank_{rank}"
        if not rank_dir.exists():
            continue
        merge_results(merged, method, load_method_results(rank_dir, method))
    return merged.get(method, {})


def load_results(baseline_dir: str, eigen_dir: str, learned_qr_dir: str, palu_dir: str, include_uniform: bool = False) -> dict:
    """Load explicitly provided baseline, EigenAttention, and LearnedQR results."""
    all_results = {}
    for method, folder in [
        ("baseline", baseline_dir),
        ("eigen", eigen_dir),
        ("learned_qr", learned_qr_dir),
        ("palu", palu_dir),
    ]:
        results = load_method_results(Path(folder), method)
        if results:
            all_results[method] = results
    if include_uniform:
        merge_results(all_results, "eigen_uniform", load_uniform_results(eigen_dir, "eigen_uniform"))
        merge_results(all_results, "learned_qr_uniform", load_uniform_results(learned_qr_dir, "learned_qr_uniform"))
    return all_results


def filter_results(
    all_results: dict,
    excluded_tasks: set[str],
    excluded_levels: set[float],
) -> dict:
    """Filter tasks and compressed-model points without altering source artifacts."""
    filtered = {}
    for method, tasks in all_results.items():
        filtered_tasks = {}
        for task, points in tasks.items():
            if task in excluded_tasks:
                continue
            kept = {
                key: value
                for key, value in points.items()
                if method == "baseline"
                or not isinstance(key, float)
                or key not in excluded_levels
            }
            if kept:
                filtered_tasks[task] = kept
        if filtered_tasks:
            filtered[method] = filtered_tasks
    return filtered


def get_baseline_values(all_results: dict) -> dict:
    """Extract baseline values for each task."""
    baselines = {}
    if "baseline" in all_results:
        for task, budgets in all_results["baseline"].items():
            for data in budgets.values():
                baselines[task] = data["val"]
                break
    return baselines
def plot_results(all_results: dict, output_dir: str):
    """Create all aftermath_kv.reporting."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    baselines = get_baseline_values(all_results)
    
    available = set(t for r in all_results.values() for t in r)
    acc_tasks = [t for t in TASKS if t in available and TASKS[t][1] == "acc"]
    ppl_tasks = [t for t in TASKS if t in available and TASKS[t][1] == "ppl"]
    
    # Plot accuracy tasks grid (single row)
    if acc_tasks:
        n = len(acc_tasks)
        fig, axes = plt.subplots(1, n, figsize=(10, 3.5), squeeze=False)
        # fig, axes = plt.subplots(1, n, figsize=(5, 3.5), squeeze=False)
        
        for idx, task in enumerate(acc_tasks):
            ax = axes.flat[idx]
            
            # Always plot baseline horizontal line if available
            if task in baselines:
                s = STYLES["baseline"]
                baseline_acc = baselines[task] * 100
                ax.axhline(baseline_acc, color=s["color"], ls=s["ls"], lw=2, label=s["label"], alpha=0.8)
                ax.scatter([100], [baseline_acc], color=s["color"], marker=s["marker"], s=100, zorder=5, alpha=0.9)
            
            # Plot other methods
            for method in ["eigen", "learned_qr", "palu", "eigen_uniform", "learned_qr_uniform"]:
                if method not in all_results or task not in all_results[method]:
                    continue
                s = STYLES[method]
                pts = [(d["kv"], d["val"]*100) for d in all_results[method][task].values() if not d["ppl"]]
                if not pts:
                    continue
                pts.sort()
                kv, acc = zip(*pts, strict=False)
                ax.plot(kv, acc, color=s["color"], ls=s["ls"], lw=2, label=s["label"], marker=s["marker"], markersize=8, alpha=0.9)
                ax.scatter(kv, acc, color=s["color"], marker=s["marker"], s=100, zorder=5, alpha=0.9)
            
            ax.set_xlabel("KV Cache (%)", fontsize=13, labelpad=10)
            
            # Only set y-label on the first subplot
            if idx == 0:
                ax.set_ylabel("Accuracy (%)", fontsize=13, labelpad=10)
                ax.legend(fontsize=8, loc='lower right', frameon=False, 
                         fancybox=False, shadow=False)
            
            ax.set_title(TASKS.get(task, (task,))[0], fontsize=14, fontweight='bold', pad=15)
            ax.set_xlim(45, 105)
            ax.tick_params(labelsize=12)
            ax.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1)
            ax.spines['bottom'].set_linewidth(1)
        
        for i in range(n, len(axes.flat)):
            axes.flat[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/accuracy_tasks.png", dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(f"{output_dir}/accuracy_tasks.pdf", dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    # Plot perplexity tasks grid (similar to accuracy)
    if ppl_tasks:
        n = len(ppl_tasks)
        fig, axes = plt.subplots(1, n, figsize=(8,3.5), squeeze=False)
        
        for idx, task in enumerate(ppl_tasks):
            ax = axes.flat[idx]
            
            # Plot baseline horizontal line if available
            if task in baselines:
                s = STYLES["baseline"]
                ax.axhline(baselines[task], color=s["color"], ls=s["ls"], lw=2, label=s["label"], alpha=0.8)
                ax.scatter([100], [baselines[task]], color=s["color"], marker=s["marker"], s=100, zorder=5, alpha=0.9)
            
            # Plot other methods
            for method in ["eigen", "learned_qr", "palu", "eigen_uniform", "learned_qr_uniform"]:
                if method not in all_results or task not in all_results[method]:
                    continue
                s = STYLES[method]
                pts = [(d["kv"], d["val"]) for d in all_results[method][task].values() if d["ppl"]]
                if not pts:
                    continue
                pts.sort()
                kv, ppl = zip(*pts, strict=False)
                ax.plot(kv, ppl, color=s["color"], ls=s["ls"], lw=2, label=s["label"], marker=s["marker"], markersize=8, alpha=0.9)
                ax.scatter(kv, ppl, color=s["color"], marker=s["marker"], s=100, zorder=5, alpha=0.9)
            
            ax.set_xlabel("KV Cache (%)", fontsize=13, labelpad=10)
            
            # Only set y-label on the first subplot
            if idx == 0:
                ax.set_ylabel("Perplexity (↓)", fontsize=13, labelpad=10)
                ax.legend(fontsize=11, loc='upper right', frameon=False, 
                         fancybox=False, shadow=False)
            
            ax.set_title(TASKS.get(task, (task,))[0], fontsize=14, fontweight='bold', pad=15)
            ax.set_xlim(45, 105)
            ax.tick_params(labelsize=12)
            ax.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1)
            ax.spines['bottom'].set_linewidth(1)
        
        for i in range(n, len(axes.flat)):
            axes.flat[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/perplexity_tasks.png", dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(f"{output_dir}/perplexity_tasks.pdf", dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    print(f"Plots saved to {output_dir}/")

def save_summary_csv(all_results: dict, output_path: str):
    """Save results summary as CSV."""
    all_tasks = sorted(set(t for r in all_results.values() for t in r))
    
    rows = []
    for method in ["baseline", "eigen", "learned_qr", "palu", "eigen_uniform", "learned_qr_uniform"]:
        if method not in all_results:
            continue
        
        budgets = set()
        for task_data in all_results[method].values():
            budgets.update(task_data.keys())
        
        for budget in sorted(budgets, key=lambda x: 0 if x == "baseline" else x):
            if budget == "baseline":
                budget_str = "N/A"
            elif isinstance(budget, int):
                budget_str = str(budget)
            elif isinstance(budget, float):
                budget_str = f"{budget:.3f}"
            else:
                budget_str = str(budget)

            row = {"method": method, "budget": budget_str, "kv_cache_pct": None}
            
            for task in all_tasks:
                if task in all_results[method] and budget in all_results[method][task]:
                    data = all_results[method][task][budget]
                    row["kv_cache_pct"] = f"{data['kv']:.1f}"
                    row[task] = f"{data['val']:.2f}" if data["ppl"] else f"{data['val']*100:.2f}"
                else:
                    row[task] = "N/A"
            rows.append(row)
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["method", "budget", "kv_cache_pct"] + all_tasks)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary saved to {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline_dir", required=True, help="Baseline result file or directory")
    p.add_argument("--eigen_dir", required=True, help="EigenAttention result directory")
    p.add_argument("--learned_qr_dir", required=True, help="LearnedQR result directory")
    p.add_argument("--palu_dir", required=True, help="Palu result directory")
    p.add_argument("--uniform", action="store_true", help="Also plot uniform-rank 512/608/712/816/920 results")
    p.add_argument("--exclude_tasks", default="", help="Comma-separated task IDs to omit")
    p.add_argument("--exclude_levels", default="", help="Comma-separated nominal compression levels to omit")
    p.add_argument("--output_dir", default="images")
    args = p.parse_args()
    
    results = load_results(
        args.baseline_dir, args.eigen_dir, args.learned_qr_dir, args.palu_dir,
        include_uniform=args.uniform,
    )
    excluded_tasks = {task.strip() for task in args.exclude_tasks.split(",") if task.strip()}
    excluded_levels = {float(level) for level in args.exclude_levels.split(",") if level.strip()}
    results = filter_results(results, excluded_tasks, excluded_levels)
    if results:
        plot_results(results, args.output_dir)
        save_summary_csv(results, f"{args.output_dir}/results_summary.csv")
    else:
        print("No results found!")


if __name__ == "__main__":
    main()
