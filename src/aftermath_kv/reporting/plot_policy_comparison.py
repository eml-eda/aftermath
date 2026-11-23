#!/usr/bin/env python3
"""Visualize LearnedQR uniform vs progressive_target rank policies."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

try:
    from aftermath_kv.reporting.utils import set_style
except ImportError:
    from aftermath_kv.utils import set_style

TASK_TITLES = {
    "wikitext": "WikiText",
    "wikitext2": "WikiText",
    "piqa": "PIQA",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
    "c4": "C4",
}

TASK_FLAGS = ("wikitext2", "c4", "piqa", "hellaswag", "mmlu")


def load_compression_ratio(model_path: str) -> float:
    """Load compression ratio from saved learned_qr config."""
    config_path = Path(model_path) / 'learned_qr_config.pt'
    if not config_path.exists():
        return None
    
    learned_qr_config = torch.load(config_path, map_location='cpu')
    
    # Assume Llama-3-8B: 8 kv heads, head_dim=128, 32 layers
    # Full rank per layer = 8 * 128 = 1024 for K and V each
    full_rank_per_layer = 1024 * 2  # K + V
    num_layers = len(learned_qr_config)
    max_total = full_rank_per_layer * num_layers
    
    compressed_total = sum(rk + rv for rk, rv in learned_qr_config)
    return compressed_total / max_total


def load_metric(results_path: str, task_name: str) -> float:
    """Load metric (perplexity or accuracy) from evaluation results."""
    results_dir = Path(results_path)
    
    # Find results JSON file for the specific task
    for json_file in results_dir.rglob(f"results_{task_name}.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            
            # Extract metric based on task type
            for key, val in data.get("results", {}).items():
                if task_name.lower() in key.lower():
                    if task_name.lower() == "wikitext":
                        # Perplexity task
                        metric = val.get("word_perplexity,none")
                    else:
                        # Accuracy task (MMLU, etc.)
                        metric = val.get("acc,none") or val.get("acc_norm,none")
                    
                    if metric is not None:
                        return metric
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
    
    return None


def collect_results(results_dir: str, models_dir: str, task_name: str) -> dict:
    """Collect results for specified task organized by strategy."""
    results_dir = Path(results_dir)
    models_dir = Path(models_dir)
    
    all_results = {
        'weighted_budget': [],
        'pareto': [],
        'uniform': [],
        'baseline': []
    }
    
    # Add baseline (uncompressed model)
    baseline_path = results_dir / "baseline"
    if baseline_path.exists():
        metric = load_metric(str(baseline_path), task_name)
        if metric is not None:
            all_results['baseline'].append({
                'budget': 1.0,
                'compression_ratio': 1.0,  # 100% of original
                'metric': metric
            })
            print(f"  ✓ Baseline: ratio=1.000, {task_name}={metric:.3f}")
    
    # Budget-based strategies (weighted_budget and pareto)
    for strategy in ['weighted_budget', 'pareto']:
        print(f"Collecting {strategy} results for {task_name}...")
        
        for budget in [0.015, 0.030, 0.045, 0.060, 0.090, 0.100]:
            budget_str = f"{budget:.3f}"
            model_path = models_dir / f"{strategy}_{budget_str}"
            result_path = results_dir / strategy / f"budget_{budget_str}"
            
            if model_path.exists() and result_path.exists():
                ratio = load_compression_ratio(str(model_path))
                metric = load_metric(str(result_path), task_name)
                if ratio and metric is not None:
                    all_results[strategy].append({
                        'budget': budget,
                        'compression_ratio': ratio,
                        'metric': metric
                    })
                    print(f"  ✓ Budget {budget}: ratio={ratio:.3f}, {task_name}={metric:.3f}")
                else:
                    print(f"  ✗ Budget {budget}: Missing data")
            else:
                print(f"  ✗ Budget {budget}: Path not found")
    
    # Uniform strategy (rank-based naming)
    print(f"Collecting uniform results for {task_name}...")
    for rank in [512, 608, 712, 816, 920]:
        model_path = models_dir / f"uniform_rank_{rank}"
        result_path = results_dir / "uniform" / f"rank_{rank}"
        
        if model_path.exists() and result_path.exists():
            ratio = load_compression_ratio(str(model_path))
            metric = load_metric(str(result_path), task_name)
            if ratio and metric is not None:
                all_results['uniform'].append({
                    'rank': rank,
                    'compression_ratio': ratio,
                    'metric': metric
                })
                print(f"  ✓ Rank {rank}: ratio={ratio:.3f}, {task_name}={metric:.3f}")
            else:
                print(f"  ✗ Rank {rank}: Missing data")
        else:
            print(f"  ✗ Rank {rank}: Path not found")
    
    return all_results

def plot_comparison_combined(results_dict: dict, output_dir: str):
    """Generate combined comparison plots for multiple tasks side by side."""
    colors = set_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define styles for each strategy
    styles = {
        'weighted_budget': {'color': colors['palette'][0], 'marker': '^', 'label': 'Weighted Pareto'},
        'pareto': {'color': colors['palette'][3], 'marker': 'D', 'label': 'Pareto'},
        'uniform': {'color': colors['palette'][1], 'marker': 's', 'label': 'Uniform'},
        'baseline': {'color': colors['palette'][2], 'marker': 'o', 'label': 'Baseline'}
    }
    
    # Create figure with 2 subplots side by side - larger for readability
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    
    for idx, task_name in enumerate(["wikitext", "piqa"]):
        results = results_dict[task_name]
        ax = axes[idx]
        
        # Determine if this is a perplexity task (lower is better) or accuracy task (higher is better)
        is_perplexity = task_name.lower() in ['wikitext', 'c4']
        ylabel = 'Perplexity' if is_perplexity else 'Accuracy (%)'
        
        # Plot title for each subplot
        title = 'WikiText' if task_name == 'wikitext' else 'PIQA'
        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
        
        for strategy, data in results.items():
            if not data:
                continue
            
            ratios = [d['compression_ratio'] * 100 for d in data]
            metrics = [d['metric'] if is_perplexity else d['metric'] * 100 for d in data]
            
            style = styles[strategy]
            
            if strategy == 'baseline':
                # Plot baseline as a single point
                ax.scatter(ratios[0], metrics[0], 
                          marker=style['marker'], 
                          color=style['color'],
                          label=style['label'],
                          s=100,
                          alpha=0.9,
                          zorder=5)
            else:
                # Plot strategies as lines
                ax.plot(ratios, metrics, 
                        marker=style['marker'], 
                        color=style['color'],
                        label=style['label'],
                        linewidth=2,
                        markersize=8,
                        alpha=0.9)
        
        ax.set_xlabel('KV Cache (%)', fontsize=13, labelpad=10)
        ax.set_ylabel(ylabel, fontsize=13, labelpad=10)
        ax.tick_params(labelsize=12)
        
        # Minimal grid
        ax.grid(True, alpha=0.2, axis='y', linestyle='-', linewidth=0.5)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1)
        ax.spines['bottom'].set_linewidth(1)
        
        # Add legend only to the first subplot
        if idx == 0:
            ax.legend(fontsize=12, loc='upper right', frameon=False, 
                     fancybox=False, shadow=False)
    
    # Tight layout without extra space for legend
    plt.tight_layout()
    
    # Save with high quality
    plt.savefig(output_dir / 'policy_comparison_combined.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(output_dir / 'policy_comparison_combined.pdf', 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Combined plot saved to {output_dir}/policy_comparison_combined.png")

def print_summary(results: dict, task_name: str):
    """Print a summary of results."""
    is_perplexity = task_name.lower() in ['wikitext', 'c4']
    metric_name = 'Perplexity' if is_perplexity else 'Accuracy'
    
    print("\n" + "=" * 60)
    print(f"POLICY COMPARISON - {task_name.upper()}")
    print("=" * 60)
    
    print(f"\n{'Strategy':<20} {'Budget/Rank':<12} {'KV Cache %':<12} {metric_name}")
    print("-" * 65)
    
    # Print baseline first
    if 'baseline' in results and results['baseline']:
        d = results['baseline'][0]
        ratio = d['compression_ratio'] * 100
        metric = d['metric']
        print(f"{'baseline':<20} {'1.000':<12} {ratio:<12.1f} {metric:.3f}")
    
    # Print budget-based strategies
    for strategy in ['weighted_budget', 'pareto']:
        data = results.get(strategy, [])
        for d in sorted(data, key=lambda x: x['compression_ratio']):
            budget = d['budget']
            ratio = d['compression_ratio'] * 100
            metric = d['metric']
            print(f"{strategy:<20} {budget:<12.3f} {ratio:<12.1f} {metric:.3f}")
    
    # Print uniform strategy (rank-based)
    uniform_data = results.get('uniform', [])
    for d in sorted(uniform_data, key=lambda x: x['compression_ratio']):
        rank = d['rank']
        ratio = d['compression_ratio'] * 100
        metric = d['metric']
        print(f"{'uniform':<20} {rank:<12} {ratio:<12.1f} {metric:.3f}")
    
    print("=" * 65)

def _task_aliases(task: str) -> list[str]:
    aliases = [task]
    if task == "wikitext":
        aliases.append("wikitext2")
    if task == "wikitext2":
        aliases.append("wikitext")
    return aliases


def _is_ppl_task(task: str) -> bool:
    return "wikitext" in task.lower() or task.lower() == "c4"


def _task_title(task: str) -> str:
    return TASK_TITLES.get(task.lower(), task)


def _parse_tasks(args) -> list[str]:
    selected = [task for task in TASK_FLAGS if getattr(args, task)]
    if selected:
        return selected

    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    if not tasks:
        raise ValueError("--tasks must contain at least one task")
    return tasks


def _extract_metric(data: dict, task: str):
    for alias in _task_aliases(task):
        if alias in data.get("ppl", {}):
            return data["ppl"][alias]

    lm_eval = data.get("lm_eval", {})
    for alias in _task_aliases(task):
        task_key = next((key for key in lm_eval if alias.lower() in key.lower()), None)
        if task_key:
            metrics = lm_eval[task_key]
            return metrics.get("acc,none", metrics.get("acc_norm,none"))

    # Backward compatibility for older lm-eval JSON files.
    old_results = data.get("results", {})
    for alias in _task_aliases(task):
        task_key = next((key for key in old_results if alias.lower() in key.lower()), None)
        if task_key:
            metrics = old_results[task_key]
            return metrics.get(
                "word_perplexity,none",
                metrics.get("acc,none", metrics.get("acc_norm,none")),
            )

    return None


def _load_task_result(result_dir: Path, task: str):
    candidates = []
    for alias in _task_aliases(task):
        candidates.append(result_dir / f"results_{alias}.json")
    candidates.extend(sorted(result_dir.glob(f"results_*{task}*.json")))

    for path in candidates:
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        metric = _extract_metric(data, task)
        if metric is None:
            continue
        ratio = data.get("compression", {}).get("ratio")
        return float(metric), float(ratio) if ratio is not None else None

    return None, None


def _load_model_ratio(model_path: Path):
    config_path = model_path / "learned_qr_config.pt"
    if not config_path.exists():
        return None

    learned_qr_config = torch.load(config_path, map_location="cpu", weights_only=True)
    hf_config_path = model_path / "config.json"
    if hf_config_path.exists():
        with open(hf_config_path) as f:
            hf_config = json.load(f)
        hidden_size = hf_config["hidden_size"]
        num_heads = hf_config["num_attention_heads"]
        num_kv_heads = hf_config.get("num_key_value_heads", num_heads)
        full_rank = (hidden_size // num_heads) * num_kv_heads
    else:
        full_rank = max(max(int(rank_k), int(rank_v)) for rank_k, rank_v in learned_qr_config)

    return sum(int(rank_k) + int(rank_v) for rank_k, rank_v in learned_qr_config) / (
        len(learned_qr_config) * 2 * full_rank
    )


def _net_names(net: str) -> list[str]:
    if not net:
        return [""]

    names = [net]
    for name in (
        net.replace("Llama3", "Llama-3", 1),
        net.replace("llama3", "llama-3", 1),
        net.replace("Llama-3", "Llama3", 1),
        net.replace("llama-3", "llama3", 1),
    ):
        if name and name not in names:
            names.append(name)
    return names


def _model_candidates(models_dir: Path, net: str, policy: str, value: str) -> list[Path]:
    candidates = []
    if policy == "uniform":
        for net_name in _net_names(net):
            candidates.append(models_dir / f"{net_name}_uniform_rank_{value}")
        candidates.append(models_dir / f"uniform_rank_{value}")
        return candidates

    normalized = f"{float(value):g}"
    for net_name in _net_names(net):
        candidates.append(models_dir / f"{net_name}_progressive_target_{value}")
        candidates.append(models_dir / f"{net_name}_progressive_target_{normalized}")
    candidates.append(models_dir / f"progressive_target_{value}")
    candidates.append(models_dir / f"progressive_target_{normalized}")
    return candidates


def _fallback_ratio(models_dir: Path, net: str, policy: str, value: str):
    for model_path in _model_candidates(models_dir, net, policy, value):
        ratio = _load_model_ratio(model_path)
        if ratio is not None:
            return ratio
    return None


def load_simple_policy_results(results_dir: Path, models_dir: Path, net: str, task: str) -> dict:
    policies = {
        "uniform": [],
        "progressive_target": [],
    }

    for result_path in sorted(results_dir.glob("uniform_rank_*")):
        if not result_path.is_dir():
            continue
        rank = result_path.name.replace("uniform_rank_", "")
        metric, ratio = _load_task_result(result_path, task)
        if metric is None:
            continue
        if ratio is None:
            ratio = _fallback_ratio(models_dir, net, "uniform", rank)
        if ratio is None:
            continue
        policies["uniform"].append({"x": ratio * 100.0, "metric": metric, "label": rank})

    for result_path in sorted(results_dir.glob("target_kv_ratio_*")):
        if not result_path.is_dir():
            continue
        target = result_path.name.replace("target_kv_ratio_", "")
        metric, ratio = _load_task_result(result_path, task)
        if metric is None:
            continue
        if ratio is None:
            ratio = _fallback_ratio(models_dir, net, "progressive_target", target)
        if ratio is None:
            continue
        policies["progressive_target"].append({"x": ratio * 100.0, "metric": metric, "label": target})

    for values in policies.values():
        values.sort(key=lambda item: item["x"])
    return policies


def plot_simple_policy_comparison(results_by_task: dict, output_dir: str):
    colors = set_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    styles = {
        "uniform": {"color": colors["palette"][1], "marker": "s", "label": "Uniform"},
        "progressive_target": {
            "color": colors["palette"][0],
            "marker": "^",
            "label": "Progressive Target",
        },
    }

    tasks = list(results_by_task)
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.5), squeeze=False)

    for idx, task in enumerate(tasks):
        ax = axes.flat[idx]
        is_ppl = _is_ppl_task(task)

        for policy in ("uniform", "progressive_target"):
            data = results_by_task[task].get(policy, [])
            if not data:
                continue
            xs = [item["x"] for item in data]
            ys = [item["metric"] if is_ppl else item["metric"] * 100.0 for item in data]
            style = styles[policy]
            ax.plot(
                xs,
                ys,
                marker=style["marker"],
                color=style["color"],
                label=style["label"],
                linewidth=2,
                markersize=7,
                alpha=0.9,
            )

        ax.set_xlabel("KV Cache (%)", fontsize=13, labelpad=10)
        if idx == 0:
            ax.set_ylabel("Perplexity" if is_ppl else "Accuracy (%)", fontsize=13, labelpad=10)
            ax.legend(fontsize=11, loc="best", frameon=False)
        ax.set_title(_task_title(task), fontsize=14, fontweight="bold", pad=15)
        ax.tick_params(labelsize=12)
        ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(1)
        ax.spines["bottom"].set_linewidth(1)

    plt.tight_layout()
    plt.savefig(output_dir / "policy_comparison_combined.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(output_dir / "policy_comparison_combined.pdf", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved {output_dir / 'policy_comparison_combined.png'}")


def main():
    parser = argparse.ArgumentParser(description="Compare uniform vs progressive_target rank policies")
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="LearnedQR evaluation results folder, e.g. results/Qwen3-8b/learned_qr_128_1024",
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="",
        help="LearnedQR model folder, e.g. artifacts/experiment/learned_qr/models/target_kv_ratio_0.7",
    )
    parser.add_argument("--net", type=str, default="", help="Model short name, e.g. Qwen3-8b")
    parser.add_argument("--tasks", type=str, default="wikitext2,piqa", help="Comma-separated tasks to plot")
    parser.add_argument(
        "--wikitext",
        "--wikitext2",
        dest="wikitext2",
        action="store_true",
        help="Plot WikiText only, or include it with other task flags",
    )
    parser.add_argument("--c4", action="store_true", help="Plot C4 only, or include it with other task flags")
    parser.add_argument("--piqa", action="store_true", help="Plot PIQA only, or include it with other task flags")
    parser.add_argument("--hellaswag", action="store_true", help="Plot HellaSwag only, or include it with other task flags")
    parser.add_argument("--mmlu", action="store_true", help="Plot MMLU only, or include it with other task flags")
    parser.add_argument("--output_dir", type=str, default="images/policy_comparison")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"--results_dir does not exist: {results_dir}")

    models_dir = Path(args.models_dir) if args.models_dir else Path()
    tasks = _parse_tasks(args)

    results_by_task = {}
    for task in tasks:
        results_by_task[task] = load_simple_policy_results(results_dir, models_dir, args.net, task)
        print(f"\n{task}")
        for policy, data in results_by_task[task].items():
            print(f"  {policy}: {len(data)} points")

    plot_simple_policy_comparison(results_by_task, args.output_dir)

if __name__ == "__main__":
    main()
