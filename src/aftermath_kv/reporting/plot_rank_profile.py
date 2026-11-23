#!/usr/bin/env python3
"""Plot average selected key/value ranks across progressive target policies."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from aftermath_kv.reporting.utils import set_style
except ImportError:
    from aftermath_kv.utils import set_style

KEY_COLOR = "#F4A21A"
VALUE_COLOR = "#6FA7CC"
BG_COLOR = "#F7F1EA"
SHADE_COLOR = "#F2C7B8"
EDGE_COLOR = "#222222"
ERR_COLOR = "#666666"
TEXT_COLOR = "#5A4A43"


def _load_config(path: Path):
    config_path = path / "learned_qr_config.pt" if path.is_dir() else path
    if not config_path.exists():
        raise FileNotFoundError(f"Missing learned_qr config: {config_path}")
    return torch.load(config_path, map_location="cpu", weights_only=True), config_path


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _target_name(target: str) -> list[str]:
    names = [target]
    try:
        normalized = f"{float(target):g}"
        if normalized not in names:
            names.append(normalized)
    except ValueError:
        pass
    return names


def find_config_paths(args) -> list[Path]:
    if args.configs:
        return [Path(path) for path in _parse_csv(args.configs)]

    models_dir = Path(args.models_dir)
    if not models_dir.exists():
        raise FileNotFoundError(f"Missing models directory: {models_dir}")

    if args.targets:
        paths = []
        for target in _parse_csv(args.targets):
            candidates = []
            for name in _target_name(target):
                if args.net:
                    candidates.append(models_dir / f"{args.net}_progressive_target_{name}")
                candidates.append(models_dir / f"progressive_target_{name}")
            match = next((path for path in candidates if (path / "learned_qr_config.pt").exists()), None)
            if match is None:
                searched = ", ".join(str(path) for path in candidates)
                raise FileNotFoundError(f"No learned_qr_config.pt found for target {target}. Searched: {searched}")
            paths.append(match)
        return paths

    pattern = f"{args.net}_progressive_target_*" if args.net else "*progressive_target_*"
    return sorted(path for path in models_dir.glob(pattern) if (path / "learned_qr_config.pt").exists())


def infer_full_rank(configs: list[np.ndarray], config_paths: list[Path], full_rank_arg: int | None) -> int:
    if full_rank_arg is not None:
        return full_rank_arg

    for config_path in config_paths:
        hf_config_path = config_path.parent / "config.json"
        if not hf_config_path.exists():
            continue
        with open(hf_config_path) as f:
            hf_config = json.load(f)
        hidden_size = hf_config["hidden_size"]
        num_heads = hf_config["num_attention_heads"]
        num_kv_heads = hf_config.get("num_key_value_heads", num_heads)
        return (hidden_size // num_heads) * num_kv_heads

    return int(max(config.max() for config in configs))


def load_rank_profiles(config_paths: list[Path], full_rank_arg: int | None):
    configs = []
    loaded_paths = []
    for path in config_paths:
        config, config_path = _load_config(path)
        config = np.asarray([[int(rank_k), int(rank_v)] for rank_k, rank_v in config], dtype=np.float32)
        configs.append(config)
        loaded_paths.append(config_path)

    if not configs:
        raise ValueError("No learned_qr_config.pt files found.")

    num_layers = configs[0].shape[0]
    for config, path in zip(configs, loaded_paths, strict=False):
        if config.shape != configs[0].shape:
            raise ValueError(f"Inconsistent config shape in {path}: {config.shape}, expected {configs[0].shape}")

    full_rank = infer_full_rank(configs, loaded_paths, full_rank_arg)
    stacked = np.stack(configs, axis=0) / float(full_rank)
    return stacked, full_rank, num_layers, loaded_paths


def add_region_label(ax, start: float, end: float, label: str):
    ax.axvspan(start, end, color=SHADE_COLOR, alpha=0.35, zorder=0)
    ax.text(
        (start + end) / 2.0,
        1.00,
        label.replace(" ", "\n"),
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9,
        color=TEXT_COLOR,
        alpha=0.72,
    )


def plot_rank_profile(stacked: np.ndarray, output_dir: Path, args):
    set_style()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 1.1,
            "font.family": "sans-serif",
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    means = stacked.mean(axis=0)
    stds = stacked.std(axis=0)
    layers = np.arange(means.shape[0])
    width = 0.36

    fig, ax = plt.subplots(figsize=(args.width, args.height), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(BG_COLOR)

    if args.early_layers > 0:
        add_region_label(ax, -0.5, min(args.early_layers, len(layers)) - 0.5, "Early Layers")
    if args.late_layers > 0:
        start = max(0, len(layers) - args.late_layers) - 0.5
        add_region_label(ax, start, len(layers) - 0.5, "Late Layers")

    key_x = layers - width / 2.0
    value_x = layers + width / 2.0

    err_kw = {
        "ecolor": ERR_COLOR,
        "elinewidth": 1.0,
        "capsize": 2.0,
        "capthick": 1.0,
        "alpha": 0.82,
    }

    ax.bar(
        key_x,
        means[:, 0],
        width=width,
        yerr=stds[:, 0],
        label="Keys",
        color=KEY_COLOR,
        edgecolor=EDGE_COLOR,
        linewidth=0.8,
        error_kw=err_kw,
        zorder=3,
    )
    ax.bar(
        value_x,
        means[:, 1],
        width=width,
        yerr=stds[:, 1],
        label="Values",
        color=VALUE_COLOR,
        edgecolor=EDGE_COLOR,
        linewidth=0.8,
        error_kw=err_kw,
        zorder=3,
    )

    ymin = max(0.0, min(float((means - stds).min()) - 0.04, 0.4))
    ax.set_xlim(-1.0, len(layers) - 0.5)
    ax.set_ylim(ymin, 1.12)
    ax.set_xlabel("Layer Index", color=TEXT_COLOR, labelpad=8)
    ax.set_ylabel(r"Retained Rank ($r/d_h$)", color=TEXT_COLOR, labelpad=8)
    if args.title:
        ax.set_title(args.title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_xticks(np.arange(0, len(layers), 2))
    ax.set_yticks(np.linspace(max(0.0, round(ymin, 1)), 1.0, 4))
    ax.tick_params(axis="both", colors=EDGE_COLOR, length=3.5, width=0.8)
    ax.grid(True, alpha=0.2, axis="y", linestyle="-", linewidth=0.5)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.15, 1.06),
        ncol=2,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)

    plt.tight_layout()
    png_path = output_dir / f"{args.output_name}.png"
    pdf_path = output_dir / f"{args.output_name}.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved {png_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot average key/value ranks selected by progressive_target")
    parser.add_argument("--models_dir", type=str, default="", help="Folder containing progressive_target model directories")
    parser.add_argument("--net", type=str, default="", help="Model short name, e.g. Qwen3-8b")
    parser.add_argument("--targets", type=str, default="", help="Comma-separated target KV ratios, e.g. 0.55,0.70,0.85")
    parser.add_argument("--configs", type=str, default="", help="Comma-separated learned_qr_config.pt files or model directories")
    parser.add_argument("--full_rank", type=int, default=None, help="Uncompressed total rank per K/V layer")
    parser.add_argument("--early_layers", type=int, default=3)
    parser.add_argument("--late_layers", type=int, default=3)
    parser.add_argument("--width", type=float, default=8.4)
    parser.add_argument("--height", type=float, default=2.9)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="images/rank_profile")
    parser.add_argument("--output_name", type=str, default="rank_profile")
    args = parser.parse_args()

    config_paths = find_config_paths(args)
    stacked, full_rank, num_layers, loaded_paths = load_rank_profiles(config_paths, args.full_rank)
    print(f"Loaded {len(loaded_paths)} configs, {num_layers} layers, full_rank={full_rank}")
    plot_rank_profile(stacked, Path(args.output_dir), args)


if __name__ == "__main__":
    main()
