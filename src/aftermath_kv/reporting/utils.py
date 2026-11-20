"""Shared Matplotlib style for paper and overview figures."""

from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.text import Text

COLORS = {
    "figure_background": "white", "axes_background": "white", "grid": "#E3E3E3",
    "palette": ["#FF9500", "#E25141", "#9E6BB5", "#4F90C1", "#5FAD56", "#D4A017"],
}
FONT_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE = 10, 9, 11, 9


def set_style() -> dict:
    """Use standard bundled sans-serif fonts, with no TeX or font installs."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "text.usetex": False, "mathtext.fontset": "dejavusans",
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE,
        "axes.titlesize": TITLE_SIZE, "axes.titleweight": "medium",
        "xtick.labelsize": TICK_SIZE, "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "savefig.dpi": 300,
        "axes.prop_cycle": plt.cycler("color", COLORS["palette"]),
        "axes.edgecolor": "#777777", "axes.linewidth": .7,
        "axes.labelcolor": "#292929", "axes.titlecolor": "#292929",
        "text.color": "#292929", "xtick.color": "#454545", "ytick.color": "#454545",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": COLORS["grid"],
        "grid.linewidth": .6, "grid.alpha": .8,
        "lines.linewidth": 1.8, "lines.markersize": 5,
        "hatch.linewidth": .5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return COLORS


def prepare_paper_figure(fig) -> None:
    """Normalize legacy overrides and allocate legend room without shrinking text.

    Extra header space preserves physical axes sizes. Data, limits, scales and
    uncertainty intervals are unchanged.
    """
    if getattr(fig, "_paper_style_prepared", False):
        return
    fig._paper_style_prepared = True
    for text in fig.findobj(Text):
        text.set_fontfamily("DejaVu Sans")
        text.set_fontsize(max(TICK_SIZE, text.get_fontsize()))
    legends = list(fig.legends) + [axis.get_legend() for axis in fig.axes if axis.get_legend()]
    handles, labels = [], []
    legend_titles = {legend.get_title().get_text() for legend in legends if legend.get_title().get_text()}
    for legend in legends:
        for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
            if text.get_text() not in labels:
                handles.append(handle)
                labels.append(text.get_text())
        legend.remove()
    for axis in fig.axes:
        if not axis.get_visible():
            continue
        axis.set_facecolor(getattr(axis, "_paper_facecolor", "white"))
        axis.title.set_fontsize(TITLE_SIZE)
        axis.title.set_fontweight("medium")
        if len(axis.get_title()) > 24 and "\n" not in axis.get_title():
            axis.set_title(fill(axis.get_title(), width=24))
        axis.xaxis.label.set_fontsize(FONT_SIZE)
        axis.yaxis.label.set_fontsize(FONT_SIZE)
        axis.tick_params(labelsize=TICK_SIZE, width=.6, length=3)
        if not axis.images:
            x_grid = any(line.get_visible() for line in axis.get_xgridlines())
            y_grid = any(line.get_visible() for line in axis.get_ygridlines())
            axis.grid(False)
            axis.grid(axis="x" if x_grid and not y_grid else "y", color=COLORS["grid"],
                      linewidth=.6, alpha=.8)
            axis.spines[["top", "right"]].set_visible(False)
        for line in axis.lines:
            if line.get_linestyle() not in ("None", "none", "", " ") and line.get_linewidth() >= 1.2:
                line.set_linewidth(1.8)
            if line.get_marker() not in ("None", "none", "", " "):
                line.set_markersize(5)
    if not handles:
        return
    fig.canvas.draw()
    fig.set_layout_engine(None)
    columns = len(labels)
    legend_options = getattr(fig, "_paper_legend_options", {})
    while True:
        legend = fig.legend(handles, labels, loc="lower center", ncol=columns,
                            fontsize=LEGEND_SIZE, frameon=False,
                            columnspacing=legend_options.get("columnspacing", 1.2),
                            handlelength=legend_options.get("handlelength", 1.8),
                            handletextpad=legend_options.get("handletextpad", .5), borderaxespad=0,
                            title=next(iter(legend_titles)) if len(legend_titles) == 1 else None,
                            title_fontsize=LEGEND_SIZE)
        fig.canvas.draw()
        box = legend.get_window_extent()
        if box.width / fig.dpi <= fig.get_figwidth() - .2 or columns == 1:
            break
        legend.remove()
        columns -= 1
    width, height = fig.get_size_inches()
    renderer = fig.canvas.get_renderer()
    # Measure the actual panel titles/decorations instead of reserving a large
    # fixed header. Keep the legend only 0.08 inches above the highest panel.
    top = max(axis.get_tightbbox(renderer).y1 / fig.dpi
              for axis in fig.axes if axis.get_visible())
    suptitle_space = .30 if fig._suptitle else 0
    new_height = top + .08 + box.height / fig.dpi + .08 + suptitle_space
    new_height = max(new_height, getattr(fig, "_paper_height", 0))
    if abs(new_height - height) > 1e-9:
        positions = [axis.get_position().bounds for axis in fig.axes]
        fig.set_size_inches(width, new_height)
        for axis, (x, y, w, h) in zip(fig.axes, positions, strict=True):
            axis.set_position((x, y * height / new_height, w, h * height / new_height))
        for text in fig.texts:
            x, y = text.get_position()
            text.set_position((x, y * height / new_height))
    legend.set_bbox_to_anchor((.5, (top + .08) / new_height))
    if fig._suptitle:
        fig._suptitle.set_position((.5, 1 - .05 / new_height))
        fig._suptitle.set_verticalalignment("top")


def save_paper_figure(fig, output: str | Path, **kwargs) -> None:
    """Write an identical vector PDF and high-resolution PNG."""
    prepare_paper_figure(fig)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output.with_suffix("." + suffix),
                    **{"dpi": 300, "facecolor": "white", **kwargs})
