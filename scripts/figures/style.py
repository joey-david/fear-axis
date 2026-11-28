"""Publication style following figures4papers (github.com/ChenLiu-1996/figures4papers):
semantic blue/red/green/neutral palette, sans-serif stack, minimalist spines, frameless legends,
sharp edges, 300 dpi PNG + PDF export.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_soft": "#DCE8F6",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "green_dark": "#2E7D32",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "red_soft": "#FBE9E7",
    "neutral": "#CFCECE",
    "light_bg": "#F4F5F7",
    "grey": "#6E6E6E",
    "ink": "#222222",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "gold": "#E6A817",
}

OUT = Path("docs/figures")


def apply(font_size: float = 13, linewidth: float = 1.8) -> None:
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": font_size,
        "axes.titlesize": font_size + 1.5,
        "axes.titleweight": "bold",
        "axes.labelsize": font_size,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": linewidth,
        "xtick.major.width": linewidth * 0.8,
        "ytick.major.width": linewidth * 0.8,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_label(ax, letter: str, x: float = -0.10, y: float = 1.07, fontsize: float = 16) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", color=PALETTE["ink"],
        va="bottom", ha="left",
    )


def save(fig, name: str, tight: bool = True, pad: float = 1.2) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout(pad=pad)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.14, facecolor="white")
    plt.close(fig)
    print(f"-> {OUT / name}.png")
