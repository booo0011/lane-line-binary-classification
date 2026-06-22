#!/usr/bin/env python3
"""Generate LaneClassifier (MobileNetV2 + LightSpatialAttention) architecture diagram.

Programmatic block diagram using matplotlib — no external API needed.
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Output path ───────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_PDF = OUTPUT_DIR / "lane_classifier_architecture.pdf"
OUTPUT_PNG = OUTPUT_DIR / "lane_classifier_architecture.png"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Publication styling ───────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 12,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.usetex": False,
})

# ── Color palette ("Ocean Dusk" adapted) ─────────────────────────
C_BACKBONE_BG  = "#E8EDF2"   # slate blue bg
C_BACKBONE_ACC = "#2563EB"   # deep blue accent
C_ATTENTION_BG = "#F5F0E8"   # warm sand bg
C_ATTENTION_ACC= "#D97706"   # amber accent
C_HEAD_BG      = "#E8F2EE"   # cool mint bg
C_HEAD_ACC     = "#059669"   # emerald accent
C_ARROW        = "#4B5563"   # dark gray arrows
C_TEXT         = "#1F2937"   # near-black text
C_WHITE        = "#FFFFFF"
C_SUBTLE_BORDER = "#D1D5DB"

def draw_rounded_box(ax, x, y, w, h, facecolor, edgecolor, linewidth=1.2, alpha=1.0,
                     corner_radius=0.08):
    """Draw a rounded-rectangle box."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={corner_radius}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, alpha=alpha, zorder=2,
    )
    ax.add_patch(box)


def draw_section_bg(ax, x, y, w, h, color, label, accent_color):
    """Draw a section background with left accent bar and title."""
    # Main bg
    rect = mpatches.Rectangle(
        (x, y), w, h,
        facecolor=color, edgecolor="none", alpha=0.5, zorder=1,
    )
    ax.add_patch(rect)
    # Left accent bar
    bar = mpatches.Rectangle(
        (x, y), 0.08, h,
        facecolor=accent_color, edgecolor="none", zorder=2,
    )
    ax.add_patch(bar)
    # Title
    ax.text(x + 0.22, y + h - 0.35, label, fontsize=10, fontweight="bold",
            color=accent_color, ha="left", va="top", zorder=5)


def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.5, style="simple",
               zorder=3):
    """Draw a connecting arrow between two points."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle=style,
                    color=color, lw=lw,
                    connectionstyle="arc3,rad=0",
                ),
                zorder=zorder)


def draw_tensor_shape(ax, x, y, shape_str, color=C_TEXT):
    """Annotate a tensor shape near a component."""
    ax.text(x, y, shape_str, fontsize=7, color=color, ha="center", va="center",
            style="italic", alpha=0.8)


def main():
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_aspect("equal")

    # ── Title ─────────────────────────────────────────────────────
    fig.suptitle(
        "LaneClassifier — MobileNetV2 + LightSpatialAttention\n"
        "Binary Lane-Keeping Perception Model  (~3.5M params,  ~2.0M trainable)",
        fontsize=14, fontweight="bold", color=C_TEXT, y=0.97,
    )

    # ══════════════════════════════════════════════════════════════
    # SECTION 1: Input
    # ══════════════════════════════════════════════════════════════
    draw_rounded_box(ax, 0.4, 3.1, 2.2, 1.8, C_WHITE, C_SUBTLE_BORDER)
    ax.text(1.5, 4.3, "Input Image", fontsize=10, fontweight="bold",
            color=C_TEXT, ha="center", va="center")
    ax.text(1.5, 3.9, "RGB", fontsize=8, color=C_TEXT, ha="center", va="center")
    draw_tensor_shape(ax, 1.5, 3.5, "(B, 3, 224, 224)")

    # ══════════════════════════════════════════════════════════════
    # SECTION 2: MobileNetV2 Backbone
    # ══════════════════════════════════════════════════════════════
    sec1_x, sec1_y, sec1_w, sec1_h = 3.2, 1.5, 4.8, 5.0
    draw_section_bg(ax, sec1_x, sec1_y, sec1_w, sec1_h,
                    C_BACKBONE_BG, "MobileNetV2 Backbone", C_BACKBONE_ACC)

    # Internal blocks
    blocks = [
        ("Conv2d 3×3", "stride=2"),
        ("Inverted Residual\nBlocks ×17", ""),
        ("Conv2d 1×1", "1280 channels"),
    ]
    by = 5.3
    for i, (name, note) in enumerate(blocks):
        bx = 3.6
        bw = 4.0
        bh = 0.9
        by_off = by - i * 1.2
        draw_rounded_box(ax, bx, by_off, bw, bh, C_WHITE, C_BACKBONE_ACC, linewidth=1.0)
        ax.text(bx + bw/2, by_off + bh/2 + 0.1, name, fontsize=8.5,
                fontweight="bold", color=C_TEXT, ha="center", va="center")
        if note:
            ax.text(bx + bw/2, by_off + bh/2 - 0.3, note, fontsize=7,
                    color="#6B7280", ha="center", va="center")

    # Internal arrows
    for i in range(2):
        y_from = 5.3 - i * 1.2 - 0.45
        y_to = y_from - 0.75
        draw_arrow(ax, 5.6, y_from, 5.6, y_to, C_BACKBONE_ACC, lw=1.0, style="->")

    # Output tensor of backbone
    draw_tensor_shape(ax, 5.6, 1.8, "(B, 1280, 7, 7)")

    # Arrow: Input → Backbone
    draw_arrow(ax, 2.6, 4.0, 3.6, 4.0, C_ARROW, lw=1.8, style="->")

    # ══════════════════════════════════════════════════════════════
    # SECTION 3: LightSpatialAttention  (expanded sub-diagram)
    # ══════════════════════════════════════════════════════════════
    sec2_x, sec2_y, sec2_w, sec2_h = 8.6, 1.5, 3.4, 5.0
    draw_section_bg(ax, sec2_x, sec2_y, sec2_w, sec2_h,
                    C_ATTENTION_BG, "LightSpatialAttention  (~200 params)", C_ATTENTION_ACC)

    # --- Channel Pooling ---
    ax.text(10.3, 5.7, "Channel Pooling", fontsize=8, fontweight="bold",
            color=C_TEXT, ha="center", va="center")

    # AvgPool box
    draw_rounded_box(ax, 9.0, 4.7, 1.2, 0.7, C_WHITE, C_ATTENTION_ACC, linewidth=0.8)
    ax.text(9.6, 5.05, "AvgPool", fontsize=7, fontweight="bold", color=C_TEXT, ha="center", va="center")
    draw_tensor_shape(ax, 9.6, 4.85, "(B,1,H,W)")

    # MaxPool box
    draw_rounded_box(ax, 10.4, 4.7, 1.2, 0.7, C_WHITE, C_ATTENTION_ACC, linewidth=0.8)
    ax.text(11.0, 5.05, "MaxPool", fontsize=7, fontweight="bold", color=C_TEXT, ha="center", va="center")
    draw_tensor_shape(ax, 11.0, 4.85, "(B,1,H,W)")

    # --- Concat ---
    draw_rounded_box(ax, 9.0, 3.7, 2.6, 0.65, C_WHITE, C_ATTENTION_ACC, linewidth=0.8)
    ax.text(10.3, 4.02, "Concat", fontsize=8, fontweight="bold", color=C_TEXT, ha="center", va="center")
    draw_tensor_shape(ax, 10.3, 3.82, "(B, 2, H, W)")

    # --- Conv 7×7 ---
    draw_rounded_box(ax, 9.0, 2.7, 2.6, 0.65, C_WHITE, C_ATTENTION_ACC, linewidth=0.8)
    ax.text(10.3, 3.02, "Conv2d 7×7  pad=3", fontsize=8, fontweight="bold", color=C_TEXT, ha="center", va="center")
    draw_tensor_shape(ax, 10.3, 2.83, "(B, 1, H, W)")

    # --- Sigmoid ---
    draw_rounded_box(ax, 9.0, 1.8, 2.6, 0.6, C_WHITE, C_ATTENTION_ACC, linewidth=0.8)
    ax.text(10.3, 2.1, "Sigmoid", fontsize=8, fontweight="bold", color=C_TEXT, ha="center", va="center")

    # Attention arrows (vertical within section)
    draw_arrow(ax, 9.6, 4.7, 9.6, 4.35, C_ATTENTION_ACC, lw=0.8, style="->")
    draw_arrow(ax, 11.0, 4.7, 11.0, 4.35, C_ATTENTION_ACC, lw=0.8, style="->")
    draw_arrow(ax, 10.3, 3.7, 10.3, 3.35, C_ATTENTION_ACC, lw=0.8, style="->")
    draw_arrow(ax, 10.3, 2.7, 10.3, 2.4, C_ATTENTION_ACC, lw=0.8, style="->")

    # Multiply gate annotation
    ax.text(12.2, 2.9, "x\n(element-\nwise)", fontsize=7.5, color=C_ATTENTION_ACC,
            ha="center", va="center", fontweight="bold")

    # Arrow: Backbone → Attention
    draw_arrow(ax, 8.0, 4.0, 8.6, 4.0, C_ARROW, lw=1.8, style="->")

    # ══════════════════════════════════════════════════════════════
    # SECTION 4: Classification Head
    # ══════════════════════════════════════════════════════════════
    sec3_x, sec3_y, sec3_w, sec3_h = 12.6, 1.5, 2.0, 5.0
    draw_section_bg(ax, sec3_x, sec3_y, sec3_w, sec3_h,
                    C_HEAD_BG, "Head", C_HEAD_ACC)

    head_blocks = [
        ("AdaptiveAvgPool2d", "(1,1)", "(B,1280,1,1)"),
        ("Flatten", "", "(B, 1280)"),
        ("Dropout(0.2)", "", ""),
        ("Linear(1280, 1)", "", ""),
    ]
    hy = 5.2
    for i, (name, _, shape) in enumerate(head_blocks):
        hx = 12.8
        hw = 1.6
        hh = 0.65
        hy_off = hy - i * 0.9
        draw_rounded_box(ax, hx, hy_off, hw, hh, C_WHITE, C_HEAD_ACC, linewidth=0.9)
        ax.text(hx + hw/2, hy_off + hh/2, name, fontsize=6.5,
                fontweight="bold", color=C_TEXT, ha="center", va="center")
        if shape:
            draw_tensor_shape(ax, hx + hw/2, hy_off - 0.15, shape)

    # Internal arrows
    for i in range(3):
        draw_arrow(ax, 13.6, 5.2 - i * 0.9 - 0.1, 13.6, 5.2 - (i+1) * 0.9 + 0.1,
                   C_HEAD_ACC, lw=0.8, style="->")

    # Arrow: Attention → Head
    draw_arrow(ax, 12.0, 4.0, 12.6, 4.0, C_ARROW, lw=1.8, style="->")

    # ══════════════════════════════════════════════════════════════
    # Output
    # ══════════════════════════════════════════════════════════════
    draw_rounded_box(ax, 12.8, 0.5, 1.6, 0.7, C_HEAD_ACC, C_HEAD_ACC, alpha=0.15)
    ax.text(13.6, 0.85, "Logit", fontsize=9, fontweight="bold", color=C_HEAD_ACC,
            ha="center", va="center")
    draw_tensor_shape(ax, 13.6, 0.6, "(B, 1)")

    # Arrow: Linear → Output
    draw_arrow(ax, 13.6, 1.40, 13.6, 1.2, C_ARROW, lw=1.8, style="->")

    # Classification labels
    ax.text(14.4, 1.05, "IN_LANE", fontsize=8, fontweight="bold", color="#059669",
            ha="left", va="center")
    ax.text(14.4, 0.65, "OUT_OF_LANE", fontsize=8, fontweight="bold", color="#E11D48",
            ha="left", va="center")

    # ══════════════════════════════════════════════════════════════
    # Legend / annotations
    # ══════════════════════════════════════════════════════════════
    ax.text(0.4, 0.6, "Pretrained on ImageNet  |  Frozen backbone (except last layers)",
            fontsize=7.5, color="#6B7280", ha="left", va="center")
    ax.text(0.4, 0.2, "Input: ROI-cropped [160:710, :]  →  Resize 224×224  →  ImageNet normalization",
            fontsize=7.5, color="#6B7280", ha="left", va="center")

    # ── Save ──────────────────────────────────────────────────────
    fig.savefig(str(OUTPUT_PDF), dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    fig.savefig(str(OUTPUT_PNG), dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)

    print(f"[OK] Architecture diagram saved:")
    print(f"  PDF: {OUTPUT_PDF}")
    print(f"  PNG: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
