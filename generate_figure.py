"""Generate a layercraft architecture visualization."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ── Configuration: example layer_config for a 12-layer model ──────────────
layers = [
    ("Layer 0",  "LoRA",              "#E8F0FE"),  # light blue
    ("Layer 1",  "LoRA",              "#E8F0FE"),
    ("Layer 2",  "Diagonal T",        "#D4E8D0"),  # light green
    ("Layer 3",  "Diagonal T",        "#D4E8D0"),
    ("Layer 4",  "Frozen",            "#F0F0F0"),  # grey
    ("Layer 5",  "Frozen",            "#F0F0F0"),
    ("Layer 6",  "Orthogonal T",      "#FFF3CD"),  # light yellow
    ("Layer 7",  "Orthogonal T",      "#FFF3CD"),
    ("Layer 8",  "BABA",              "#FFE0B2"),  # light orange
    ("Layer 9",  "LoRA + GELU",       "#F8D7DA"),  # light red/pink
    ("Layer 10", "LoRA + GELU",       "#F8D7DA"),
    ("Layer 11", "SHIM",              "#E8DAEF"),  # light purple
]

# Darker border colors matching each adapter type
border_colors = {
    "#E8F0FE": "#4285F4",  # blue
    "#D4E8D0": "#34A853",  # green
    "#F0F0F0": "#9E9E9E",  # grey
    "#FFF3CD": "#F9AB00",  # yellow/gold
    "#FFE0B2": "#E65100",  # orange
    "#F8D7DA": "#EA4335",  # red
    "#E8DAEF": "#9C27B0",  # purple
}

# Formulas for each adapter type
formulas = {
    "LoRA":         r"$\Delta W = B \cdot A$",
    "Diagonal T":   r"$\Delta W = B \cdot \mathrm{diag}(d) \cdot A$",
    "Frozen":       "No adapter (frozen)",
    "Orthogonal T": r"$\Delta W = B \cdot e^{S-S^T} \cdot A$",
    "BABA":         r"$\Delta W = B_2 A_2 B_1 A_1$",
    "LoRA + GELU":  r"$y = Wx + s \cdot B(\mathrm{GELU}(Ax))$",
    "SHIM":         r"$\Delta W = B \cdot T_{\mathrm{gauss}} \cdot A$",
}

# ── Figure setup ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 14))
ax.set_xlim(0, 10)
ax.set_ylim(-1, len(layers) + 2.5)
ax.axis("off")
fig.patch.set_facecolor("white")

# Title
ax.text(
    5, len(layers) + 1.8,
    "layercraft",
    ha="center", va="center",
    fontsize=28, fontweight="bold",
    fontfamily="monospace",
    color="#2C3E50",
)
ax.text(
    5, len(layers) + 1.1,
    "Per-Layer Adapter Customization",
    ha="center", va="center",
    fontsize=14,
    color="#7F8C8D",
)

# ── Draw outer container (dashed rounded rectangle) ──────────────────────
outer = FancyBboxPatch(
    (0.3, -0.6), 9.4, len(layers) + 2.2,
    boxstyle="round,pad=0.3",
    facecolor="#FAFBFC",
    edgecolor="#BDC3C7",
    linewidth=1.5,
    linestyle="--",
    zorder=0,
)
ax.add_patch(outer)

# Subtitle inside container
ax.text(
    5, len(layers) + 0.4,
    "RoBERTa-base  |  Attention Q, V projections",
    ha="center", va="center",
    fontsize=10,
    color="#95A5A6",
    style="italic",
)

# ── Draw each layer ──────────────────────────────────────────────────────
box_width = 5.8
box_height = 0.65
box_x = 2.5
label_x = 1.6

for i, (layer_name, adapter_type, color) in enumerate(reversed(layers)):
    y = i * 0.95 + 0.2

    # Layer label
    ax.text(
        label_x, y,
        layer_name + ":",
        ha="right", va="center",
        fontsize=11, fontweight="bold",
        color="#2C3E50",
    )

    # Adapter box
    bc = border_colors[color]
    box = FancyBboxPatch(
        (box_x, y - box_height / 2), box_width, box_height,
        boxstyle="round,pad=0.15",
        facecolor=color,
        edgecolor=bc,
        linewidth=2,
        zorder=2,
    )
    ax.add_patch(box)

    # Adapter type label
    ax.text(
        box_x + box_width / 2, y + 0.05,
        adapter_type,
        ha="center", va="center",
        fontsize=12, fontweight="bold",
        color="#2C3E50" if color != "#F0F0F0" else "#757575",
        zorder=3,
    )

    # Formula below adapter name
    formula = formulas[adapter_type]
    ax.text(
        box_x + box_width / 2, y - 0.18,
        formula,
        ha="center", va="center",
        fontsize=8,
        color="#555555" if color != "#F0F0F0" else "#999999",
        zorder=3,
    )

# ── Draw connecting arrows between layers ────────────────────────────────
for i in range(len(layers) - 1):
    y_bot = i * 0.95 + 0.2 + box_height / 2 + 0.02
    y_top = (i + 1) * 0.95 + 0.2 - box_height / 2 - 0.02
    mid_x = box_x + box_width / 2
    ax.annotate(
        "", xy=(mid_x, y_top), xytext=(mid_x, y_bot),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#BDC3C7",
            lw=1.2,
            mutation_scale=10,
        ),
        zorder=1,
    )

# ── Legend ────────────────────────────────────────────────────────────────
legend_items = [
    ("LoRA",         "#E8F0FE", "#4285F4"),
    ("Diagonal T",   "#D4E8D0", "#34A853"),
    ("Orthogonal T", "#FFF3CD", "#F9AB00"),
    ("BABA",         "#FFE0B2", "#E65100"),
    ("LoRA + GELU",  "#F8D7DA", "#EA4335"),
    ("SHIM",         "#E8DAEF", "#9C27B0"),
    ("Frozen",       "#F0F0F0", "#9E9E9E"),
]

legend_patches = [
    mpatches.Patch(facecolor=fc, edgecolor=ec, linewidth=1.5, label=label)
    for label, fc, ec in legend_items
]

leg = ax.legend(
    handles=legend_patches,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.04),
    ncol=4,
    fontsize=9,
    frameon=True,
    fancybox=True,
    shadow=False,
    edgecolor="#BDC3C7",
    title="Adapter Types",
    title_fontproperties={"weight": "bold", "size": 10},
)

plt.tight_layout()
plt.savefig("layercraft_figure.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.savefig("layercraft_figure.svg", bbox_inches="tight", facecolor="white")
print("Saved: layercraft_figure.png and layercraft_figure.svg")
