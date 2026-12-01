"""
Generate a publication-grade architecture diagram for the 3D U-Net used in BraTS 2021.
Saves high-resolution PNG to outputs/figures/15_3d_unet_architecture_diagram.png
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

# Setup canvas
fig, ax = plt.subplots(figsize=(18, 10), dpi=300)
ax.set_xlim(-1, 21)
ax.set_ylim(-1, 11)
ax.axis("off")

# Color palette (Modern academic medical imaging aesthetic)
C_INPUT = "#4A5568"      # Slate gray
C_ENC = "#3182CE"        # Tech blue
C_BOTTLE = "#805AD5"     # Purple
C_DEC = "#38A169"        # Teal/Green
C_OUTPUT = "#E53E3E"     # Coral red
C_SKIP = "#DD6B20"       # Orange dashed
C_POOL = "#D69E2E"       # Mustard yellow
C_UP = "#319795"         # Cyan/Teal

# -------------------------------------------------------------
# Title & Subtitle
# -------------------------------------------------------------
ax.text(10, 10.4, "3D U-Net Architecture for Volumetric Brain Tumor Segmentation",
        ha="center", va="center", fontsize=18, fontweight="bold", color="#1A202C")
ax.text(10, 9.9, "BraTS 2021 Multi-Modal MRI Benchmark | Total & Trainable Parameters: 5,603,713 (~5.60 M)",
        ha="center", va="center", fontsize=12, color="#4A5568", style="italic")

# Helper function to draw 3D-styled layer box
def draw_block(x, y, w, h, color, label_top, label_bottom, label_inside=None, alpha=0.9):
    # Main front rectangle
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                  facecolor=color, edgecolor="#2D3748", linewidth=1.5, alpha=alpha)
    ax.add_patch(rect)
    
    # 3D isometric top/side effect
    offset = 0.18
    side_poly = plt.Polygon([
        (x + w, y),
        (x + w + offset, y + offset),
        (x + w + offset, y + h + offset),
        (x + w, y + h)
    ], facecolor=color, edgecolor="#2D3748", linewidth=1.2, alpha=alpha * 0.75)
    ax.add_patch(side_poly)
    
    top_poly = plt.Polygon([
        (x, y + h),
        (x + offset, y + h + offset),
        (x + w + offset, y + h + offset),
        (x + w, y + h)
    ], facecolor=color, edgecolor="#2D3748", linewidth=1.2, alpha=alpha * 0.9)
    ax.add_patch(top_poly)

    if label_inside:
        ax.text(x + w/2, y + h/2, label_inside, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white")
    if label_top:
        ax.text(x + w/2 + offset/2, y + h + offset + 0.25, label_top, ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#2D3748")
    if label_bottom:
        ax.text(x + w/2, y - 0.32, label_bottom, ha="center", va="top",
                fontsize=8.5, color="#4A5568", fontweight="medium")

# -------------------------------------------------------------
# 1. Input Layer
# -------------------------------------------------------------
draw_block(0.2, 6.8, 1.0, 2.2, C_INPUT, "Input Multi-Modal MRI", "4 × 128³\n(T1, T1ce, T2, FLAIR)", "4-Ch")

# Arrow: Input -> Enc1
ax.annotate("", xy=(2.0, 7.9), xytext=(1.35, 7.9),
            arrowprops=dict(arrowstyle="->", lw=2, color="#2D3748"))

# -------------------------------------------------------------
# 2. Encoder Path (Downsampling)
# -------------------------------------------------------------
# Enc 1 (128^3, 32 ch)
draw_block(2.0, 6.8, 1.2, 2.2, C_ENC, "Encoder 1", "32 × 128³\n(31.2K params)", "32")

# Down 1
ax.annotate("", xy=(2.6, 5.7), xytext=(2.6, 6.6),
            arrowprops=dict(arrowstyle="->", lw=2.2, color=C_POOL))
ax.text(2.8, 6.15, "MaxPool 2³", fontsize=8.5, color=C_POOL, fontweight="bold", va="center")

# Enc 2 (64^3, 64 ch)
draw_block(2.0, 4.0, 1.2, 1.6, C_ENC, "Encoder 2", "64 × 64³\n(166.1K params)", "64")

# Down 2
ax.annotate("", xy=(2.6, 2.9), xytext=(2.6, 3.8),
            arrowprops=dict(arrowstyle="->", lw=2.2, color=C_POOL))
ax.text(2.8, 3.35, "MaxPool 2³", fontsize=8.5, color=C_POOL, fontweight="bold", va="center")

# Enc 3 (32^3, 128 ch)
draw_block(2.0, 1.4, 1.2, 1.4, C_ENC, "Encoder 3", "128 × 32³\n(664.1K params)", "128")

# Down 3
ax.annotate("", xy=(4.6, 0.7), xytext=(3.4, 1.4),
            arrowprops=dict(arrowstyle="->", lw=2.2, color=C_POOL))
ax.text(3.7, 0.75, "MaxPool 2³", fontsize=8.5, color=C_POOL, fontweight="bold", va="center")

# -------------------------------------------------------------
# 3. Bottleneck (Deepest Latent Representation)
# -------------------------------------------------------------
# Bottleneck (16^3, 256 ch)
draw_block(4.6, 0.1, 1.6, 1.2, C_BOTTLE, "Bottleneck", "256 × 16³\n(2.66M params)", "256")

# Up 1
ax.annotate("", xy=(7.4, 1.4), xytext=(6.4, 0.7),
            arrowprops=dict(arrowstyle="->", lw=2.2, color=C_UP))
ax.text(6.6, 0.75, "UpConv 2³", fontsize=8.5, color=C_UP, fontweight="bold", va="center")

# -------------------------------------------------------------
# 4. Decoder Path (Upsampling & Skip Concatenations)
# -------------------------------------------------------------
# Dec 3 (32^3, 128 ch)
draw_block(7.4, 1.4, 1.3, 1.4, C_DEC, "Decoder 3", "128 × 32³\n(1.59M params)", "128")

# Up 2
ax.annotate("", xy=(8.05, 3.8), xytext=(8.05, 3.0),
            arrowprops=dict(arrowstyle="->", lw=2.2, color=C_UP))
ax.text(8.25, 3.4, "UpConv 2³", fontsize=8.5, color=C_UP, fontweight="bold", va="center")

# Dec 2 (64^3, 64 ch)
draw_block(7.4, 4.0, 1.3, 1.6, C_DEC, "Decoder 2", "64 × 64³\n(397.6K params)", "64")

# Up 3
ax.annotate("", xy=(8.05, 6.6), xytext=(8.05, 5.8),
            arrowprops=dict(arrowstyle="->", lw=2.2, color=C_UP))
ax.text(8.25, 6.2, "UpConv 2³", fontsize=8.5, color=C_UP, fontweight="bold", va="center")

# Dec 1 (128^3, 32 ch)
draw_block(7.4, 6.8, 1.3, 2.2, C_DEC, "Decoder 1", "32 × 128³\n(99.5K params)", "32")

# -------------------------------------------------------------
# 5. Skip Connections (Concatenations)
# -------------------------------------------------------------
# Skip 3: Enc 3 -> Dec 3
ax.annotate("", xy=(7.2, 2.1), xytext=(3.4, 2.1),
            arrowprops=dict(arrowstyle="->", lw=2, linestyle="--", color=C_SKIP))
ax.text(5.3, 2.3, "Concat (128 + 128 = 256 ch)", ha="center", fontsize=8.5, color=C_SKIP, fontweight="bold")

# Skip 2: Enc 2 -> Dec 2
ax.annotate("", xy=(7.2, 4.8), xytext=(3.4, 4.8),
            arrowprops=dict(arrowstyle="->", lw=2, linestyle="--", color=C_SKIP))
ax.text(5.3, 5.0, "Concat (64 + 64 = 128 ch)", ha="center", fontsize=8.5, color=C_SKIP, fontweight="bold")

# Skip 1: Enc 1 -> Dec 1
ax.annotate("", xy=(7.2, 7.9), xytext=(3.4, 7.9),
            arrowprops=dict(arrowstyle="->", lw=2, linestyle="--", color=C_SKIP))
ax.text(5.3, 8.1, "Concat (32 + 32 = 64 ch)", ha="center", fontsize=8.5, color=C_SKIP, fontweight="bold")

# -------------------------------------------------------------
# 6. Output Layer
# -------------------------------------------------------------
# Arrow: Dec 1 -> Final Conv
ax.annotate("", xy=(9.6, 7.9), xytext=(8.9, 7.9),
            arrowprops=dict(arrowstyle="->", lw=2.2, color="#2D3748"))
ax.text(9.25, 8.15, "1×1×1\nConv", ha="center", fontsize=8, color="#2D3748", fontweight="bold")

draw_block(9.6, 6.8, 1.0, 2.2, C_OUTPUT, "Segmentation Output", "1 × 128³\n(Whole Tumor)", "1-Ch")

# -------------------------------------------------------------
# 7. Legend & Operations Card (Right Side)
# -------------------------------------------------------------
leg_box = patches.FancyBboxPatch((11.4, 4.2), 8.8, 4.8, boxstyle="round,pad=0.15,rounding_size=0.15",
                                 facecolor="#F7FAFC", edgecolor="#CBD5E0", linewidth=1.5)
ax.add_patch(leg_box)

ax.text(11.7, 8.6, "Block & Operations Legend", fontsize=12, fontweight="bold", color="#2D3748")

# Legend items
ops = [
    (C_ENC, "Encoder Block: [Conv3d(3×3×3) + InstanceNorm3d + LeakyReLU] × 2"),
    (C_POOL, "3D Downsampling: MaxPool3d (Kernel 2×2×2, Stride 2)"),
    (C_BOTTLE, "Bottleneck: Latent feature extraction (256 channels, 16×16×16)"),
    (C_UP, "3D Upsampling: ConvTranspose3d (Kernel 2×2×2, Stride 2)"),
    (C_SKIP, "Skip Connection: Concatenation preserving high-resolution spatial details"),
    (C_DEC, "Decoder Block: [Conv3d(3×3×3) + InstanceNorm3d + LeakyReLU] × 2"),
    (C_OUTPUT, "Output Head: Conv3d(1×1×1, 32 -> 1) producing raw Whole Tumor logits")
]

y_pos = 8.1
for color, desc in ops:
    if color == C_SKIP:
        ax.plot([11.7, 12.2], [y_pos, y_pos], lw=2.5, linestyle="--", color=color)
    else:
        patch = patches.Rectangle((11.7, y_pos - 0.12), 0.5, 0.24, facecolor=color, edgecolor="#2D3748", linewidth=1)
        ax.add_patch(patch)
    ax.text(12.4, y_pos, desc, va="center", fontsize=8.5, color="#2D3748")
    y_pos -= 0.55

# -------------------------------------------------------------
# 8. Architecture Specifications Card (Bottom Right)
# -------------------------------------------------------------
spec_box = patches.FancyBboxPatch((11.4, 0.2), 8.8, 3.6, boxstyle="round,pad=0.15,rounding_size=0.15",
                                  facecolor="#EDF2F7", edgecolor="#CBD5E0", linewidth=1.5)
ax.add_patch(spec_box)

ax.text(11.7, 3.4, "Model Summary & Hyperparameters", fontsize=12, fontweight="bold", color="#2D3748")

specs = [
    ("Total Parameters:", "5,603,713 (~5.60 Million)"),
    ("Trainable Parameters:", "5,603,713 (100.0% trainable, 0 frozen)"),
    ("Non-Trainable Parameters:", "0 (None)"),
    ("Input Dimensions:", "4 × 128 × 128 × 128 (T1, T1ce, T2, FLAIR)"),
    ("Output Dimensions:", "1 × 128 × 128 × 128 (Binary Whole Tumor)"),
    ("Loss Function:", "Combined Loss: Soft Dice Loss + BCEWithLogitsLoss"),
    ("Optimization:", "AdamW (lr=1e-4, weight_decay=1e-5, Cosine Annealing)")
]

y_spec = 2.95
for label, val in specs:
    ax.text(11.7, y_spec, label, fontsize=8.8, fontweight="bold", color="#2B6CB0")
    ax.text(15.2, y_spec, val, fontsize=8.8, color="#2D3748")
    y_spec -= 0.42

plt.tight_layout()
output_path = Path("outputs/figures/15_3d_unet_architecture_diagram.png")
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print(f"Architecture diagram successfully saved to: {output_path.resolve()}")
