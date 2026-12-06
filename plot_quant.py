# @Author: Wain (brookdach86-stack@users.noreply.github.com)
# @GitHub: https://github.com/brookdach86-stack
# @Note: 基于 README 中实测数据生成展示图表

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

C_BASE = "#4C72B0"
C_BEST = "#2E7D32"
C_REF = "#DD8452"
C_WARN = "#C62828"

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 11,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------
# 图 0：架构图 —— 三种量化路径共用同一份含 outlier 的输入
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07,rounding_size=0.13",
                                facecolor=fc, edgecolor=ec, linewidth=1.5))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, fontweight="bold")


def arrow(x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.4, color=color))


box(0.2, 2.05, 1.6, 1.0,
    "W [256,512]\nX [64,512]\n\n10 ch ×12 outlier\ngroup=128, 4-bit",
    "#ECEFF1", "#90A4AE", fs=8.0)

paths = [
    (2.35, 3.45, "RTN\n\n直接分组舍入\nper-group amax scale", "#F5F5F5", "#9E9E9E"),
    (2.35, 2.30, "AWQ\n\n激活感知缩放\ns = |X|^alpha, alpha=0.25", "#E8F5E9", C_BEST),
    (2.35, 1.15, "GPTQ\n\nHessian 误差补偿\n逐列校正 + damp", "#E3F2FD", C_BASE),
]
for x, y, t, fc, ec in paths:
    box(x, y, 2.5, 0.85, t, fc, ec, fs=7.5)
    arrow(1.85, 2.55, x, y + 0.425)

box(5.45, 2.05, 1.9, 1.0, "量化权重 Wq\n\nINT4 对称 ±7\n反量化回 fp32", "#EDE7F6", "#5E35B1", fs=8.0)
for _, y, _, _, _ in paths:
    arrow(4.85, y + 0.425, 5.45, 2.55)

box(7.75, 2.05, 1.9, 1.0, "评估口径\n\nrel_err =\n||WqX − WX|| / ||WX||", "#FFF3E0", C_REF, fs=8.0)
arrow(7.35, 2.55, 7.75, 2.55)

ax.text(0.2, 5.30, "quant-algo: AWQ vs GPTQ on outlier-dominated input", ha="left", va="center",
        fontsize=14, fontweight="bold", color="#263238")
ax.text(0.2, 4.98, "three INT4 schemes, one synthetic tensor, error measured on the actual matmul output",
        ha="left", va="center", fontsize=9, color="#546E7A", style="italic")

box(1.6, 0.12, 8.2, 0.72,
    "实测：AWQ(a=0.25) 8.61%  <  GPTQ 10.15%  <  RTN 11.54%\noutlier 主导时，激活感知缩放比 Hessian 补偿更对症",
    "#FAFAFA", "#B0BEC5", fs=8.0)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig0_architecture.png"), bbox_inches="tight", dpi=170)
plt.close(fig)


# ---------------------------------------------------------------
# 图 1：alpha sweep + 三方案对比
# ---------------------------------------------------------------
alphas = [0.00, 0.25, 0.50, 0.75, 1.00]
alpha_err = [11.54, 8.61, 10.97, 18.62, 30.66]

schemes = ["RTN", "AWQ (a=0.25)", "GPTQ"]
scheme_err = [11.54, 8.61, 10.15]
colors = ["#8c8c8c", C_BEST, C_BASE]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(alphas, alpha_err, marker="o", linewidth=2, color=C_WARN)
for a, e in zip(alphas, alpha_err):
    ax1.annotate(f"{e:.2f}%", (a, e), textcoords="offset points", xytext=(0, 8),
                 ha="center", fontsize=9)
best = min(alpha_err)
ax1.scatter([alphas[alpha_err.index(best)]], [best], s=140, facecolors="none",
            edgecolors=C_BEST, linewidths=2, zorder=5)
ax1.set_xlabel("AWQ alpha")
ax1.set_ylabel("rel_err vs FP32 (%)")
ax1.set_title("AWQ alpha sweep (group=128, 4-bit)")
ax1.grid(True, alpha=0.3)

bars = ax2.bar(schemes, scheme_err, color=colors, width=0.6)
for b, e in zip(bars, scheme_err):
    ax2.text(b.get_x() + b.get_width() / 2, e + 0.3, f"{e:.2f}%",
             ha="center", fontsize=10)
ax2.set_ylabel("rel_err vs FP32 (%)")
ax2.set_title("RTN vs AWQ vs GPTQ (W[256,512], 10 outlier channels ×12)")
ax2.set_ylim(0, 13)
ax2.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_quant_comparison.png"), bbox_inches="tight", dpi=150)
plt.close(fig)

print("已生成:")
for f in sorted(os.listdir(FIG_DIR)):
    print(f"  {f}  ({os.path.getsize(os.path.join(FIG_DIR, f))} bytes)")