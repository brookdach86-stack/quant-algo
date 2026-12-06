import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

alphas = [0.00, 0.25, 0.50, 0.75, 1.00]
alpha_err = [11.54, 8.61, 10.97, 18.62, 30.66]

schemes = ['RTN', 'AWQ (a=0.25)', 'GPTQ']
scheme_err = [11.54, 8.61, 10.15]
colors = ['#8c8c8c', '#2ca02c', '#1f77b4']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(alphas, alpha_err, marker='o', linewidth=2, color='#d62728')
for a, e in zip(alphas, alpha_err):
    ax1.annotate(f'{e:.2f}%', (a, e), textcoords='offset points', xytext=(0, 8),
                 ha='center', fontsize=9)
best = min(alpha_err)
ax1.scatter([alphas[alpha_err.index(best)]], [best], s=140, facecolors='none',
            edgecolors='#2ca02c', linewidths=2, zorder=5)
ax1.set_xlabel('AWQ alpha')
ax1.set_ylabel('rel_err vs FP32 (%)')
ax1.set_title('AWQ alpha sweep (group=128, 4-bit)')
ax1.grid(True, alpha=0.3)

bars = ax2.bar(schemes, scheme_err, color=colors, width=0.6)
for b, e in zip(bars, scheme_err):
    ax2.text(b.get_x() + b.get_width() / 2, e + 0.3, f'{e:.2f}%',
             ha='center', fontsize=10)
ax2.set_ylabel('rel_err vs FP32 (%)')
ax2.set_title('RTN vs AWQ vs GPTQ (W[256,512], 10 outlier channels x12)')
ax2.set_ylim(0, 13)
ax2.grid(True, axis='y', alpha=0.3)

plt.tight_layout()

outdir = r'D:\gpgpu-systems\quant-algo\figures'
os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, 'quant_comparison.png')
plt.savefig(out, dpi=150)
print('saved', out)