import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 8, 'axes.linewidth': 0.6})
H = os.path.join(os.path.dirname(__file__), '..'); F = os.path.join(H, 'figures')
REPO = os.path.join(H, '..', 'ext', 'Papers', 'Datasets')

# ---------- Fig 1: architecture ----------
fig, ax = plt.subplots(figsize=(3.5, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(-0.5, 13); ax.axis('off')
def box(x, y, w, h, t, c='#e8eef8', fs=5.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.15', fc=c, ec='#1d2a47', lw=0.6))
    ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', lw=0.6, color='#1d2a47'))
box(2.5, 11.9, 5, 0.9, 'Input window 24 h × F features\n(load, calendar, [temperature])', '#fff4e6')
box(2.5, 10.5, 5, 0.8, 'LSTM, 48 units (full sequence)'); box(2.5, 9.2, 5, 0.8, 'LSTM, 48 units (full sequence)')
arr(5, 11.9, 5, 11.3); arr(5, 10.5, 5, 10.0)
def sc(y, lab, a, b, c):
    ax.add_patch(FancyBboxPatch((0.4, y - 0.1), 9.2, 2.6, boxstyle='round,pad=0.05,rounding_size=0.2', fc='none', ec='#e8875a', lw=0.8, ls='--'))
    ax.text(0.6, y + 2.0, lab, fontsize=5.6, color='#b5532a', weight='bold')
    box(0.7, y + 0.9, 2.75, 0.8, a, fs=4.6); box(3.62, y + 0.9, 2.75, 0.8, b, fs=4.6); box(6.55, y + 0.9, 2.75, 0.8, c, fs=4.6)
    box(3.2, y + 0.05, 3.6, 0.55, 'Concatenate (channels)', '#eef7ee', fs=5.8)
    for xc in (2.1, 5.0, 7.9): arr(xc, y + 0.9, 5, y + 0.6)
sc(6.2, 'Split-conv module 1 (128 ch)', '1×1 conv,\n32', '1×1, 32 →\n3×1, 64', '1×1, 8 →\n5×1, 32')
sc(3.2, 'Split-conv module 2 (256 ch)', '1×1 conv,\n64', '1×1, 64 →\n3×1, 128', '1×1, 16 →\n5×1, 64')
arr(5, 9.2, 5, 8.75); arr(5, 6.25, 5, 5.75)
box(1.5, 1.6, 7, 0.8, 'Flatten (24×256) → tanh → Dropout 0.2', '#fff4e6'); arr(5, 3.1, 5, 2.4)
box(1.5, 0.4, 7, 0.8, 'Dense, sigmoid → 24 hourly loads (or 1)', '#fff4e6'); arr(5, 1.7, 5, 1.2)
ax.text(5, -0.15, 'each conv = Conv1D → BatchNorm → SELU, L2 = 5·10⁻⁴', fontsize=4.8, ha='center', va='center', color='#555')
fig.savefig(os.path.join(F, 'fig1_architecture.png'), dpi=300, bbox_inches='tight'); plt.close(fig)

# ---------- Fig 2: data ----------
aep = pd.read_csv(os.path.join(REPO, 'Unprocessed-Data', 'AEP', 'AEP_hourly_processd.csv'), parse_dates=['Datetime'])
t = pd.read_csv(os.path.join(H, 'data', 'aep_temperature.csv'), parse_dates=['Datetime'])
fig, axs = plt.subplots(2, 1, figsize=(3.5, 3.9), gridspec_kw={'height_ratios': [1, 1.15]})
d = aep.set_index('Datetime').AEP_MW.resample('D').mean() / 1000
axs[0].plot(d.index, d.values, lw=0.4, color='#1d2a47')
n1, n2 = 84907, 84907 + 24259
for (a, b, c, l) in [(0, n1, '#e8eef8', 'train 70%'), (n1, n2, '#fff1e6', 'validation 20%'), (n2, len(aep), '#eef7ee', 'test 10%')]:
    axs[0].axvspan(aep.Datetime.iloc[a], aep.Datetime.iloc[b - 1], color=c, zorder=0)
    axs[0].text(aep.Datetime.iloc[(a + b) // 2], {'train 70%':25.4,'validation 20%':25.4,'test 10%':24.2}[l], l.replace(' ','\n') if l!='train 70%' else l, ha='center', va='center', fontsize=6)
axs[0].set_ylabel('Daily mean load (GW)'); axs[0].set_ylim(10, 26.5); axs[0].set_title('(a) AEP load, Oct 2004 – Aug 2018 (121,296 h)', fontsize=7.5)
s = np.random.RandomState(0).choice(len(aep), 8000, replace=False)
axs[1].scatter(t.T_mean.values[s], aep.AEP_MW.values[s] / 1000, s=1, alpha=0.25, color='#b5532a', lw=0)
axs[1].set_xlabel('Mean temperature, 4 cities (°C)'); axs[1].set_ylabel('Load (GW)'); axs[1].set_title('(b) Load vs. temperature', fontsize=7.5)
for a in axs: a.grid(alpha=0.25, lw=0.4)
fig.tight_layout(); fig.savefig(os.path.join(F, 'fig2_data.png'), dpi=300); plt.close(fig)
print('ok')
