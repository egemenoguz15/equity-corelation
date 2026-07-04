import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import FancyBboxPatch
import matplotlib.patheffects as pe

# ══════════════════════════════════════════════════════════════════════
#  VERİ SETİ  (Orijinal verilerinize sadık kalınmıştır)
# ══════════════════════════════════════════════════════════════════════
donemler = [
    'Başlangıç', 'Oca 25', 'Şub 25', 'Mar 25', 'Nis 25', 'May 25',
    'Haz 25', 'Tem 25', 'Ağu 25', 'Eyl 25', 'Eki 25', 'Kas 25',
    'Ara 25', 'Mar 26', 'Nis 26', 'May 26'
]

kumulatif_deger = [
    100.0, 103.4, 102.2, 111.8, 120.5, 138.1,
    165.3, 200.7, 230.6, 252.5, 277.2, 314.1,
    350.5, 390.8, 472.1, 510.4
]

# ══════════════════════════════════════════════════════════════════════
#  TASARIM SİSTEMİ
# ══════════════════════════════════════════════════════════════════════
LINE_COLOR   = '#1B6B3A'
FILL_COLOR   = '#1B6B3A'
TITLE_COLOR  = '#1A1A2E'
LABEL_COLOR  = '#4A4A5A'
GRID_COLOR   = '#E8E8EC'
BORDER_COLOR = '#D0D0D8'
ACCENT_GREEN = '#0D8A42'
ACCENT_RED   = '#C0392B'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Segoe UI', 'Helvetica Neue', 'Arial'],
    'axes.unicode_minus': False,
})

# ══════════════════════════════════════════════════════════════════════
#  GRAFİK
# ══════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 7), dpi=200)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

x = np.arange(len(donemler))

# ── Gradient dolgu ──────────────────────────────────────────────────
# Çizginin altına katmanlı gradient efekti
n_layers = 40
for i in range(n_layers):
    alpha = 0.15 * (1 - i / n_layers) ** 2
    y_bottom = [kumulatif_deger[j] - (kumulatif_deger[j] - 80) * (i / n_layers) for j in range(len(kumulatif_deger))]
    ax.fill_between(x, y_bottom, 80, color=FILL_COLOR, alpha=alpha, linewidth=0)

# ── Ana çizgi ───────────────────────────────────────────────────────
ax.plot(x, kumulatif_deger, color=LINE_COLOR, linewidth=2.8, zorder=5, solid_capstyle='round')

# ── Veri noktaları (küçük, zarif) ───────────────────────────────────
ax.scatter(x, kumulatif_deger, color='white', s=30, zorder=6, linewidths=2, edgecolors=LINE_COLOR)

# ── Son değer vurgusu ───────────────────────────────────────────────
son_x = x[-1]
son_y = kumulatif_deger[-1]
ax.scatter([son_x], [son_y], color=ACCENT_GREEN, s=70, zorder=7, linewidths=2.5, edgecolors='white')

# Son değer etiketi
ax.annotate(
    f'₺{son_y:.1f}K',
    xy=(son_x, son_y),
    xytext=(son_x - 0.3, son_y + 28),
    fontsize=13, fontweight='bold', color=ACCENT_GREEN,
    ha='center',
    arrowprops=dict(arrowstyle='-', color=ACCENT_GREEN, lw=1.2),
    zorder=8,
)

# Toplam getiri yüzdesi
toplam_getiri = ((kumulatif_deger[-1] - kumulatif_deger[0]) / kumulatif_deger[0]) * 100
ax.annotate(
    f'+{toplam_getiri:.1f}%',
    xy=(son_x, son_y),
    xytext=(son_x - 0.3, son_y + 50),
    fontsize=10, fontweight='bold', color=LABEL_COLOR,
    ha='center',
    zorder=8,
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#F0F7F0', edgecolor=ACCENT_GREEN, linewidth=0.8, alpha=0.9),
)

# Başlangıç değeri
ax.annotate(
    f'₺{kumulatif_deger[0]:.0f}K',
    xy=(x[0], kumulatif_deger[0]),
    xytext=(x[0] + 0.5, kumulatif_deger[0] - 15),
    fontsize=10, color=LABEL_COLOR,
    ha='center',
    zorder=8,
)

# ── Başlık ──────────────────────────────────────────────────────────
ax.text(
    0.0, 1.10,
    'Portföy Performansı',
    transform=ax.transAxes,
    fontsize=20, fontweight='bold', color=TITLE_COLOR,
    ha='left', va='bottom',
)

ax.text(
    0.0, 1.05,
    'Fon sinyal stratejisi',
    transform=ax.transAxes,
    fontsize=11, color=LABEL_COLOR,
    ha='left', va='bottom',
)

# ── Eksen ayarları ──────────────────────────────────────────────────
ax.set_xlim(-0.5, len(donemler) - 0.5)
ax.set_ylim(80, max(kumulatif_deger) + 70)

ax.set_xticks(x)
ax.set_xticklabels(donemler, rotation=40, ha='right', fontsize=10, color=LABEL_COLOR)
ax.tick_params(axis='x', length=0, pad=8)

ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda val, pos: f'₺{int(val)}K'))
ax.tick_params(axis='y', length=0, pad=8, labelsize=10, labelcolor=LABEL_COLOR)

# ── Grid ────────────────────────────────────────────────────────────
ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.8, linestyle='-')
ax.xaxis.grid(False)
ax.set_axisbelow(True)

# ── Çerçeve ─────────────────────────────────────────────────────────
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_color(GRID_COLOR)
ax.spines['left'].set_linewidth(0.8)
ax.spines['bottom'].set_color(GRID_COLOR)
ax.spines['bottom'].set_linewidth(0.8)

# ── Kaydet ──────────────────────────────────────────────────────────
plt.tight_layout()
save_path = r'd:\projects\equity corelation\strateji_performans.png'
fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none', pad_inches=0.3)
print(f'Grafik kaydedildi: {save_path}')
plt.show()