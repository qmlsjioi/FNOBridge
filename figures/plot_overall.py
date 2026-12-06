"""Single-column, side-by-side Fig.4 from unchanged 664/120 measurements."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out-dir', type=Path, default=Path('rendered-figures'))
OUT = parser.parse_args().out_dir
OUT.mkdir(parents=True, exist_ok=True)

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

bins = read(ROOT / 'forward-664/histogram.csv')
rows = read(ROOT / 'turbofno-spectral/per_configuration.csv')
assert sum(int(r['count']) for r in bins) == 664
values = {tuple(int(r[k]) for k in ('B', 'H', 'Cin', 'Cout')): float(r['runtime_ratio']) for r in rows}
assert len(values) == 120
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 6.4,
                     'text.color': 'black', 'axes.labelcolor': 'black',
                     'axes.labelweight': 'bold', 'xtick.color': 'black', 'ytick.color': 'black',
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig = plt.figure(figsize=(3.45, 2.05))
fig.text(.02, .95, '(a) CUDA libs', weight='bold', fontsize=7.35)
# Shift the plots down by 5 pt; align the histogram top with the heatmap top.
down = 5 / (2.05 * 72)
heatmap_height = .12 * 3.45 / 2.05 * 4 / 5
ax = fig.add_axes([.12, .36 - down, .34, .72 + heatmap_height - .36])
centers = [(float(r['bin_left']) + float(r['bin_right'])) / 2 for r in bins]
ax.bar(centers, [float(r['percent']) for r in bins], width=.082, color='#3D6FB4', zorder=3)
ax.set(xlim=(.98, 2.33), ylim=(0, 25), xticks=(1, 1.4, 1.8, 2.2),
       yticks=(0, 5, 10, 15, 20, 25), ylabel='Configurations (%)', xlabel='Speedup')
ax.set_xlabel('Speedup', labelpad=2)
ax.text(.98, .98, '664 configs\n1.44× GM', transform=ax.transAxes,
        va='top', ha='right', fontsize=6.25, color='black', fontweight='bold')
ax.grid(axis='y', color='#D9DEE5', linewidth=.5, zorder=0)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(length=2, pad=2, labelsize=6)
fig.text(.54, .95, '(b) TurboFNO (C2C)', weight='bold', fontsize=7.35)
cmap = LinearSegmentedColormap.from_list('runtime_blue', ['#F4F7FB', '#C9DBEC', '#82ABD1', '#3D6FB4', '#244D83'])
norm = Normalize(1, 2.1)
cell_panel_width = .12
# Each panel contains five columns and four rows; use physical dimensions.
cell_panel_height = cell_panel_width * 3.45 / 2.05 * 4 / 5
heatmap_axes = []
for i, h in enumerate((128, 256, 512)):
    for j, cout in enumerate((64, 128)):
        ax = fig.add_axes([.59 + j * .145, .72 - down - i * .195,
                           cell_panel_width, cell_panel_height])
        heatmap_axes.append(ax)
        grid = np.array([[values[b, h, cin, cout] for b in (1, 2, 4, 8, 16)] for cin in (16, 32, 64, 128)])
        im = ax.imshow(grid, origin='lower', aspect='equal', cmap=cmap, norm=norm)
        ax.set_xticks(range(5), ['1', '2', '4', '8', '16'] if i == 2 else [])
        ax.set_yticks((0, 3), ['16', '128'] if j == 0 else [])
        if i == 0:
            ax.set_title(r'$\mathbf{C_{out}}$' + f'={cout}', fontsize=6, fontweight='bold', pad=3)
        if j == 0:
            ax.set_ylabel(f'{h}', fontsize=6, labelpad=1)
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=.45)
        ax.tick_params(which='both', length=0, pad=1, labelsize=5.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
fig.text(.72, .235 - down, 'Batch size', ha='center', fontsize=6.4, fontweight='bold')
fig.text(.50, .61 - down, r'$\mathbf{H=W}$; ticks: $\mathbf{C_{in}}$', rotation=90,
         ha='center', va='center', fontsize=5.6, fontweight='bold')
cax = fig.add_axes([.88, .33 - down, .016, .39 + cell_panel_height])
cb = fig.colorbar(im, cax=cax, orientation='vertical', ticks=[1, 1.5, 2])
cb.ax.tick_params(labelsize=5.6, length=2, pad=1)
cb.set_label('Speedup vs TurboFNO', fontsize=6, labelpad=2)
fig.canvas.draw()
for ax in heatmap_axes:
    origin, right, up = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
    assert np.isclose(np.linalg.norm(right - origin), np.linalg.norm(up - origin))
for ext in ('pdf', 'png', 'svg'):
    fig.savefig(OUT / f'fig4-overall.{ext}', dpi=260, facecolor='white')
plt.close(fig)
print('Rendered all 664 histogram cases and all 120 heatmap cells; no cell annotations.')
