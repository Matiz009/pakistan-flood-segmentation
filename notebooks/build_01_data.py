"""Builds notebooks/01_data.ipynb (run: python notebooks/build_01_data.py)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 01 · Data: Sen1Floods11 with Pakistan held out
**pakistan-flood-segmentation**, step 1 of 3 (data → training → evaluation). Author: Mati ul Rehman.

Downloads the hand-labelled part of Sen1Floods11 (Bonafilia et al., 2020), rebuilds the official train / validation / test split with **every Pakistan chip moved out of training and validation** into a separate test set, checks the chips, and computes the normalisation statistics from the training chips only.

Run it in free Google Colab. No account is needed: the data is in a public Google Cloud bucket. The download is about 1 GB.
""")

md("### Step 0: Get the code")
DATA_PY = open('src/data.py').read()
CFG_YAML = open('configs/default.yaml').read()
code(r"""
import os, sys, subprocess
REPO = 'https://github.com/Matiz009/pakistan-flood-segmentation'
if not os.path.exists('pakistan-flood-segmentation'):
    ok = subprocess.run(['git', 'clone', '-q', REPO], capture_output=True).returncode == 0
    if not ok:   # repo not published yet: write the two files this step needs
        os.makedirs('pakistan-flood-segmentation/src', exist_ok=True)
        os.makedirs('pakistan-flood-segmentation/configs', exist_ok=True)
        open('pakistan-flood-segmentation/src/data.py', 'w').write(DATA_PY)
        open('pakistan-flood-segmentation/configs/default.yaml', 'w').write(CFG_YAML)
        print('repo not found, using the code embedded in this notebook')
os.chdir('pakistan-flood-segmentation')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rasterio', 'pyyaml'], check=True)
sys.path.insert(0, 'src')
print('working in', os.getcwd())
""".replace('DATA_PY', repr(DATA_PY)).replace('CFG_YAML', repr(CFG_YAML)))

md("### Step 1: Settings")
code(r"""
import json, time, yaml
import numpy as np
import matplotlib.pyplot as plt
import data as D

CFG = yaml.safe_load(open('configs/default.yaml'))
ROOT, HOLD = CFG['data']['root'], CFG['data']['holdout_event']
CLIP = tuple(CFG['data']['clip_db'])
RES = CFG['results']['dir']; os.makedirs(f'{RES}/figures', exist_ok=True)
print('data root:', ROOT, '| held-out event:', HOLD, '| dB clip:', CLIP)
""")

md(r"""
### Step 2: Download
`S1Hand` (Sentinel-1 VV and VH in dB), `LabelHand` (hand labels) and `JRCWaterHand` (permanent water, used later to separate flood water from rivers), plus the official split files. Files already downloaded are skipped, so the cell can be re-run.
""")
code(r"""
t = time.time()
counts = D.download(ROOT, CFG['data']['bucket'], CFG['data']['version'], CFG['data']['layers'])
print(dict(counts), f'| {time.time() - t:.0f} s')
""")

md(r"""
### Step 3: Splits with Pakistan held out
The official split spreads Pakistan's chips over train, validation and test. They are all moved to `test_pakistan`, so the model never sees Pakistan during training or model selection. The assertion inside `build_splits` stops the notebook if any Pakistan chip is left in train or validation.
""")
code(r"""
splits, report = D.build_splits(ROOT, HOLD)
for k, v in report.items():
    print(f'{k:32s} {v}')
D.save_json(splits, f'{RES}/splits.json')

table = D.events_table(splits)
cols = list(splits)
print('\n' + 'event'.ljust(12) + ''.join(c.rjust(15) for c in cols))
for e, c in table.items():
    print(e.ljust(12) + ''.join(str(c.get(s, 0)).rjust(15) for s in cols))
""")

md("### Step 4: Check every chip")
code(r"""
all_keys = sorted({k for v in splits.values() for k in v})
problems, info = D.check_chips(ROOT, all_keys, CFG['data']['chip_size'])
off = np.array(list(info['grid_offset_px'].values()))
nan = np.array(list(info['s1_nan_fraction'].values()))
print(f'{len(all_keys)} chips checked, {len(problems)} problems')
for p in problems[:20]:
    print(' ', p)
print(f'S1 vs label grid offset (pixels): median {np.median(off):.2e}, max {off.max():.2e}')
print(f'S1 pixels without data: {100 * nan.mean():.2f} % on average; {int((nan > 0).sum())} chips have some, worst {100 * nan.max():.1f} %')
""")

md(r"""
### Step 5: Statistics
Normalisation uses the **training chips only**, so no information from validation or test reaches the model. The label statistics show how rare water is, which sets the class weight in training.
""")
code(r"""
stats = D.norm_stats(ROOT, splits['train'], CLIP)
labels = {s: D.label_stats(ROOT, v) for s, v in splits.items()}
print('normalisation (train):', stats)
for s, v in labels.items():
    print(f'{s:15s} {v}')
summary = {'report': report, 'events': table, 'norm_stats': stats, 'labels': labels, 'problems': problems,
           'grid_offset_px_max': float(off.max()), 's1_nan_fraction_mean': float(nan.mean())}
D.save_json(summary, f'{RES}/data_summary.json')
D.save_json(stats, f'{RES}/norm_stats.json')
""")

md("### Step 6: Look at the data")
code(r"""
def water_frac(k):
    y = D.read_label(D.paths(ROOT, k)['LabelHand'])
    v = y >= 0
    return (y[v] == 1).mean() if v.any() else 0

train_events = sorted({k.split('_')[0] for k in splits['train']})
pick = [max([k for k in splits['train'] if k.startswith(e + '_')], key=water_frac) for e in train_events[:2]]
pk = sorted(splits[f'test_{HOLD.lower()}'], key=water_frac)
pick += [pk[len(pk) // 2], pk[-1]] if pk else []

fig, ax = plt.subplots(len(pick), 3, figsize=(10, 3.2 * len(pick)), squeeze=False)
for i, k in enumerate(pick):
    p = D.paths(ROOT, k)
    x, y = D.read_s1(p['S1Hand'], CLIP), D.read_label(p['LabelHand'])
    ax[i, 0].imshow(x[0], cmap='gray', vmin=-25, vmax=0); ax[i, 0].set_title(f'{k}  VV (dB)')
    ax[i, 1].imshow(x[1], cmap='gray', vmin=-32, vmax=-5); ax[i, 1].set_title('VH (dB)')
    lab = np.ma.masked_less(y, 0)
    ax[i, 2].imshow(np.where(y < 0, 0.5, 1.0), cmap='gray', vmin=0, vmax=1)
    ax[i, 2].imshow(np.ma.masked_not_equal(lab, 1), cmap='Blues', vmin=0, vmax=1.2)
    ax[i, 2].set_title(f'label: water {100 * water_frac(k):.0f} % (grey = no data)')
    for a in ax[i]:
        a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(f'{RES}/figures/data_samples.png', dpi=130); plt.show()

def water_vv(keys):
    out = []
    for k in keys:
        p = D.paths(ROOT, k)
        v = D.read_s1(p['S1Hand'], CLIP)[0][D.read_label(p['LabelHand']) == 1]
        out.append(v[np.isfinite(v)])
    return np.concatenate(out)
rng = np.random.default_rng(0)
sample = list(rng.choice(splits['train'], size=min(60, len(splits['train'])), replace=False))   # all events, not just the first
vv = {'train (60 random chips)': water_vv(sample), f'test_{HOLD.lower()} (all chips)': water_vv(pk)}
for s, v in vv.items():
    print(f'{s:28s} water pixels with VV above -15 dB: {100 * (v > -15).mean():.0f} %')
fig, a = plt.subplots(figsize=(7, 3.5))
for s, v in vv.items():
    a.hist(v, bins=80, range=(-40, 5), density=True, histtype='step', lw=1.5, label=s)
a.set_xlabel('VV (dB) of pixels labelled water'); a.legend(frameon=False); a.set_title('Water backscatter: training events vs Pakistan')
fig.tight_layout(); fig.savefig(f'{RES}/figures/water_vv_hist.png', dpi=130); plt.show()
""")

md("### Step 7: Data loader smoke test")
code(r"""
import torch
from torch.utils.data import DataLoader
ds = D.Sen1Floods11(ROOT, splits['train'], stats, augment=True, clip_db=CLIP)
xb, yb = next(iter(DataLoader(ds, batch_size=4, shuffle=True)))
print('batch x', tuple(xb.shape), xb.dtype, '| mean', xb.mean(dim=(0, 2, 3)).numpy().round(2), 'std', xb.std(dim=(0, 2, 3)).numpy().round(2))
print('batch y', tuple(yb.shape), yb.dtype, '| values', torch.unique(yb).tolist())
""")

md("### Step 8: Summary to send back")
code(r"""
pkey = f'test_{HOLD.lower()}'
print('chips:', report['chips_on_disk'], '| final split sizes:', report['final_counts'])
print(f'{HOLD} chips moved out of:', report['holdout_moved_from'], '-> test set of', len(splits[pkey]))
print('grid offset max (px):', f'{off.max():.2e}', '| S1 no-data share:', f'{100 * nan.mean():.2f} %')
print('problems:', len(problems), '| not in any split:', len(report['not_in_any_split']),
      '| missing on disk:', len(report['in_split_but_missing_on_disk']))
print('train normalisation mean/std (dB):', stats['mean'], stats['std'])
print('water fraction of valid pixels:', {s: v['water_fraction_of_valid'] for s, v in labels.items()})
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'language_info': {'name': 'python'},
               'colab': {'provenance': []}, 'accelerator': 'GPU'}
nbf.write(nb, 'notebooks/01_data.ipynb')
print('written', len(C), 'cells')
