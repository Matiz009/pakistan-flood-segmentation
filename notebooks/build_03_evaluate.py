"""Builds notebooks/03_evaluate.ipynb (run from the repo folder: python notebooks/build_03_evaluate.py)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 03 · Evaluation: does the model work on Pakistan?
**pakistan-flood-segmentation**, step 3 of 3 (data → training → evaluation). Author: Mati ul Rehman.

Scores the finished U-Net on three sets of chips it has never seen:
- **test**: other chips from the countries used in training
- **bolivia**: a flood event that is not in training
- **test_pakistan**: all 28 Pakistan chips, also not in training

**Nothing is changed after seeing these scores.** The probability cut was fixed on the validation chips and the thresholds on the train chips.

**Before you start:** open Runtime → Change runtime type → choose a GPU. The model file `unet_best.pt` from step 2 must be in your Google Drive folder `pakistan-flood-segmentation`.
""")

md("### Step 0: Get the code")
code(r"""
import os, sys, subprocess
REPO = 'https://github.com/Matiz009/pakistan-flood-segmentation'
if not os.path.exists('src/data.py'):                       # not inside the repo folder yet
    if not os.path.exists('pakistan-flood-segmentation'):
        subprocess.run(['git', 'clone', '-q', REPO], check=True)
    os.chdir('pakistan-flood-segmentation')
if not os.path.exists('src/train.py'):                      # a folder from before step 2 was published
    subprocess.run(['git', 'pull', '-q'], check=True)
if not os.path.exists('src/evaluate.py'):                   # not in the repo yet: use the copy in this notebook
    open('src/evaluate.py', 'w').write(EVAL_PY)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rasterio', 'pyyaml', 'segmentation-models-pytorch'], check=True)
if 'src' not in sys.path:
    sys.path.insert(0, 'src')
print('working in', os.getcwd())
""".replace('EVAL_PY', repr(open('src/evaluate.py').read())))

md("### Step 1: Settings and GPU check")
code(r"""
import json, time, yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import data as D
import train as T
import evaluate as E

CFG = yaml.safe_load(open('configs/default.yaml'))
ROOT, HOLD = CFG['data']['root'], CFG['data']['holdout_event']
CLIP, PK = tuple(CFG['data']['clip_db']), f'test_{HOLD.lower()}'
RES = CFG['results']['dir']; os.makedirs(f'{RES}/figures', exist_ok=True)
assert torch.cuda.is_available(), 'No GPU. Open Runtime > Change runtime type, choose a GPU, then run all cells again.'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAINED = json.load(open(f'{RES}/training_summary.json'))   # scores and thresholds of step 2
print('device:', device, '| best epoch in step 2:', TRAINED['best_epoch'], '| fixed cut:', TRAINED['probability_cut'])
""")

md("### Step 2: Load the model\nColab asks for permission to open your Google Drive, where step 2 saved the model.")
code(r"""
SAVE = 'checkpoints'
try:
    from google.colab import drive
    drive.mount('/content/drive')
    SAVE = '/content/drive/MyDrive/pakistan-flood-segmentation'
except Exception as e:
    print('Google Drive is not used:', type(e).__name__)
MODEL = f'{SAVE}/unet_best.pt'
assert os.path.exists(MODEL), f'{MODEL} not found. Use the same Google account as in step 2.'
model, cut, stats = E.load_model(MODEL, CFG['train'], device)
assert cut == TRAINED['probability_cut'], f"model cut {cut} differs from step 2 ({TRAINED['probability_cut']})"
print('model loaded | cut', cut)
""")

md("### Step 3: Download the data\nRadar chips, hand labels and the JRC permanent water layer. Files already here are skipped.")
code(r"""
t = time.time()
print(dict(D.download(ROOT, CFG['data']['bucket'], CFG['data']['version'], CFG['data']['layers'])), f'| {time.time() - t:.0f} s')
splits, report = D.build_splits(ROOT, HOLD)
expected = json.load(open(f'{RES}/data_summary.json'))['final_counts']
assert report['final_counts'] == expected, f"split changed: {report['final_counts']} but step 1 had {expected}"
print('split:', report['final_counts'])
""")

md("### Step 4: Check that this is the same model\nThe validation chips are scored again. The IoU must match step 2. If not, the notebook stops before any test chip is opened.")
code(r"""
thresholds = {}
for name, s in TRAINED['baselines_valid'].items():          # fixed in step 2, nothing new is chosen
    thresholds[name] = (0 if name.endswith('VV') else 1, s['threshold_db'])
RIVAL = max((n for n in thresholds if n.startswith('Best train')), key=lambda n: TRAINED['baselines_valid'][n]['iou'])

bins = E.predict(model, ROOT, splits['valid'], stats, CLIP, device)
valid_chips, _, _ = E.score_set(ROOT, splits['valid'], bins, cut, thresholds, CLIP)
again, before = float(E.iou(valid_chips['U-Net'].sum(0))), TRAINED['unet_valid_chosen_cut']['iou']
print(f'valid IoU now {again:.4f}, in step 2 {before:.4f} | rival to beat: {RIVAL}')
assert abs(again - before) < 0.003, 'the scores differ, so this is not the same model or data'
for n in thresholds:
    a, b = float(E.iou(valid_chips[n].sum(0))), TRAINED['baselines_valid'][n]['iou']
    assert abs(a - b) < 0.003, f'{n}: IoU {a:.4f} now, {b:.4f} in step 2'
""")

md(r"""
### Step 5: Score the test sets
The range in brackets shows how much the IoU changes when the chips are drawn again at random (95 % of 5,000 draws). Chips from one flood look alike, so the real uncertainty is larger than the range.
""")
code(r"""
SETS = ['test', 'bolivia', PK]
chips, found, hists, preds, out = {}, {}, {}, {}, {}
for s in SETS:
    preds[s] = E.predict(model, ROOT, splits[s], stats, CLIP, device)
    chips[s], found[s], hists[s] = E.score_set(ROOT, splits[s], preds[s], cut, thresholds, CLIP)
    ranges, lead = E.intervals(chips[s], RIVAL)
    out[s] = {'chips': len(splits[s]), 'methods': {m: {**T.scores(*c.sum(0)), 'iou_95': ranges[m]} for m, c in chips[s].items()},
              'unet_minus_rival_iou_95': lead}
    print(f"\n{s} ({len(splits[s])} chips)\n{'':28s}{'IoU':>7s}  {'95 % range':16s}{'F1':>7s}{'precision':>11s}{'recall':>8s}")
    for m, r in out[s]['methods'].items():
        print(f"{m:28s}{str(r['iou']):>7s}  {str(r['iou_95']):16s}{str(r['f1']):>7s}{str(r['precision']):>11s}{str(r['recall']):>8s}")
    print(f'U-Net minus "{RIVAL}": 95 % range {lead}')
drop, drop95 = E.gap(chips[PK], chips['test'])
print(f'\nPakistan minus test, U-Net IoU: {drop:+.3f}, 95 % range {drop95}')
""")

md("### Step 6: Scores by event\nThe test set mixes several floods. This shows whether Pakistan stands out or is one of many hard events.")
code(r"""
events = {}
print(f"{'event':14s}{'chips':>6s}{'U-Net IoU':>11s}{'rival IoU':>11s}")
for s in SETS:
    ev = np.array([k.split('_')[0] for k in splits[s]])
    for e in sorted(set(ev)):
        u, r = T.scores(*chips[s]['U-Net'][ev == e].sum(0)), T.scores(*chips[s][RIVAL][ev == e].sum(0))
        events[e] = {'set': s, 'chips': int((ev == e).sum()), 'unet': u, 'rival': r}
for e, r in sorted(events.items(), key=lambda t: -(t[1]['unet']['iou'] or 0)):
    print(f"{e:14s}{r['chips']:6d}{str(r['unet']['iou']):>11s}{str(r['rival']['iou']):>11s}")
""")

md(r"""
### Step 7: Which water does the U-Net miss?
The share of labelled water that the U-Net finds, for four types of water:
- **dark / bright water:** VV below / above −15 dB. Step 1 showed that Pakistan has more bright water.
- **permanent / flood water:** inside / outside the JRC permanent water layer. Flood water is what matters in a disaster.

The last line is **a check, not a result**: the best IoU possible if the cut were chosen on the test labels themselves. A large gain would mean that the cut is the problem and not the model.
""")
code(r"""
water = {}
print(f"{'':18s}" + ''.join(f'{s:>24s}' for s in SETS))
for g in found[PK]:
    water[g] = {s: {'recall': round(float(found[s][g][0] / found[s][g][1]), 4) if found[s][g][1] else None, 'pixels': int(found[s][g][1])} for s in SETS}
    total = {s: (found[s]['dark water'][1] + found[s]['bright water'][1]) or 1 for s in SETS}
    print(f'{g:18s}' + ''.join(f"{str(water[g][s]['recall']) + ' (' + format(found[s][g][1] / total[s], '.0%') + ' of water)':>24s}" for s in SETS))
best_possible = {}
for s in SETS:
    (c, r), _ = T.choose_threshold(hists[s])
    best_possible[s] = {'cut': c, 'iou': r['iou']}
print(f"{'check: best cut':18s}" + ''.join(f"{'IoU ' + str(best_possible[s]['iou']) + ' at ' + format(best_possible[s]['cut'], '.3f'):>24s}" for s in SETS))
""")

md("### Step 8: Chart of the scores")
code(r"""
names = {'test': 'Test\n(training countries)', 'bolivia': 'Bolivia\n(new event)', PK: 'Pakistan\n(new event)'}
fig, ax = plt.subplots(figsize=(7, 4))
for i, (m, col, lab) in enumerate((('U-Net', '#1f5f8b', 'U-Net'), (RIVAL, '#b8b8b8', 'best simple threshold'))):
    v = np.array([out[s]['methods'][m]['iou'] or 0 for s in SETS])
    r = np.array([out[s]['methods'][m]['iou_95'] for s in SETS], float)
    x = np.arange(len(SETS)) + (i - 0.5) * 0.36
    ax.bar(x, v, 0.34, color=col, label=lab)
    ax.errorbar(x, v, [np.clip(v - r[:, 0], 0, None), np.clip(r[:, 1] - v, 0, None)], fmt='none', ecolor='black', capsize=3, lw=1)
    for a, b, top in zip(x, v, r[:, 1]):
        ax.text(a, max(b, top) + 0.02, f'{b:.2f}', ha='center')
ax.set_xticks(range(len(SETS)), [f"{names[s]}\n{out[s]['chips']} chips" for s in SETS])
ax.set(ylabel='IoU of water', ylim=(0, 1.05), title='Scores on chips the model has never seen\n')
ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, ncols=2, loc='lower center', bbox_to_anchor=(0.5, 0.99))
fig.text(0.01, 0.01, 'Lines: 95 % range from re-drawing chips', fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{RES}/figures/test_scores.png', dpi=130); plt.show()
""")

md("### Step 9: Pakistan chips: worst, middle and best\nPicked by rank of the U-Net's IoU, from chips with at least 1 % water. They are not picked to look good.")
code(r"""
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
c = chips[PK]['U-Net']
share = (c[:, 0] + c[:, 2]) / np.maximum(c.sum(1), 1)
order = [i for i in np.argsort(E.iou(c)) if share[i] >= 0.01]
pick = [order[0], order[len(order) // 2], order[-1]]
cmap = ListedColormap(['#f4f4f4', '#1f5f8b', '#e08214', '#c2185b', '#9e9e9e'])
fig, ax = plt.subplots(3, 2, figsize=(8, 12))
for row, i, word in zip(ax, pick, ('worst', 'middle', 'best')):
    k = splits[PK][i]
    p = D.paths(ROOT, k)
    x, y = D.read_s1(p['S1Hand'], CLIP), D.read_label(p['LabelHand'])
    y[~np.isfinite(x).all(0)] = -1
    pr = preds[PK][i] >= round(cut * T.BINS)
    m = np.select([y < 0, pr & (y == 1), pr & (y == 0), ~pr & (y == 1)], [4, 1, 2, 3], 0)
    row[0].imshow(x[0], cmap='gray', vmin=-25, vmax=0); row[0].set_title(f'{word}: {k}, radar VV')
    row[1].imshow(m, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation='nearest'); row[1].set_title(f'U-Net, IoU {E.iou(c[i]):.2f}')
    for a in row:
        a.set_xticks([]); a.set_yticks([])
fig.legend(handles=[Patch(color=cmap(j), label=l) for j, l in ((1, 'water found'), (3, 'water missed'), (2, 'false alarm'), (4, 'not scored'))],
           loc='lower center', ncols=4, frameon=False)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{RES}/figures/pakistan_examples.png', dpi=110); plt.show()
""")

md("### Step 10: Save and download\nDownloads one small zip, `evaluation_results.zip`.")
code(r"""
import csv, zipfile
summary = {'probability_cut': cut, 'rival': RIVAL, 'valid_iou_again': round(again, 4), 'sets': out,
           'pakistan_minus_test_iou': drop, 'pakistan_minus_test_iou_95': drop95, 'events': events,
           'water_found': water, 'check_best_cut_on_test_labels': best_possible,
           'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'torch': torch.__version__}
D.save_json(summary, f'{RES}/evaluation_summary.json')
with open(f'{RES}/evaluation_chips.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['set', 'chip', 'method', 'tp', 'fp', 'fn', 'tn'])
    for s in SETS:
        for m in ('U-Net', RIVAL):
            w.writerows([s, k, m, *map(int, r)] for k, r in zip(splits[s], chips[s][m]))
files = [f'{RES}/evaluation_summary.json', f'{RES}/evaluation_chips.csv', f'{RES}/figures/test_scores.png', f'{RES}/figures/pakistan_examples.png']
with zipfile.ZipFile('evaluation_results.zip', 'w') as z:
    for f in files:
        z.write(f)
try:
    from google.colab import files as colab_files
    colab_files.download('evaluation_results.zip')
except ImportError:
    print('saved: evaluation_results.zip')
""")

md("### Step 11: Look at the two chips with the most errors\nAdded after the scores were known, to explain them. It changes no score.")
code(r"""
import rasterio
chips_to_see = ['Pakistan_740461', 'Pakistan_849790']      # most false alarms, most missed water
fig, ax = plt.subplots(2, 4, figsize=(18, 9.5))
for row, k in zip(ax, chips_to_see):
    p = D.paths(ROOT, k)
    s2 = f'{ROOT}/S2Hand/{k}_S2Hand.tif'
    D._fetch('sen1floods11', f'v1.1/data/flood_events/HandLabeled/S2Hand/{k}_S2Hand.tif', s2)
    with rasterio.open(s2) as f:
        rgb = np.clip(f.read([4, 3, 2]).transpose(1, 2, 0) / 3500, 0, 1)      # red, green, blue
    x, y = D.read_s1(p['S1Hand'], CLIP), D.read_label(p['LabelHand'])
    y[~np.isfinite(x).all(0)] = -1
    pr = preds[PK][splits[PK].index(k)] >= round(cut * T.BINS)
    m = np.select([y < 0, pr & (y == 1), pr & (y == 0), ~pr & (y == 1)], [4, 1, 2, 3], 0)
    row[0].imshow(rgb); row[0].set_title(f'{k}: satellite photo')
    row[1].imshow(x[0], cmap='gray', vmin=-25, vmax=0); row[1].set_title('radar VV')
    row[2].imshow(x[1], cmap='gray', vmin=-32, vmax=-5); row[2].set_title('radar VH')
    row[3].imshow(m, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation='nearest'); row[3].set_title('blue found, pink missed, orange false alarm')
    for a in row: a.axis('off')
fig.tight_layout(); fig.savefig(f'{RES}/figures/two_chips.png', dpi=80); plt.show()
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'language_info': {'name': 'python'},
               'colab': {'provenance': [], 'gpuType': 'T4'}, 'accelerator': 'GPU'}
nbf.write(nb, 'notebooks/03_evaluate.ipynb')
print('written', len(C), 'cells')
