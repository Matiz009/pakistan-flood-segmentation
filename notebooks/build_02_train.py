"""Builds notebooks/02_train.ipynb (run from the repo folder: python notebooks/build_02_train.py)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 02 · Training: threshold baselines and U-Net
**pakistan-flood-segmentation**, step 2 of 3 (data → training → evaluation). Author: Mati ul Rehman.

Trains a U-Net (ResNet-34 encoder) on Sentinel-1 VV/VH and compares it with simple radar thresholds. **Only train and validation chips are used.** The test sets, Pakistan included, stay closed until step 3, so no choice made here can favour them.

**Before you start:** in Colab open Runtime → Change runtime type → choose a GPU. Then run the cells from top to bottom.

**If Colab stops:** open the notebook again and run all cells. Training continues from the last save in your Google Drive (one save every 5 epochs).
""")

md("### Step 0: Get the code")
code(r"""
import os, sys, subprocess
REPO = 'https://github.com/Matiz009/pakistan-flood-segmentation'
if not os.path.exists('src/data.py'):                       # not inside the repo folder yet
    if not os.path.exists('pakistan-flood-segmentation'):
        subprocess.run(['git', 'clone', '-q', REPO], check=True)
    os.chdir('pakistan-flood-segmentation')
if not os.path.exists('src/train.py'):                      # not in the repo yet: use the copy in this notebook
    open('src/train.py', 'w').write(TRAIN_PY)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rasterio', 'pyyaml', 'segmentation-models-pytorch'], check=True)
if 'src' not in sys.path:
    sys.path.insert(0, 'src')
print('working in', os.getcwd())
""".replace('TRAIN_PY', repr(open('src/train.py').read())))

md("### Step 1: Settings and GPU check")
code(r"""
import csv, json, time, yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
import data as D
import train as T

CFG = yaml.safe_load(open('configs/default.yaml'))
ROOT, HOLD = CFG['data']['root'], CFG['data']['holdout_event']
CLIP = tuple(CFG['data']['clip_db'])
RES = CFG['results']['dir']; os.makedirs(f'{RES}/figures', exist_ok=True)
assert torch.cuda.is_available(), 'No GPU. Open Runtime > Change runtime type, choose a GPU, then run all cells again.'
print('GPU:', torch.cuda.get_device_name(0))
print('training settings:', CFG['train'])
""")

md(r"""
### Step 2: Where to save
Colab deletes its files when a session ends, so the model is saved in your Google Drive, in the folder `pakistan-flood-segmentation`. Colab asks for your permission. If you say no, training still works, but a stopped session starts again from zero.
""")
code(r"""
SAVE = 'checkpoints'
try:
    from google.colab import drive
    drive.mount('/content/drive')
    SAVE = '/content/drive/MyDrive/pakistan-flood-segmentation'
except Exception as e:
    print('Google Drive is not used:', type(e).__name__)
os.makedirs(SAVE, exist_ok=True)
CKPT = f'{SAVE}/unet_resnet34.pt'
print('model file:', CKPT, '| found an earlier save:', os.path.exists(CKPT))
""")

md("### Step 3: Download the data\nRadar chips and hand labels. Files already here are skipped.")
code(r"""
t = time.time()
print(dict(D.download(ROOT, CFG['data']['bucket'], CFG['data']['version'], ('S1Hand', 'LabelHand'))), f'| {time.time() - t:.0f} s')
""")

md("### Step 4: Same split as step 1\nThe split must match the one from the data step. The cell stops if it does not, or if a Pakistan chip is in train or validation.")
code(r"""
splits, report = D.build_splits(ROOT, HOLD)
stats = json.load(open(f'{RES}/norm_stats.json'))           # computed in step 1 from the train chips only
expected = json.load(open(f'{RES}/data_summary.json'))['final_counts']
assert report['final_counts'] == expected, f"split changed: {report['final_counts']} but step 1 had {expected}"
assert not report['in_split_but_missing_on_disk'], 'some chips are missing: run step 3 again'
print('split:', report['final_counts'])
print('normalisation:', stats['mean'], stats['std'])
""")

md(r"""
### Step 5: Baselines
Water usually looks dark to radar, so the simplest flood map calls every dark pixel water. Three ways to choose "dark":
- **Otsu, one threshold:** found on the train chips without labels, used for all chips.
- **Otsu, per chip:** a new threshold for each chip.
- **Best train threshold:** the threshold that scores best on the train labels. This is the strongest simple rival.

The U-Net is only worth using if it beats these.
""")
code(r"""
base = T.baselines(ROOT, splits['train'], splits['valid'], CLIP)
def show(name, s):
    print(f"{name:32s} {str(s.get('threshold_db', '')):>9s}  " + '  '.join(f"{str(s[k]):>9s}" for k in ('iou', 'f1', 'precision', 'recall')))
print(f"{'valid chips':32s} {'cut (dB)':>9s}  " + '  '.join(f'{k:>9s}' for k in ('IoU', 'F1', 'precision', 'recall')))
for name, s in base.items():
    show(name, s)
""")

md(r"""
### Step 6: Train the U-Net
One line is printed after each epoch. The epoch with the best validation IoU is kept. If this cell stops for any reason, run it again.
""")
code(r"""
model, history, best, valid_loader, device, pos_weight = T.fit(CFG['train'], ROOT, splits, stats, CLIP, CKPT, holdout=HOLD)
print(f"\nbest epoch: {best['epoch']} with valid IoU {best['iou']} | water weight in the loss: {pos_weight:.2f}")
""")

md(r"""
### Step 7: Choose the probability cut
The U-Net gives each pixel a water probability. The cut that gives the best IoU on the validation chips is chosen here and **fixed for all later tests**. Because the epoch and the cut are both chosen on these chips, this score is a little too good. The honest score comes from the test sets in step 3.
""")
code(r"""
hists = T.prob_hists(model, valid_loader, device)
at_half = T.scores_from_hists(hists[0], hists[1], T.BINS // 2, False)
(cut, at_cut), curve = T.choose_threshold(hists)
show('U-Net, cut 0.50', at_half)
show(f'U-Net, cut {cut:.3f}', at_cut)
top = max(base, key=lambda k: base[k]['iou'] or 0)
show('best baseline: ' + top, base[top])
""")

md("### Step 8: Save the results")
code(r"""
with open(f'{RES}/training_history.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
summary = {'scored_on': 'valid chips only; test sets not opened', 'settings': CFG['train'], 'pos_weight': round(pos_weight, 3),
           'epochs_run': len(history), 'best_epoch': best['epoch'], 'probability_cut': cut,
           'unet_valid_cut_0.5': at_half, 'unet_valid_chosen_cut': at_cut, 'baselines_valid': base,
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', 'torch': torch.__version__}
D.save_json(summary, f'{RES}/training_summary.json')
# small file with only the best model, for step 3
torch.save({'model': best['model'], 'cut': cut, 'stats': stats, 'settings': CFG['train'], 'epoch': best['epoch']}, f'{SAVE}/unet_best.pt')

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ep = [h['epoch'] for h in history]
ax[0].plot(ep, [h['train_loss'] for h in history]); ax[0].set(xlabel='epoch', ylabel='training loss')
ax[1].plot(ep, [h['valid_iou'] or 0 for h in history], label='U-Net')
ax[1].axhline(base[top]['iou'] or 0, ls='--', color='0.4', label='best threshold baseline')
ax[1].plot(best['epoch'], best['iou'], 'o', color='C0')
ax[1].set(xlabel='epoch', ylabel='validation IoU', ylim=(0, 1)); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(f'{RES}/figures/training_curves.png', dpi=130); plt.show()
""")

md("### Step 9: Look at three validation chips\nThe chips with little, medium and much water, chosen by the label and not by how well the model did.")
code(r"""
def water_share(k):
    y = D.read_label(D.paths(ROOT, k)['LabelHand'])
    return (y == 1).sum() / max((y >= 0).sum(), 1)
ranked = sorted((k for k in splits['valid'] if water_share(k) > 0.01), key=water_share)
pick = [ranked[int(q * (len(ranked) - 1))] for q in (0.1, 0.5, 0.9)]
ds = D.Sen1Floods11(ROOT, pick, stats, False, CLIP)
model.eval()
fig, ax = plt.subplots(len(pick), 3, figsize=(10, 3.4 * len(pick)), squeeze=False)
for i, k in enumerate(pick):
    x, y = ds[i]
    with torch.no_grad():
        p = torch.sigmoid(model(x[None].to(device))[0, 0].float()).cpu().numpy()
    y, vv = y.numpy(), D.read_s1(D.paths(ROOT, k)['S1Hand'], CLIP)[0]
    panels = [(vv, 'gray', -25, 0, f'{k}: radar VV'), (np.ma.masked_less(y, 0), 'Blues', 0, 1, 'hand label'),
              (np.ma.masked_where(y < 0, p >= cut), 'Blues', 0, 1, 'U-Net')]
    for a, (im, cm, lo, hi, title) in zip(ax[i], panels):
        a.set_facecolor('0.7'); a.imshow(im, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest'); a.set_title(title); a.set_xticks([]); a.set_yticks([])
fig.suptitle('Blue = water, white = not water, grey = not scored', y=1.0)
fig.tight_layout(); fig.savefig(f'{RES}/figures/valid_examples.png', dpi=110); plt.show()
""")

md("### Step 10: Download the results\nDownloads one small zip, `training_results.zip`. The model stays in your Google Drive.")
code(r"""
import zipfile
files = [f'{RES}/training_history.csv', f'{RES}/training_summary.json', f'{RES}/figures/training_curves.png', f'{RES}/figures/valid_examples.png']
with zipfile.ZipFile('training_results.zip', 'w') as z:
    for f in files:
        z.write(f)
print(json.dumps(summary, indent=1))
try:
    from google.colab import files as colab_files
    colab_files.download('training_results.zip')
except ImportError:
    print('saved: training_results.zip')
""")

nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}, 'language_info': {'name': 'python'},
               'colab': {'provenance': [], 'gpuType': 'T4'}, 'accelerator': 'GPU'}
nbf.write(nb, 'notebooks/02_train.ipynb')
print('written', len(C), 'cells')
