"""Evaluation step: score the finished U-Net and the fixed thresholds on the test chips.

Nothing is trained or chosen here. The probability cut comes from the valid chips and the dB thresholds
from the train chips. Pixels of all chips in a set are counted together. Pixels with label -1 are not counted.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

import data as D
import train as T

BRIGHT_DB = -15.0                        # open water is normally darker than this in VV (see step 1)


def load_model(path, settings, device):
    """The best model of step 2, with its probability cut and normalisation."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['settings'] != settings:
        raise ValueError('this model was trained with other settings than configs/default.yaml')
    model = T.make_model(settings, None)
    model.load_state_dict(ck['model'])
    return model.to(device).eval(), ck['cut'], ck['stats']


@torch.no_grad()
def predict(model, root, keys, stats, clip_db, device, batch=8, workers=2):
    """One probability bin (0 to T.BINS - 1) per pixel, for each chip: (chips, H, W)."""
    out = []
    for x, _ in DataLoader(D.Sen1Floods11(root, keys, stats, False, clip_db), batch, num_workers=workers):
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            z = model(x.to(device))[:, 0]
        out.append((torch.sigmoid(z.float()).cpu() * T.BINS).long().clamp(0, T.BINS - 1).to(torch.uint8).numpy())
    return np.concatenate(out)


def count(pred, y):
    """[tp, fp, fn, tn] over the labelled pixels."""
    ok, w = y >= 0, y == 1
    return np.array([(pred & w).sum(), (pred & ok & ~w).sum(), (~pred & w).sum(), (~pred & ok & ~w).sum()])


def score_set(root, keys, bins, cut, thresholds, clip_db):
    """Counts per chip for each method, and where the U-Net finds or misses the labelled water.

    thresholds: {name: (band, dB)}; the dB value 'per chip' means a new Otsu threshold for each chip.
    """
    cut_bin = int(round(cut * T.BINS))
    chips = {m: [] for m in ('U-Net', *thresholds)}
    found = {g: np.zeros(2, np.int64) for g in ('dark water', 'bright water', 'permanent water', 'flood water')}
    hists = np.zeros((2, T.BINS))
    for k, b in zip(keys, bins):
        p = D.paths(root, k)
        x, y = D.read_s1(p['S1Hand'], clip_db), D.read_label(p['LabelHand'])
        y[~np.isfinite(x).all(0)] = -1                      # no radar data: not scored, same as in training
        pred, w = b >= cut_bin, y == 1
        chips['U-Net'].append(count(pred, y))
        for name, (band, db) in thresholds.items():
            v = np.nan_to_num(x[band], nan=99.0)
            if db == 'per chip':
                c = T.otsu_cut(np.histogram(v[y >= 0], T.EDGES)[0])
                t = T.EDGES[c] if c is not None else -np.inf
            else:
                t = db
            chips[name].append(count(v < t, y))
        # share of labelled water found, by type of water
        jrc = D.read_label(p['JRCWaterHand']) == 1
        dark = x[0] <= BRIGHT_DB                            # NaN gives False, but NaN pixels are not in w
        for g, m in (('dark water', w & dark), ('bright water', w & ~dark),
                     ('permanent water', w & jrc), ('flood water', w & ~jrc)):
            found[g] += [(pred & m).sum(), m.sum()]
        for i, m in enumerate((w, y == 0)):
            hists[i] += np.bincount(b[m], minlength=T.BINS)
    return {m: np.array(c) for m, c in chips.items()}, found, hists


def iou(c):
    c = np.asarray(c, np.float64)
    d = c[..., 0] + c[..., 1] + c[..., 2]
    return np.divide(c[..., 0], d, out=np.full(d.shape, np.nan), where=d > 0)


def draws(chips, method, picks):
    """Pooled IoU for many random re-draws of the chips."""
    return iou(chips[method][picks].sum(1))


def intervals(chips, rival, n=5000, seed=42):
    """95 % ranges from re-drawing whole chips: IoU of each method, and U-Net minus the rival."""
    size = len(chips['U-Net'])
    picks = np.random.default_rng(seed).integers(0, size, (n, size))
    rng95 = lambda v: [round(float(q), 3) for q in np.nanpercentile(v, (2.5, 97.5))]
    out = {m: rng95(draws(chips, m, picks)) for m in chips}
    return out, rng95(draws(chips, 'U-Net', picks) - draws(chips, rival, picks))


def gap(chips_a, chips_b, method='U-Net', n=5000, seed=42):
    """IoU of set a minus set b, with its 95 % range."""
    r = np.random.default_rng(seed)
    d = [draws(c, method, r.integers(0, len(c[method]), (n, len(c[method])))) for c in (chips_a, chips_b)]
    v = d[0] - d[1]
    return (round(float(iou(chips_a[method].sum(0)) - iou(chips_b[method].sum(0))), 3),
            [round(float(q), 3) for q in np.nanpercentile(v, (2.5, 97.5))])
