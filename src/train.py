"""Training step: threshold baselines, U-Net, loss, scores, and a training loop that can resume.

Only the train and valid chips are used here. The test sets, Pakistan included, stay closed until step 3.
All scores are pooled: pixels of all chips are counted together. Pixels with label -1 are never counted.
"""
import copy
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data as D


# --------------------------------------------------------------------------- scores
def scores(tp, fp, fn, tn):
    """IoU, F1, precision and recall of the water class. None = cannot be computed."""
    div = lambda a, b: round(float(a / b), 4) if b else None
    return {'iou': div(tp, tp + fp + fn), 'f1': div(2 * tp, 2 * tp + fp + fn),
            'precision': div(tp, tp + fp), 'recall': div(tp, tp + fn),
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)}


def scores_from_hists(water, other, cut, water_is_low):
    """Scores when bins below `cut` (water_is_low) or from `cut` up (not water_is_low) are called water."""
    lo_w, hi_w, lo_o, hi_o = water[:cut].sum(), water[cut:].sum(), other[:cut].sum(), other[cut:].sum()
    return scores(lo_w, lo_o, hi_w, hi_o) if water_is_low else scores(hi_w, hi_o, lo_w, lo_o)


# --------------------------------------------------------------------------- threshold baselines
EDGES = np.linspace(-50, 5, 551)        # dB bins, 0.1 dB wide


def otsu_cut(hist):
    """Otsu's method: the bin edge that best splits a histogram into two groups."""
    h = hist.astype(np.float64)
    mid = np.arange(len(h)) + 0.5
    w0 = np.cumsum(h)[:-1]
    w1 = h.sum() - w0
    m0 = np.cumsum(h * mid)[:-1]
    m1 = (h * mid).sum() - m0
    ok = (w0 > 0) & (w1 > 0)
    if not ok.any():
        return None
    between = np.zeros_like(w0)
    between[ok] = w0[ok] * w1[ok] * (m0[ok] / w0[ok] - m1[ok] / w1[ok]) ** 2
    return int(between.argmax()) + 1


def db_hists(root, keys, band, clip_db):
    """Per chip: dB histograms of (water pixels, other pixels), for pixels with radar data and a label."""
    out = []
    for k in keys:
        p = D.paths(root, k)
        x, y = D.read_s1(p['S1Hand'], clip_db), D.read_label(p['LabelHand'])
        ok = np.isfinite(x).all(0)
        out.append(tuple(np.histogram(x[band][ok & (y == c)], EDGES)[0] for c in (1, 0)))
    return np.array(out)                 # (chips, 2, bins)


def baselines(root, train_keys, valid_keys, clip_db):
    """Three simple methods, set up on the train chips and scored on the valid chips. Water = dark in radar."""
    res = {}
    for band, name in enumerate(('VV', 'VH')):
        tr, va = db_hists(root, train_keys, band, clip_db), db_hists(root, valid_keys, band, clip_db)
        water, other = va.sum(0)
        # 1. one Otsu threshold for all chips, found on the train chips without using labels
        cut = otsu_cut(tr.sum((0, 1)))
        res[f'Otsu, one threshold, {name}'] = {'threshold_db': round(float(EDGES[cut]), 1),
                                               **scores_from_hists(water, other, cut, True)}
        # 2. a new Otsu threshold for every chip
        c = np.zeros(4)
        for w, o in va:
            cut = otsu_cut(w + o)
            if cut is None:              # chip with no usable pixels
                continue
            c += [w[:cut].sum(), o[:cut].sum(), w[cut:].sum(), o[cut:].sum()]
        res[f'Otsu, per chip, {name}'] = {'threshold_db': 'per chip', **scores(*c)}
        # 3. the threshold with the best IoU on the train labels: the strongest simple rival
        water_t, other_t = tr.sum(0)
        best = max(range(1, len(EDGES) - 1), key=lambda i: scores_from_hists(water_t, other_t, i, True)['iou'] or 0)
        res[f'Best train threshold, {name}'] = {'threshold_db': round(float(EDGES[best]), 1),
                                                **scores_from_hists(water, other, best, True)}
    return res


# --------------------------------------------------------------------------- model and loss
def make_model(cfg, weights='imagenet'):
    import segmentation_models_pytorch as smp
    return smp.Unet(cfg['encoder'], encoder_weights=weights, in_channels=cfg['in_channels'], classes=1)


def auto_pos_weight(root, keys, clip_db):
    """Other pixels / water pixels in the train chips, so that rare water counts as much as the rest."""
    h = db_hists(root, keys, 0, clip_db).sum((0, 2))
    return float(h[1] / h[0])


def loss_fn(logits, y, pos_weight, dice_weight):
    """dice_weight * Dice + (1 - dice_weight) * weighted BCE, over the labelled pixels only."""
    logits, ok = logits.float(), (y >= 0).float()
    t = (y == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction='none',
                                             pos_weight=torch.tensor(pos_weight, device=logits.device))
    bce = (bce * ok).sum() / ok.sum().clamp(min=1)
    p = torch.sigmoid(logits) * ok
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * ok).sum() + 1)
    return dice_weight * dice + (1 - dice_weight) * bce


# --------------------------------------------------------------------------- training
BINS = 200                               # probability bins, 0.005 wide


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def prob_hists(model, loader, device):
    """Histograms of the predicted water probability for (water pixels, other pixels)."""
    model.eval()
    h = torch.zeros(2, BINS, dtype=torch.float64)
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            z = model(x.to(device))[:, 0]
        b = (torch.sigmoid(z.float()).cpu() * BINS).long().clamp(0, BINS - 1)
        for i, c in enumerate((1, 0)):
            h[i] += torch.bincount(b[y == c], minlength=BINS)
    return h.numpy()


def cpu_copy(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def fit(cfg, root, splits, stats, clip_db, ckpt_path, weights='imagenet', save_every=5, workers=2, holdout='Pakistan'):
    """Train the U-Net and keep the epoch with the best valid IoU. Run it again to continue after a stop."""
    leak = [k for s in ('train', 'valid') for k in splits[s] if k.startswith(holdout + '_')]
    assert not leak, f'hold-out chips in train/valid: {leak}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(cfg['seed'])
    tr = DataLoader(D.Sen1Floods11(root, splits['train'], stats, True, clip_db), cfg['batch_size'], shuffle=True,
                    drop_last=True, num_workers=workers, pin_memory=device.type == 'cuda')
    va = DataLoader(D.Sen1Floods11(root, splits['valid'], stats, False, clip_db), cfg['batch_size'],
                    num_workers=workers, pin_memory=device.type == 'cuda')
    pw = auto_pos_weight(root, splits['train'], clip_db) if cfg['pos_weight'] == 'auto' else float(cfg['pos_weight'])

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False) if os.path.exists(ckpt_path) else None
    if ck and ck['cfg'] != cfg:
        raise ValueError(f'{ckpt_path} was made with other settings. Rename or delete it, then run again.')
    model = make_model(cfg, None if ck else weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg['epochs'])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
    start, history, best = 0, [], {'iou': -1.0, 'epoch': 0, 'model': None}
    if ck:
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
        start, history, best = ck['epoch'], ck['history'], ck['best']
        set_seed(cfg['seed'] + start)    # new shuffles after a restart, not the first ones again
        print(f'continuing after epoch {start}')

    for epoch in range(start + 1, cfg['epochs'] + 1):
        t0, total, n = time.time(), 0.0, 0
        model.train()
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                z = model(x)[:, 0]
            loss = loss_fn(z, y, pw, cfg['dice_weight'])
            if not torch.isfinite(loss):
                raise RuntimeError(f'loss is {loss.item()} in epoch {epoch}: try a lower learning rate')
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            total += loss.item(); n += 1
        lr = opt.param_groups[0]['lr']
        sched.step()
        h = prob_hists(model, va, device)
        s = scores_from_hists(h[0], h[1], BINS // 2, False)          # water = probability 0.5 or more
        history.append({'epoch': epoch, 'lr': lr, 'train_loss': round(total / n, 4),
                        **{f'valid_{k}': s[k] for k in ('iou', 'f1', 'precision', 'recall')},
                        'seconds': round(time.time() - t0, 1)})
        better = (s['iou'] or 0) > best['iou']
        if better:
            best = {'iou': s['iou'] or 0, 'epoch': epoch, 'model': cpu_copy(model.state_dict())}
        print(f"epoch {epoch:3d}  loss {total / n:.4f}  valid IoU {s['iou']}  precision {s['precision']}  "
              f"recall {s['recall']}  {time.time() - t0:.0f} s{'  <- best' if better else ''}", flush=True)
        if epoch % save_every == 0 or epoch == cfg['epochs']:
            os.makedirs(os.path.dirname(ckpt_path) or '.', exist_ok=True)
            torch.save({'cfg': copy.deepcopy(cfg), 'epoch': epoch, 'model': model.state_dict(), 'opt': opt.state_dict(),
                        'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'history': history, 'best': best},
                       ckpt_path + '.part')
            os.replace(ckpt_path + '.part', ckpt_path)               # never leaves a half-written file

    model.load_state_dict(best['model'])
    return model, history, best, va, device, pw


def choose_threshold(h):
    """The probability cut with the best IoU on the valid chips (0.05 to 0.95)."""
    cuts = range(BINS // 20, BINS - BINS // 20 + 1)
    curve = [(c / BINS, scores_from_hists(h[0], h[1], c, False)) for c in cuts]
    return max(curve, key=lambda r: r[1]['iou'] or 0), curve
