"""Sen1Floods11 hand-labelled data: download, splits with a held-out event, normalisation, dataset.

Layout of the public bucket (v1.1):
  gs://sen1floods11/v1.1/data/flood_events/HandLabeled/{S1Hand,LabelHand,JRCWaterHand}/<Event>_<id>_<Layer>.tif
  gs://sen1floods11/v1.1/splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv

S1Hand: 2-band float32 (VV, VH) in dB, 512 x 512. LabelHand: -1 no data, 0 not water, 1 water.
"""
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
import requests

API = 'https://storage.googleapis.com/storage/v1/b/{bucket}/o'
MEDIA = 'https://storage.googleapis.com/{bucket}/{name}'
SPLITS = ('train', 'valid', 'test', 'bolivia')
CHIP = re.compile(r'(?P<event>[A-Za-z][A-Za-z-]*)_(?P<id>\d+)_')


# --------------------------------------------------------------------------- download
def list_bucket(bucket, prefix):
    """All object names under a prefix of a public GCS bucket (JSON API, no account needed)."""
    names, token = [], None
    while True:
        params = {'prefix': prefix, 'fields': 'items(name),nextPageToken', 'maxResults': 1000}
        if token:
            params['pageToken'] = token
        r = requests.get(API.format(bucket=bucket), params=params, timeout=60)
        r.raise_for_status()
        js = r.json()
        names += [it['name'] for it in js.get('items', [])]
        token = js.get('nextPageToken')
        if not token:
            return names


def _fetch(bucket, name, out):
    if os.path.exists(out) and os.path.getsize(out) > 0:
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with requests.get(MEDIA.format(bucket=bucket, name=name), stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = out + '.part'
        with open(tmp, 'wb') as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    os.replace(tmp, out)
    return out


def download(root, bucket='sen1floods11', version='v1.1', layers=('S1Hand', 'LabelHand', 'JRCWaterHand'),
             workers=16):
    """Download the hand-labelled layers and the split CSVs into root. Skips files already present."""
    jobs = []
    for layer in layers:
        prefix = f'{version}/data/flood_events/HandLabeled/{layer}/'
        for name in list_bucket(bucket, prefix):
            if name.endswith('.tif'):
                jobs.append((name, os.path.join(root, layer, os.path.basename(name))))
    for name in list_bucket(bucket, f'{version}/splits/flood_handlabeled/'):
        if name.endswith('.csv'):
            jobs.append((name, os.path.join(root, 'splits', os.path.basename(name))))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _fetch(bucket, *j), jobs))
    return Counter(os.path.basename(os.path.dirname(out)) for _, out in jobs)


# --------------------------------------------------------------------------- splits
def chip_key(text):
    """'Pakistan_43105_S1Hand.tif' or a full path -> ('Pakistan', 'Pakistan_43105')."""
    m = CHIP.search(os.path.basename(text.strip()))
    if not m:
        raise ValueError(f'not a Sen1Floods11 chip name: {text!r}')
    return m['event'], f"{m['event']}_{m['id']}"


def read_split_csv(path):
    keys = []
    with open(path, newline='') as f:
        for row in csv.reader(f):
            cells = [c for c in row if c.strip()]
            if cells:
                keys.append(chip_key(cells[0])[1])
    return keys


def build_splits(root, holdout='Pakistan'):
    """Official splits with every chip of the hold-out event moved to its own test set.

    Returns {'train', 'valid', 'test', 'bolivia', 'test_<holdout>'} -> sorted chip keys, plus a report.
    Chips present in S1Hand but in no official split are listed in the report, and hold-out chips
    among them are added to the hold-out test set.
    """
    official = {}
    for s in SPLITS:
        p = os.path.join(root, 'splits', f'flood_{s}_data.csv')
        if os.path.exists(p):
            official[s] = read_split_csv(p)
    if not official:
        raise FileNotFoundError(f'no split CSVs in {root}/splits')

    on_disk = sorted(chip_key(f)[1] for f in os.listdir(os.path.join(root, 'S1Hand')) if f.endswith('.tif'))
    in_split = {k for keys in official.values() for k in keys}
    dupes = [k for k, n in Counter(k for keys in official.values() for k in keys).items() if n > 1]

    hk = f'test_{holdout.lower()}'
    splits, moved = {hk: []}, Counter()
    for s, keys in official.items():
        splits[s] = []
        for k in keys:
            if k.split('_')[0] == holdout:
                splits[hk].append(k)
                moved[s] += 1
            else:
                splits[s].append(k)
    unsplit = sorted(set(on_disk) - in_split)
    splits[hk] += [k for k in unsplit if k.split('_')[0] == holdout]
    splits = {s: sorted(set(v)) for s, v in splits.items()}

    missing = sorted(set(in_split) - set(on_disk))
    report = {'official_counts': {s: len(v) for s, v in official.items()},
              'final_counts': {s: len(v) for s, v in splits.items()},
              'holdout_moved_from': dict(moved),
              'chips_on_disk': len(on_disk),
              'not_in_any_split': unsplit,
              'in_split_but_missing_on_disk': missing,
              'in_more_than_one_split': dupes}
    leak = [k for s in ('train', 'valid') for k in splits.get(s, []) if k.startswith(holdout + '_')]
    assert not leak, f'hold-out chips still in train/valid: {leak}'
    return splits, report


def events_table(splits):
    """Chip counts per event and split."""
    table = defaultdict(Counter)
    for s, keys in splits.items():
        for k in keys:
            table[k.split('_')[0]][s] += 1
    return {e: dict(c) for e, c in sorted(table.items())}


# --------------------------------------------------------------------------- reading
def paths(root, key):
    return {layer: os.path.join(root, layer, f'{key}_{layer}.tif') for layer in ('S1Hand', 'LabelHand', 'JRCWaterHand')}


def read_s1(path, clip_db=(-50.0, 5.0)):
    """(2, H, W) float32 VV/VH in dB, clipped to clip_db. Pixels without data stay NaN (+-inf becomes NaN)."""
    with rasterio.open(path) as src:
        a = src.read().astype(np.float32)
    a[~np.isfinite(a)] = np.nan
    return np.clip(a, *clip_db)


def read_label(path):
    """(H, W) int64 with -1 = ignore, 0 = not water, 1 = water."""
    with rasterio.open(path) as src:
        y = src.read(1)
    y = np.where(np.isin(y, (0, 1)), y, -1)
    return y.astype(np.int64)


def norm_stats(root, keys, clip_db=(-50.0, 5.0)):
    """Per-band mean and std over pixels with data in the given chips (use the training chips only)."""
    n, s, ss = np.zeros(2), np.zeros(2), np.zeros(2)
    for k in keys:
        a = read_s1(paths(root, k)['S1Hand'], clip_db).reshape(2, -1).astype(np.float64)
        ok = np.isfinite(a)
        n += ok.sum(1)
        s += np.where(ok, a, 0).sum(1)
        ss += np.where(ok, a ** 2, 0).sum(1)
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    return {'mean': mean.round(4).tolist(), 'std': std.round(4).tolist(), 'bands': ['VV', 'VH'], 'clip_db': list(clip_db)}


def label_stats(root, keys):
    """Pixel counts of water / not water / no data over the given chips."""
    c = Counter()
    for k in keys:
        y = read_label(paths(root, k)['LabelHand'])
        c['water'] += int((y == 1).sum())
        c['not_water'] += int((y == 0).sum())
        c['no_data'] += int((y == -1).sum())
    valid = c['water'] + c['not_water']
    c = dict(c)
    c['water_fraction_of_valid'] = round(c['water'] / valid, 4) if valid else None
    return c


def check_chips(root, keys, size=512, tol_px=0.01):
    """Shape, band count, grid and NaN checks.

    Returns (problems, info). Grids count as the same when the CRS matches and the S1 and label
    transforms differ by less than tol_px of a pixel (COG writers round coordinates slightly
    differently, so exact equality is too strict). info holds the largest grid offset per chip, in
    pixels, and the share of S1 pixels without data.
    """
    problems, info = [], {'grid_offset_px': {}, 's1_nan_fraction': {}}
    for k in keys:
        p = paths(root, k)
        gone = [layer for layer in ('S1Hand', 'LabelHand') if not os.path.exists(p[layer])]
        if gone:
            problems += [f'{k}: missing {layer}' for layer in gone]
            continue
        with rasterio.open(p['S1Hand']) as a, rasterio.open(p['LabelHand']) as b:
            if a.count != 2:
                problems.append(f'{k}: S1Hand has {a.count} bands')
            if (a.height, a.width) != (size, size) or (b.height, b.width) != (size, size):
                problems.append(f'{k}: size S1 {a.height}x{a.width}, label {b.height}x{b.width}')
            ta, tb = a.transform, b.transform
            px = max(abs(ta.a), abs(ta.e))
            off = max(abs(ta.c - tb.c), abs(ta.f - tb.f)) / px
            scale = max(abs(ta.a - tb.a) / abs(ta.a), abs(ta.e - tb.e) / abs(ta.e))
            info['grid_offset_px'][k] = off
            if a.crs != b.crs:
                problems.append(f'{k}: CRS differs ({a.crs} vs {b.crs})')
            if off > tol_px or scale * size > tol_px:
                problems.append(f'{k}: S1 and label grids differ by {off:.3f} px (scale {scale:.1e})')
            s1 = a.read()
            info['s1_nan_fraction'][k] = float((~np.isfinite(s1)).any(0).mean())
    return problems, info


# --------------------------------------------------------------------------- dataset
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:          # lets the data checks run without PyTorch
    torch, Dataset = None, object


class Sen1Floods11(Dataset):
    """Returns (x, y): x (2, 512, 512) float32 normalised VV/VH; y (512, 512) int64 with -1 = ignore."""

    def __init__(self, root, keys, stats, augment=False, clip_db=(-50.0, 5.0)):
        self.root, self.keys, self.augment, self.clip_db = root, list(keys), augment, clip_db
        self.mean = np.array(stats['mean'], np.float32)[:, None, None]
        self.std = np.array(stats['std'], np.float32)[:, None, None]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        p = paths(self.root, self.keys[i])
        x = (read_s1(p['S1Hand'], self.clip_db) - self.mean) / self.std
        y = read_label(p['LabelHand'])
        nodata = ~np.isfinite(x).all(0)
        x[:, nodata] = 0.0                 # = the training mean after normalisation
        y[nodata] = -1                     # no radar data: not scored, not learned
        if self.augment:
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
            if random.random() < 0.5:
                x, y = x[:, ::-1, :], y[::-1, :]
            k = random.randint(0, 3)
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
        x, y = np.ascontiguousarray(x, np.float32), np.ascontiguousarray(y, np.int64)
        if torch is not None:
            return torch.from_numpy(x), torch.from_numpy(y)
        return x, y


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)
