import os
from PIL import Image
import numpy as np
from collections import Counter

BASE = os.path.join(os.path.dirname(__file__), '..', 'Offroad_Segmentation_Training_Dataset', 'Offroad_Segmentation_Training_Dataset')
train_masks = os.path.join(BASE, 'train', 'Segmentation')
val_masks = os.path.join(BASE, 'val', 'Segmentation')

# mapping from raw pixel values to train IDs (same as scripts)
value_map = {
    0: 0,
    100: 1,
    200: 2,
    300: 3,
    500: 4,
    550: 5,
    700: 6,
    800: 7,
    7100: 8,
    10000:9
}

# reverse map for reporting
rev_map = {v:k for k,v in value_map.items()}

def count_dir(path):
    files = [f for f in os.listdir(path) if f.lower().endswith('.png')]
    total_pixels = 0
    counter = Counter()
    for f in files:
        arr = np.array(Image.open(os.path.join(path, f)))
        if arr.ndim==3:
            arr = arr[:,:,0]
        uniques, counts = np.unique(arr, return_counts=True)
        for u,c in zip(uniques, counts):
            counter[int(u)] += int(c)
        total_pixels += arr.size
    return total_pixels, counter, len(files)

for split, path in [('train', train_masks), ('val', val_masks)]:
    if not os.path.isdir(path):
        print(f'Path missing: {path}')
        continue
    total_pixels, counter, nfiles = count_dir(path)
    print(f'\nSplit: {split}  files: {nfiles}  total_pixels: {total_pixels}')
    mapped = {value_map.get(k,'UNK'):v for k,v in counter.items()}
    for raw_val in sorted(counter.keys())[:20]:
        mapped_id = value_map.get(raw_val,'UNK')
        print(f'  raw {raw_val:6} -> id {mapped_id:3}  pixels {counter[raw_val]:10}  frac {counter[raw_val]/total_pixels:.6f}')
    print('\nMapped summary (train IDs):')
    s = {}
    for raw, cnt in counter.items():
        mid = value_map.get(raw,'UNK')
        s[mid] = s.get(mid,0) + cnt
    for mid in sorted(s.keys()):
        print(f'  id {mid:3} pixels {s[mid]:10} frac {s[mid]/total_pixels:.6f}')
