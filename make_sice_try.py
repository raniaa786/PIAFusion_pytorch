"""Make a small SICE test set that the UNCHANGED PIAFusion test script can read.

For each scene it picks the darkest and the brightest photo, shrinks them,
and saves them with the same name into:
    <out>/Inf   <- dark (under-exposed) photo   (the script reads it in black and white)
    <out>/Vis   <- bright (over-exposed) photo  (colour is taken from this one)
This is only a quick "before" baseline, not the real method.

Example:
    python make_sice_try.py --sice_dir "C:/Users/rmali/data/SICE/Dataset_Part1" --out test_data/SICE_try --n 5
"""
import argparse
import os

import numpy as np
from PIL import Image

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def load_small(path, max_side):
    img = Image.open(path).convert('RGB')
    img.thumbnail((max_side, max_side))  # keeps the shape, only shrinks
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sice_dir', required=True, help='folder that holds the numbered scene folders')
    p.add_argument('--out', default='test_data/SICE_try')
    p.add_argument('--n', type=int, default=5, help='how many scenes')
    p.add_argument('--max_side', type=int, default=600, help='longest side in pixels after shrinking')
    a = p.parse_args()

    scenes = [d for d in os.listdir(a.sice_dir)
              if os.path.isdir(os.path.join(a.sice_dir, d)) and d.lower() != 'label']
    scenes.sort(key=lambda s: (len(s), s))  # 1, 2, ..., 10 (not 1, 10, 2)

    os.makedirs(os.path.join(a.out, 'Inf'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'Vis'), exist_ok=True)

    done = 0
    for s in scenes:
        folder = os.path.join(a.sice_dir, s)
        files = [f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)]
        if len(files) < 2:
            continue
        imgs = [load_small(os.path.join(folder, f), a.max_side) for f in files]
        brightness = [np.asarray(im.convert('L')).mean() for im in imgs]
        dark = imgs[int(np.argmin(brightness))]
        bright = imgs[int(np.argmax(brightness))]
        if dark.size != bright.size:
            bright = bright.resize(dark.size)
        name = f'{s}.png'
        dark.save(os.path.join(a.out, 'Inf', name))
        bright.save(os.path.join(a.out, 'Vis', name))
        print(f'scene {s}: {len(files)} photos, saved darkest + brightest as {name}')
        done += 1
        if done == a.n:
            break

    print(f'Done: {done} scenes in {a.out}')


if __name__ == '__main__':
    main()
