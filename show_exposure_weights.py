"""
Look at the exposure-quality weight maps for a dark + bright photo of the same scene.

Two ways to run it:
  1) With your own pair of photos:
       python show_exposure_weights.py --dark path/to/dark.jpg --bright path/to/bright.jpg
  2) With one normal photo, turned into a fake dark + bright pair:
       python show_exposure_weights.py --make_from test_data/MSRS/Vis/00537D.png

Results go to results/exposure_weights/:
  dark.png, bright.png         the two inputs
  dark_weight.png              white = trust the dark photo here, black = don't
  bright_weight.png            the same for the bright photo (the two add up to white)
  simple_blend.png             each pixel mixed using the weights (a hand-made baseline, no network)
"""
import argparse
import os

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from models.common import RGB2YCrCb, clamp, exposure_weights

to_tensor = transforms.ToTensor()   # photo -> numbers between 0 and 1, shape (3, H, W)
to_pil = transforms.ToPILImage()    # numbers -> photo again


def load(path, max_side):
    img = Image.open(path).convert('RGB')
    img.thumbnail((max_side, max_side))  # shrink so it runs fast on a laptop
    return to_tensor(img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dark', help='under-exposed photo')
    p.add_argument('--bright', help='over-exposed photo')
    p.add_argument('--make_from', help='one normal photo to turn into a fake dark + bright pair')
    p.add_argument('--out', default='results/exposure_weights')
    p.add_argument('--max_side', type=int, default=600)
    p.add_argument('--sigma', type=float, default=0.2, help='how strict "well exposed" is; smaller = stricter')
    a = p.parse_args()

    if a.make_from:
        normal = load(a.make_from, a.max_side)
        dark = clamp(normal * 0.25)    # like turning the exposure down
        bright = clamp(normal * 3.0)   # like turning it up: bright areas burn out to white
    elif a.dark and a.bright:
        dark = load(a.dark, a.max_side)
        bright = load(a.bright, a.max_side)
        if bright.shape != dark.shape:
            bright = TF.resize(bright, list(dark.shape[1:]))
    else:
        p.error('give either --make_from, or both --dark and --bright')

    # Only the brightness (Y) decides how well exposed a pixel is.
    y_dark, _, _ = RGB2YCrCb(dark)
    y_bright, _, _ = RGB2YCrCb(bright)

    w_dark, w_bright = exposure_weights([y_dark, y_bright], sigma=a.sigma)

    # Hand-made fusion: at each pixel, mix the two photos using the weights.
    simple_blend = clamp(w_dark * dark + w_bright * bright)

    os.makedirs(a.out, exist_ok=True)
    to_pil(dark).save(os.path.join(a.out, 'dark.png'))
    to_pil(bright).save(os.path.join(a.out, 'bright.png'))
    to_pil(w_dark).save(os.path.join(a.out, 'dark_weight.png'))
    to_pil(w_bright).save(os.path.join(a.out, 'bright_weight.png'))
    to_pil(simple_blend).save(os.path.join(a.out, 'simple_blend.png'))

    print(f'Average trust in the dark photo:   {w_dark.mean().item():.2f}')
    print(f'Average trust in the bright photo: {w_bright.mean().item():.2f}')
    print(f'Saved 5 images to {a.out}')


if __name__ == '__main__':
    main()
