"""Check whether training helped, using the exposure loss on whole images.

For each scene it compares the model's exposure loss with three simple answers:
  copy bright  = the loss if the result was just the bright photo
  copy dark    = the loss if the result was just the dark photo
  best         = the lowest loss any result could get on this pair

Example:
    python check_mef.py --dataset_path datasets/sice_small --weights pretrained_mef/mef_epoch_1.pth
"""
import argparse
import os

import torch
from PIL import Image
from torchvision import transforms

from models.common import RGB2YCrCb, clamp, exposure_weights
from models.fusion_model import PIAFusion

to_tensor = transforms.ToTensor()


def load_y(path):
    """Load a photo and keep only its brightness, shaped (1, 1, height, width)."""
    y, _, _ = RGB2YCrCb(to_tensor(Image.open(path).convert('RGB')))
    return y[None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_path', default='datasets/sice_small')
    p.add_argument('--weights', default='pretrained_mef/mef_epoch_1.pth')
    p.add_argument('--sigma', type=float, default=0.2)
    p.add_argument('--n', type=int, default=20, help='how many scenes')
    a = p.parse_args()

    model = PIAFusion()
    model.load_state_dict(torch.load(a.weights, map_location='cpu'))
    model.eval()

    names = sorted(os.listdir(os.path.join(a.dataset_path, 'Inf')), key=lambda s: (len(s), s))[:a.n]
    columns = ['dark Y', 'bright Y', 'result Y', 'model', 'copy bright', 'copy dark', 'best']
    print('scene'.ljust(10) + ''.join(c.rjust(13) for c in columns))

    rows = []
    for name in names:
        dark = load_y(os.path.join(a.dataset_path, 'Inf', name))
        bright = load_y(os.path.join(a.dataset_path, 'Vis', name))
        w_dark, w_bright = exposure_weights([dark, bright], sigma=a.sigma)

        with torch.no_grad():
            fused = clamp(model(bright, dark))

        def exposure_loss(result):
            return (w_dark * (result - dark).abs() + w_bright * (result - bright).abs()).mean().item()

        # The best result copies whichever photo is trusted more, pixel by pixel.
        best = torch.where(w_dark > w_bright, dark, bright)
        rows.append([dark.mean().item(), bright.mean().item(), fused.mean().item(),
                     exposure_loss(fused), exposure_loss(bright), exposure_loss(dark), exposure_loss(best)])
        print(name.ljust(10) + ''.join(f'{v:13.3f}' for v in rows[-1]))

    average = [sum(column) / len(rows) for column in zip(*rows)]
    print('AVERAGE'.ljust(10) + ''.join(f'{v:13.3f}' for v in average))


if __name__ == '__main__':
    main()
