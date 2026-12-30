"""Fuse dark + bright pairs with a trained model, taking COLOUR FROM BOTH photos.

--colour new (default): brightens each photo's colour in step with the brightness, so it doesn't look grey
--colour old: the first method, kept so earlier results can be repeated

Example:
    python test_mef.py --dataset_path test_data/SICE_try --weights pretrained_mef_v2/mef_epoch_1.pth --save_path results/SICE_v2
"""
import argparse
import os

import torch
from PIL import Image
from torchvision import transforms

from models.common import RGB2YCrCb, YCrCb2RGB, clamp, exposure_weights
from models.fusion_model import PIAFusion
from train_mef_v2 import smooth

to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def mix_colour(c_dark, c_bright):
    """A colour value of 0.5 means 'no colour' (grey). Trust the photo with the stronger colour more."""
    strength_dark = (c_dark - 0.5).abs() + 1e-6
    strength_bright = (c_bright - 0.5).abs() + 1e-6
    return (strength_dark * c_dark + strength_bright * c_bright) / (strength_dark + strength_bright)


def add_colour(fused, photos, brightness):
    """Put colour back into the fused brightness, using both photos."""
    weights = exposure_weights(brightness, sigma=0.2)
    result = fused
    for photo, y, w in zip(photos, brightness, weights):
        colour = photo - y  # what is left when brightness is removed
        # A dark photo has weak colour because it is dark. If the result is 3x brighter, its colour should be 3x too.
        scale = ((fused + 0.02) / (y + 0.02)).clamp(max=4)  # the limit stops noise in black areas blowing up
        result = result + smooth(w[None], 11)[0] * scale * colour
    return clamp(result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_path', default='test_data/SICE_try')
    p.add_argument('--weights', default='pretrained_mef_v2/mef_epoch_1.pth')
    p.add_argument('--save_path', default='results/SICE_v2')
    p.add_argument('--colour', choices=['new', 'old'], default='new')
    a = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = PIAFusion().to(device)
    model.load_state_dict(torch.load(a.weights, map_location=device))
    model.eval()
    os.makedirs(a.save_path, exist_ok=True)

    names = sorted(os.listdir(os.path.join(a.dataset_path, 'Inf')), key=lambda s: (len(s), s))
    for name in names:
        dark = to_tensor(Image.open(os.path.join(a.dataset_path, 'Inf', name)).convert('RGB')).to(device)
        bright = to_tensor(Image.open(os.path.join(a.dataset_path, 'Vis', name)).convert('RGB')).to(device)
        y_dark, cb_dark, cr_dark = RGB2YCrCb(dark)
        y_bright, cb_bright, cr_bright = RGB2YCrCb(bright)

        with torch.no_grad():
            fused = clamp(model(y_bright[None], y_dark[None]))[0]  # the network makes the brightness

        if a.colour == 'new':
            result = add_colour(fused, [dark, bright], [y_dark, y_bright])
        else:
            result = YCrCb2RGB(fused, mix_colour(cb_dark, cb_bright), mix_colour(cr_dark, cr_bright))
        to_pil(result.cpu()).save(os.path.join(a.save_path, name))
        print(f'saved {name}')


if __name__ == '__main__':
    main()
