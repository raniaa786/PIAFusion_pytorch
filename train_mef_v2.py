"""Train PIAFusion on dark + bright pairs, version 2: aim for a SMOOTH BLEND.

What is different from train_mef.py:
  - Version 1 measured the distance to each photo separately. The lowest score came from
    copying ONE photo at every pixel, which gave black skies and glowing edges.
  - Version 2 first mixes the two photos with smoothed weight maps, and teaches the
    network to match that mix.
  - sigma is 0.4 (gentler trust), and patches are bigger so the smoothing has room to work.

Example:
    python train_mef_v2.py --dataset_path datasets/sice_small --epochs 2
"""
import argparse
import os
import random

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.sice_data import SICE_pairs
from models.common import clamp, exposure_weights, gradient
from models.fusion_model import PIAFusion


def smooth(weight_map, size=31):
    """Replace each value by the average of its neighbours, twice, so the map has no hard edges."""
    for _ in range(2):
        padded = F.pad(weight_map, [size // 2] * 4, mode='reflect')
        weight_map = F.avg_pool2d(padded, size, stride=1)
    return weight_map


def blend_target(y_dark, y_bright, sigma, size):
    """Mix the two brightness images using smoothed trust maps."""
    w_dark, w_bright = exposure_weights([y_dark, y_bright], sigma=sigma)
    return smooth(w_dark, size) * y_dark + smooth(w_bright, size) * y_bright


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_path', default='datasets/sice_small')
    p.add_argument('--save_path', default='pretrained_mef_v2')
    p.add_argument('--start_from', default='pretrained/fusion_model_epoch_29.pth',
                   help='weights to start from; use "none" to start from scratch')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--patch_size', type=int, default=128)
    p.add_argument('--patches_per_scene', type=int, default=5)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--sigma', type=float, default=0.4)
    p.add_argument('--smooth_size', type=int, default=31, help='odd number; bigger = smoother maps')
    p.add_argument('--w_exposure', type=float, default=30)
    p.add_argument('--w_gradient', type=float, default=10)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(a.save_path, exist_ok=True)

    dataset = SICE_pairs(a.dataset_path, patch_size=a.patch_size, patches_per_scene=a.patches_per_scene)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=True)
    print(f'{len(dataset.names)} scenes, {len(dataset)} patches per epoch, running on {device}')

    model = PIAFusion().to(device)
    if a.start_from != 'none':
        model.load_state_dict(torch.load(a.start_from, map_location=device))
    optimizer = optim.Adam(model.parameters(), lr=a.lr)

    for epoch in range(a.epochs):
        model.train()
        sums = [0.0, 0.0, 0.0]
        for y_dark, y_bright in tqdm(loader, desc=f'epoch {epoch}'):
            y_dark, y_bright = y_dark.to(device), y_bright.to(device)
            fused = clamp(model(y_bright, y_dark))

            # Exposure loss: be close to the smooth blend of the two photos.
            target = blend_target(y_dark, y_bright, a.sigma, a.smooth_size)
            loss_exposure = F.l1_loss(fused, target)

            # Gradient loss: keep the sharper edge of the two photos (same as before).
            loss_gradient = F.l1_loss(gradient(fused), torch.max(gradient(y_dark), gradient(y_bright)))

            loss = a.w_exposure * loss_exposure + a.w_gradient * loss_gradient
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            copy_bright = F.l1_loss(y_bright, target)  # only for comparison, not used for learning
            for i, value in enumerate([loss_exposure, loss_gradient, copy_bright]):
                sums[i] += value.item() / len(loader)

        print(f'epoch {epoch}: exposure loss {sums[0]:.4f} (copying the bright photo would score {sums[2]:.4f}), '
              f'gradient loss {sums[1]:.4f}')
        torch.save(model.state_dict(), os.path.join(a.save_path, f'mef_epoch_{epoch}.pth'))


if __name__ == '__main__':
    main()
