"""Train PIAFusion on dark + bright photo pairs, guided by the exposure weight maps.

Based on train_fusion_model.py. What is different:
  - the day/night judge is gone; exposure_weights() gives a trust score per pixel
  - loss_aux is gone, because it rewarded copying the brighter photo
  - it runs on a laptop CPU as well as on a GPU

Example (small laptop test):
    python train_mef.py --dataset_path datasets/sice_small --epochs 2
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_path', default='datasets/sice_small')
    p.add_argument('--save_path', default='pretrained_mef')
    p.add_argument('--start_from', default='pretrained/fusion_model_epoch_29.pth',
                   help='weights to start from; use "none" to start from scratch')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--sigma', type=float, default=0.2)
    p.add_argument('--w_exposure', type=float, default=30)
    p.add_argument('--w_gradient', type=float, default=50)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(a.save_path, exist_ok=True)

    dataset = SICE_pairs(a.dataset_path)
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=True)
    print(f'{len(dataset.names)} scenes, {len(dataset)} patches per epoch, running on {device}')

    model = PIAFusion().to(device)
    if a.start_from != 'none':
        model.load_state_dict(torch.load(a.start_from, map_location=device))
    optimizer = optim.Adam(model.parameters(), lr=a.lr)

    for epoch in range(a.epochs):
        model.train()
        total_exposure, total_gradient = 0.0, 0.0
        for y_dark, y_bright in tqdm(loader, desc=f'epoch {epoch}'):
            y_dark, y_bright = y_dark.to(device), y_bright.to(device)

            # 1. The network makes a guess. Bright goes in the "visible" slot, dark in the "infrared" slot.
            fused = clamp(model(y_bright, y_dark))

            # 2. Exposure loss: at each pixel, stay close to the photo we trust more there.
            w_dark, w_bright = exposure_weights([y_dark, y_bright], sigma=a.sigma)
            loss_exposure = (w_dark * (fused - y_dark).abs()).mean() + \
                            (w_bright * (fused - y_bright).abs()).mean()

            # 3. Gradient loss: keep the sharper edge of the two photos (same as the original).
            loss_gradient = F.l1_loss(gradient(fused), torch.max(gradient(y_dark), gradient(y_bright)))

            # 4. Add them up, work out how to improve, and adjust the network a little.
            loss = a.w_exposure * loss_exposure + a.w_gradient * loss_gradient
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_exposure += loss_exposure.item()
            total_gradient += loss_gradient.item()

        n = len(loader)
        print(f'epoch {epoch}: exposure loss {total_exposure / n:.4f}, gradient loss {total_gradient / n:.4f}')
        torch.save(model.state_dict(), os.path.join(a.save_path, f'mef_epoch_{epoch}.pth'))


if __name__ == '__main__':
    main()
