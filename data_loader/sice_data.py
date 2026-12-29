"""Load dark + bright photo pairs for training.

Expected folders (made by make_sice_try.py):
    <data_dir>/Inf   <- dark photos
    <data_dir>/Vis   <- bright photos, with the same file names
"""
import os
import random

from PIL import Image
from torch.utils import data
from torchvision import transforms

from models.common import RGB2YCrCb

to_tensor = transforms.ToTensor()  # photo -> numbers between 0 and 1


class SICE_pairs(data.Dataset):
    def __init__(self, data_dir, patch_size=64, patches_per_scene=20):
        self.dark_dir = os.path.join(data_dir, 'Inf')
        self.bright_dir = os.path.join(data_dir, 'Vis')
        self.names = sorted(os.listdir(self.dark_dir))
        self.patch_size = patch_size
        self.patches_per_scene = patches_per_scene

    def __len__(self):
        # Each scene is used several times per epoch, with a different random patch each time.
        return len(self.names) * self.patches_per_scene

    def __getitem__(self, index):
        name = self.names[index % len(self.names)]
        dark = to_tensor(Image.open(os.path.join(self.dark_dir, name)).convert('RGB'))
        bright = to_tensor(Image.open(os.path.join(self.bright_dir, name)).convert('RGB'))

        # Cut the SAME square out of both photos, so they still show the same thing.
        p = self.patch_size
        _, height, width = dark.shape
        top = random.randint(0, height - p)
        left = random.randint(0, width - p)
        dark = dark[:, top:top + p, left:left + p]
        bright = bright[:, top:top + p, left:left + p]

        # The network only works on brightness (Y).
        y_dark, _, _ = RGB2YCrCb(dark)
        y_bright, _, _ = RGB2YCrCb(bright)
        return y_dark, y_bright
