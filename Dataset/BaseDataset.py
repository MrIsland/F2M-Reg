import os, sys
import cv2
import numpy as np
from torch.utils.data import Dataset
from PIL import Image, ImageFile

class BaseDataset(Dataset):

    def __init__(self, cfg):
        self.png_depth_scale = cfg['cam']['png_depth_scale']
        self.H, self.W = (cfg['cam']['H'] // cfg['data']['downsample'], cfg['cam']['W'] // cfg['data']['downsample'])
        self.fx, self.fy = (cfg['cam']['fx'] // cfg['data']['downsample'], cfg['cam']['fy'] // cfg['data']['downsample'])
        self.cx, self.cy = (cfg['cam']['cx'] // cfg['data']['downsample'], cfg['cam']['cy'] // cfg['data']['downsample'])
        self.distortion = np.array(cfg['cam']['distortion']) if 'distortion' in cfg['cam'] else None
        self.crop_size = cfg['cam']['crop_edge'] if 'crop_edge' in cfg['cam'] else 0
        self.total_pixels = (self.H - self.crop_size * 2) * (self.W - self.crop_size * 2)
        self.num_rays_to_save = int(self.total_pixels * cfg['mapping']['n_pixels'])

    def __len__(self):
        raise NotImplementedError()

    def __getitem__(self, index):
        raise NotImplementedError()

class AbstractDataset(Dataset):

    def __init__(self, name, split, data_root):
        self.name = name
        self.root = data_root
        self.split = split

    def __len__(self):
        pass

    def __getitem__(self, index):
        pass

    def get_rgba(self, path, bbox=None):
        path = os.path.join(self.root, path)
        with open(path, 'rb') as f:
            with Image.open(f) as img:
                img = img.convert('RGBA')
                if bbox is not None:
                    img = img.crop(box=bbox)
                return img

    def get_rgb_alpha(self, path, bbox=None):
        path = os.path.join(self.root, path)
        with open(path, 'rb') as f:
            with Image.open(f) as img:
                _, _, _, a = img.split()
                img = img.convert('RGB')
                if bbox is not None:
                    img = img.crop(box=bbox)
                    a = a.crop(box=bbox)
                a = np.array(a).astype(dtype=np.float)
                return (img, a)

    def get_alpha(self, path, bbox=None):
        path = os.path.join(self.root, path)
        with open(path, 'rb') as f:
            with Image.open(f) as img:
                r, g, b, a = img.split()
                if bbox is not None:
                    a = a.crop(box=bbox)
                a = np.array(a).astype(dtype=np.float)
        return a

    def get_img(self, path, bbox=None):
        path = os.path.join(self.root, path)
        with open(path, 'rb') as f:
            with Image.open(f) as img:
                if bbox is not None:
                    img = img.crop(box=bbox)
                return np.array(img)

    def get_npy(self, path):
        path = os.path.join(self.root, path)
        return np.load(path)

    def get_rgb(self, path, bbox=None, size=None):
        path = os.path.join(self.root, path)
        with open(path, 'rb') as f:
            with Image.open(f) as img:
                img = img.convert('RGB')
                if size is not None:
                    img = img.resize(size)
                if bbox is not None:
                    img = img.crop(box=bbox)
                return img

    def get_exr(self, path, bbox=None):
        path = os.path.join(self.root, path)
        depth = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        depth = depth[:, :, 0]
        if bbox is not None:
            l, u, r, d = bbox
            depth[l:r, u:d]
        return depth
