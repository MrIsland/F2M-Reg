import torch
import numpy as np
import random

class Mapping_Pixel_Dataset(object):

    def __init__(self, cfg, H, W, num_frames, num_rays_per_frame, device) -> None:
        self.cfg = cfg
        self.H, self.W = (H, W)
        self.device = device
        self.num_rays_per_frame = num_rays_per_frame
        self.rays = torch.zeros((num_frames, num_rays_per_frame, 7))
        self.frame_ids = None

    def __len__(self):
        return len(self.frame_ids)

    def get_length(self):
        return self.__len__()

    def add_frames(self, frame_rays_d, frame_rgb, frame_depth, frame_id, filter_depth=False):
        rays = torch.cat([frame_rays_d, frame_rgb.cpu(), frame_depth.cpu()[..., None]], dim=-1)
        rays = rays.reshape(1, -1, rays.shape[-1])
        if filter_depth:
            rays = self.sample_single_keyframe_rays(rays, 'filter_depth')
        else:
            rays = self.sample_single_keyframe_rays(rays)
        if not isinstance(frame_id, torch.Tensor):
            frame_id = torch.tensor([frame_id])
        self.attach_ids(frame_id)
        self.rays[len(self.frame_ids) - 1] = rays

    def sample_single_keyframe_rays(self, rays, option='random'):
        if option == 'random':
            idxs = random.sample(range(0, self.H * self.W), self.num_rays_per_frame)
        elif option == 'filter_depth':
            valid_depth_mask = (rays[..., -1] > 0.0) & (rays[..., -1] <= self.cfg['cam']['depth_trunc'])
            rays_valid = rays[valid_depth_mask, :]
            num_valid = len(rays_valid)
            idxs = random.sample(range(0, num_valid), self.num_rays_per_frame)
        else:
            raise NotImplementedError()
        rays = rays[:, idxs]
        return rays

    def attach_ids(self, frame_ids):
        if self.frame_ids is None:
            self.frame_ids = frame_ids
        else:
            self.frame_ids = torch.cat([self.frame_ids, frame_ids], dim=0)

    def sample_global_rays(self, bs):
        num_kf = self.__len__()
        idxs = torch.tensor(random.sample(range(num_kf * self.num_rays_per_frame), bs))
        sample_rays = self.rays[:num_kf].reshape(-1, 7)[idxs]
        frame_ids = self.frame_ids[idxs // self.num_rays_per_frame]
        return (sample_rays, frame_ids)
