import os, sys
import pickle
import re, cv2
import glob
import torch
import numpy as np
from tqdm import tqdm
from utils.common import *
from Dataset import utils
from torch import nn as nn
from torchvision import transforms as transforms
from Dataset.BaseDataset import AbstractDataset
from utils.save_utils import read_4x4_matrix_from_file
from utils.common import fill_in_multiscale

def sort_key(s):
    tail = s.split('/')[-1]
    c = re.findall('\\d+', tail)[0]
    return int(c)

class Sim_RGBD_Hybrid(AbstractDataset):

    def __init__(self, cfg, root_path, split):
        name = cfg['name']
        super(Sim_RGBD_Hybrid, self).__init__(name, split, root_path)
        self.cfg = cfg
        self.split = split
        cfg_hfn = cfg['hybrid_feature_network']
        self.use_padding = cfg_hfn['KPFCN']['use_padding']
        self.num_downsample = cfg_hfn['UNET']['num_downsample']
        self.num_views = cfg['hybrid_matching']['n_views']
        self.view_spacing = cfg['hybrid_matching']['view_spacing']
        self.image_dim = cfg['hybrid_matching']['img_dim']
        with open(cfg['pkl'][split]['path'], 'rb') as f:
            self.data_dict = pickle.load(f)
        self.processed = cfg['hybrid_matching']['processed']
        self.rgb_transform = transforms.Compose([transforms.Resize(self.image_dim), transforms.CenterCrop(self.image_dim), transforms.ToTensor(), transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
        self.complete = cfg['hybrid_matching']['complete']
        self.depth_scale = cfg['cam']['png_depth_scale']
        self.w, self.h = (cfg['cam']['H'], cfg['cam']['W'])
        strided = split in ['valid', 'test']
        self.instances = self.dict_to_instances(self.data_dict, strided)
        self.use_augmentation = self.cfg['hybrid_feature_network']['use_augmentation']
        self.aug_rotation = 1
        self.aug_noise = 0.005
        print('================================')
        print(f'Stats for {self.name} - {split}')
        print(f'Numer of instances {len(self.instances)}')
        print('================================')

    def __len__(self):
        return len(self.instances)

    def dep_transform(self, dep):
        h, w = dep.shape
        left = int(round((w - h) / 2.0))
        right = left + h
        dep = dep[:, left:right]
        dep = torch.Tensor(dep[None, None, :, :]).float()
        dep = torch.nn.functional.interpolate(dep, (self.image_dim, self.image_dim))[0]
        return dep

    def generate_pointclouds(self, K, deps):
        n_views = len(deps)
        B, _, H, W = deps[0].shape
        grid = get_grid(B, H, W)
        grid = grid.to(deps[0])
        K_inv = K.inverse()
        src_pcd_list, tgt_pcd_list = self.multi_scale_grid_to_pcd(K_inv=K_inv, depth=deps, grid=grid)
        return (src_pcd_list, tgt_pcd_list)

    def multi_scale_grid_to_pcd(self, K_inv, depth, grid):
        B, _, H, W = depth[0].shape
        src_raw_points = depth[0] * grid
        tgt_raw_points = depth[1] * grid
        src_pcd_list = {}
        tgt_pcd_list = {}
        for i in range(self.num_downsample):
            src_points = src_raw_points.view(B, 3, H * W)
            tgt_points = tgt_raw_points.view(B, 3, H * W)
            src_points = K_inv.bmm(src_points)
            tgt_points = K_inv.bmm(tgt_points)
            src_pcd_list['src_pcd_' + str(i)] = src_points.permute(0, 2, 1)
            tgt_pcd_list['tgt_pcd_' + str(i)] = tgt_points.permute(0, 2, 1)
            if i < self.num_downsample - 1:
                if self.cfg['hybrid_matching']['pooling'] == 'max':
                    src_raw_points = nn.functional.max_pool2d(src_raw_points, 2, 2)
                    tgt_raw_points = nn.functional.max_pool2d(tgt_raw_points, 2, 2)
                elif self.cfg['hybrid_matching']['pooling'] == 'mean':
                    src_raw_points = nn.functional.avg_pool2d(src_raw_points, 2, 2)
                    tgt_raw_points = nn.functional.avg_pool2d(tgt_raw_points, 2, 2)
                H = H // 2
                W = W // 2
        return (src_pcd_list, tgt_pcd_list)

    def _augment_point_cloud(self, ref_points, src_points, rotation, translation):
        aug_rotation = random_sample_rotation(self.aug_rotation)
        if random.random() > 0.5:
            ref_points = np.matmul(ref_points, aug_rotation.T)
            rotation = np.matmul(aug_rotation, rotation)
            translation = np.matmul(aug_rotation, translation)
        else:
            src_points = np.matmul(src_points, aug_rotation.T)
            rotation = np.matmul(rotation, aug_rotation.T)
        ref_points += (np.random.rand(ref_points.shape[0], 3) - 0.5) * self.aug_noise
        src_points += (np.random.rand(src_points.shape[0], 3) - 0.5) * self.aug_noise
        return (ref_points.float(), src_points.float(), rotation.float(), translation)

    def dict_to_instances(self, data_dict, strided):
        instances = []
        for cls_id in data_dict:
            for s_id in data_dict[cls_id]:
                frames = list(data_dict[cls_id][s_id]['instances'].keys())
                frames.sort()
                strided = 2
                num_frames = len(frames)
                for i in range(0, num_frames, strided):
                    instances.append([cls_id, s_id, tuple([i, i + 1])])
        return instances

    def __getitem__(self, index):
        cls_id, s_id, f_ids = self.instances[index]
        s_instance = self.data_dict[cls_id][s_id]['instances']
        output = {'uid': index, 'class_id': cls_id, 'sequence_id': s_id}
        P_rel = s_instance[f_ids[0]]['extrinsic']
        K = s_instance[f_ids[0]]['intrinsic'].copy()
        for i, id_i in enumerate(f_ids):
            rgb = self.get_rgb(s_instance[id_i]['rgb_path'])
            smaller_dim = rgb.height
            crop_offset = (rgb.width - rgb.height) / 2
            rgb = self.rgb_transform(rgb)
            output['path_' + str(i)] = s_instance[id_i]['rgb_path']
            output['rgb_' + str(i)] = rgb
            if self.processed:
                dep = self.get_img(os.path.join(self.root, s_instance[id_i]['dep_path']))
            else:
                dep = self.get_img(s_instance)
                dep = self.get_img(s_instance[id_i]['dep_path'])
                cam_scale = 1000
                dpt = dep.copy() / cam_scale
                if self.complete:
                    dpt, _ = fill_in_multiscale(dpt, extrapolate=False, blur_type='bilateral', show_process=False, max_depth=8.0)
                dep = dpt * cam_scale
            dep = self.dep_transform(dep)
            dep = dep / self.depth_scale
            output['depth_' + str(i)] = dep
            P = s_instance[id_i]['extrinsic']
            P = torch.tensor(np.linalg.inv(P) @ P_rel).float()
            output['Rt_' + str(i)] = P[:3, :]
        K[0, 2] -= crop_offset
        K[:2, :] *= self.image_dim / smaller_dim
        output['K'] = torch.tensor(K).float()
        src_pcd_list, tgt_pcd_list = self.generate_pointclouds(output['K'].unsqueeze(0), [output['depth_' + str(i)].unsqueeze(0) for i in range(2)])
        output['src_pcd_list'] = src_pcd_list
        output['tgt_pcd_list'] = tgt_pcd_list
        if self.use_augmentation:
            shape1, shape2, shape3 = (src_pcd_list['src_pcd_0'].shape[1], src_pcd_list['src_pcd_1'].shape[1], src_pcd_list['src_pcd_2'].shape[1])
            src_pcd = torch.cat([src_pcd_list['src_pcd_0'], src_pcd_list['src_pcd_1'], src_pcd_list['src_pcd_2']], dim=1)
            tgt_pcd = torch.cat([tgt_pcd_list['tgt_pcd_0'], tgt_pcd_list['tgt_pcd_1'], tgt_pcd_list['tgt_pcd_2']], dim=1)
            tgt_pcd, src_pcd, rotation, translation = self._augment_point_cloud(tgt_pcd, src_pcd, output['Rt_1'][:3, :3], output['Rt_1'][:3, 3])
            _src_pcd_list = {'src_pcd_0': src_pcd[:, :shape1, :], 'src_pcd_1': src_pcd[:, shape1:shape1 + shape2, :], 'src_pcd_2': src_pcd[:, shape1 + shape2:shape1 + shape2 + shape3, :]}
            _tgt_pcd_list = {'tgt_pcd_0': tgt_pcd[:, :shape1, :], 'tgt_pcd_1': tgt_pcd[:, shape1:shape1 + shape2, :], 'tgt_pcd_2': tgt_pcd[:, shape1 + shape2:shape1 + shape2 + shape3, :]}
            output['src_pcd_list'] = _src_pcd_list
            output['tgt_pcd_list'] = _tgt_pcd_list
            output['Rt_1'] = torch.cat([rotation, translation[:, None]], dim=1)
        return output
