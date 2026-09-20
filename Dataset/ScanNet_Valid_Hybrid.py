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
from scipy.stats import norm

def sort_key(s):
    tail = s.split('/')[-1]
    c = re.findall('\\d+', tail)[0]
    return int(c)

class ScanNet_Valid_Hybrid(AbstractDataset):

    def __init__(self, cfg, root_path, split):
        name = cfg['name']
        super(ScanNet_Valid_Hybrid, self).__init__(name, split, root_path)
        self.cfg = cfg
        self.split = 'valid'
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
        self.h, self.w = (cfg['cam']['H'], cfg['cam']['W'])
        self.cls_id = None
        strided = split in ['valid', 'test']
        self.instances = self.dict_to_instances(self.data_dict, strided)
        print('================================')
        print(f'Stats for {self.name} - {split}')
        print(f'Numer of instances {len(self.instances)}')
        print('================================')

    def __len__(self):
        return len(self.instances)

    def dict_to_instances(self, data_dict, strided):
        instances = []
        for cls_id in data_dict:
            for s_id in data_dict[cls_id]:
                frames = list(data_dict[cls_id][s_id]['instances'].keys())
                frames.sort()
                if strided:
                    frames = frames[::self.view_spacing]
                    stride = 1
                else:
                    stride = self.view_spacing
                num_frames = len(frames)
                for i in range(num_frames - (self.num_views - 1) * stride):
                    f_ids = []
                    for v in range(self.num_views):
                        f_ids.append(frames[i + v * stride])
                    mid = self.num_views // 2
                    f_ids = f_ids[mid:] + f_ids[:mid]
                    instances.append([cls_id, s_id, tuple(f_ids)])
        return instances

    def __getitem__(self, index):
        cls_id, s_id, f_ids = self.instances[index]
        s_instance = self.data_dict[cls_id][s_id]['instances']
        output = {'uid': index, 'class_id': cls_id, 'sequence_id': s_id}
        P_rel = s_instance[f_ids[0]]['extrinsic']
        K = s_instance[f_ids[0]]['intrinsic'][:3, :3].copy()
        for i, id_i in enumerate(f_ids):
            rgb = self.get_rgb(s_instance[id_i]['rgb_path'])
            smaller_dim = rgb.height
            crop_offset = (rgb.width - rgb.height) / 2
            rgb = self.rgb_transform(rgb)
            output['path_' + str(i)] = s_instance[id_i]['rgb_path']
            output['rgb_' + str(i)] = rgb
            dep = self.get_img(s_instance[id_i]['dep_path'])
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
        return output

    def get_ori_rgb_depth(self, current_scene, id, device):
        instance = self.data_dict[self.cfg['name']][current_scene]['instances'][id]
        depth_img = self.get_img(instance['dep_path'])
        depth_img = depth_img.astype(np.float32) / self.depth_scale
        depth_img = torch.FloatTensor(depth_img).to(device)
        rgb_img = self.get_rgb(instance['rgb_path'], size=(self.w, self.h))
        rgb_img = np.array(rgb_img).astype(np.float32)
        rgb_img = rgb_img / 255.0
        rgb_img = torch.FloatTensor(rgb_img).to(device)
        edge = self.cfg['cam']['crop_edge']
        if edge > 0:
            depth_img = depth_img[edge:-edge, edge:-edge]
        return (depth_img, rgb_img)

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

    def get_RT_error_mean(self):
        print('#####   get_RT_error_mean   #####')
        angle_list, dis_list = ([], [])
        for instance in tqdm(self.instances):
            cls_id, s_id, f_ids = instance
            s_instance = self.data_dict[cls_id][s_id]['instances']
            src_ext = s_instance[f_ids[1]]['extrinsic']
            tgt_ext = s_instance[f_ids[0]]['extrinsic']
            src_rot = src_ext[:3, :3]
            src_trans = src_ext[:3, 3]
            tgt_rot = tgt_ext[:3, :3]
            tgt_trans = tgt_ext[:3, 3]
            src_rot = torch.from_numpy(src_rot).unsqueeze(0)
            src_trans = torch.from_numpy(src_trans).unsqueeze(0)
            tgt_rot = torch.from_numpy(tgt_rot).unsqueeze(0)
            tgt_trans = torch.from_numpy(tgt_trans).unsqueeze(0)
            angle, dis = validate_pose(src_rot, tgt_rot, src_trans, tgt_trans)
            angle_list.append(angle.numpy())
            dis_list.append(dis.numpy())
        angle_array = np.array(angle_list)
        dis_array = np.array(dis_list)
        angle_mean, angle_std = norm.fit(angle_array)
        dis_mean, dis_std = norm.fit(dis_array)
        print('angle.mean():  {};   angle.std():   {}; angle.max():   {};   angle.min():    {}'.format(angle_mean, angle_std, angle_array.max(), angle_array.min()))
        print('dis.mean():  {};   dis.std():   {};  dis.max():   {};   dis.min():    {}'.format(dis_mean, dis_std, dis_array.max(), dis_array.min()))
