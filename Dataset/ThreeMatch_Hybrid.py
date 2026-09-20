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

class ThreeMatch_Hybrid(AbstractDataset):

    def __init__(self, cfg, root_path, split):
        name = cfg['name']
        super(ThreeMatch_Hybrid, self).__init__(name, split, root_path)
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
        self.h, self.w = (cfg['cam']['H'], cfg['cam']['W'])
        self.cls_id = None
        self.subscene_frames = self.cfg['data']['subscene_frames']
        self.part = -1
        strided = split in ['valid', 'test']
        self.instances = self.dict_to_instances(self.data_dict, strided)
        self.scenes, self.scenes_id = self.get_scenes_from_instances(self.instances)
        self.current_scene_id = 0
        self.num_rays_per_frame = int(self.w * self.h * self.cfg['mapping']['n_pixels'])
        cnt = 0
        for tmp in self.instances:
            cnt += len(self.instances[tmp])
        print('================================')
        print(f'Stats for {self.name} - {split}')
        print(f'Numer of instances {cnt}')
        print('================================')

    def len_scene(self):
        return self.num_frames_per_scene[self.scenes[self.current_scene_id]]

    def update_part(self):
        ln_instance = len(self.instances[self.scenes[self.current_scene_id]])
        if self.part < ln_instance - 1:
            self.part += 1
            return True
        else:
            self.part = -1
            return False

    def __len__(self):
        if self.split == 'train':
            return self.subscene_frames_each[self.scenes[self.current_scene_id]][self.part]
        else:
            return len(self.instances[self.scenes[self.current_scene_id]])

    def dict_to_instances(self, data_dict, strided):
        self.subscene_frames_each = {}
        self.num_frames_per_scene = {}
        instances = {}
        for cls_id in data_dict:
            if self.cls_id is None:
                self.cls_id = cls_id
            for s_id in data_dict[cls_id]:
                instance = []
                if data_dict[cls_id][s_id]['instances'].__len__() == 0:
                    continue
                frames = list(data_dict[cls_id][s_id]['instances'].keys())
                frames.sort()
                if strided:
                    frames = frames[::self.view_spacing]
                    stride = 1
                else:
                    frames = frames[::self.view_spacing]
                    stride = self.view_spacing
                num_frames = len(frames)
                self.num_frames_per_scene[s_id] = num_frames
                if strided:
                    for i in range(num_frames - (self.num_views - 1) * stride):
                        f_ids = []
                        for v in range(self.num_views):
                            f_ids.append(frames[i + v * stride])
                        mid = self.num_views // 2
                        f_ids = f_ids[mid:] + f_ids[:mid]
                        instance.append([cls_id, s_id, tuple(f_ids)])
                    instances[s_id] = instance
                else:
                    part = -1
                    instances[s_id] = {}
                    self.subscene_frames_each[s_id] = {}
                    ln = 0
                    for i in frames:
                        if i % self.subscene_frames == 0:
                            if part >= 0:
                                instances[s_id][part] = instance
                                self.subscene_frames_each[s_id][part] = ln
                            part += 1
                            instance = []
                            ln = 0
                            continue
                        if i % self.view_spacing:
                            continue
                        ln += 1
                        instance.append([cls_id, s_id, tuple([i, i - self.view_spacing])])
                    if len(instance) != 0 and len(instance) > 2:
                        instances[s_id][part] = instance
                        self.subscene_frames_each[s_id][part] = ln
        return instances

    def get_scenes_from_instances(self, instances):
        scenes = []
        for tmp in instances:
            scenes.append(tmp)
        scenes_id = np.arange(len(instances))
        return (scenes, scenes_id)

    def __getitem__(self, index):
        if self.split == 'train':
            cls_id, s_id, f_ids = self.instances[self.scenes[self.current_scene_id]][self.part][index]
        else:
            cls_id, s_id, f_ids = self.instances[self.scenes[self.current_scene_id]][index]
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
                dep = self.get_img(os.path.join(self.root, s_instance[id_i]['dep_path']))
                cam_scale = 1000
                dpt = dep.copy() / cam_scale
                if self.complete:
                    dpt, _ = fill_in_multiscale(dpt, extrapolate=False, blur_type='bilateral', show_process=False, max_depth=8.0)
                dep = dpt * cam_scale
            dep[dep > 8000] = 0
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
            rgb_img = rgb_img[edge:-edge, edge:-edge]
            depth_img = depth_img[edge:-edge, edge:-edge]
        return (depth_img, rgb_img)

    def get_rays_d(self, fx, fy, cx, cy, h, w):
        if self.cfg['cam']['crop_edge'] > 0:
            h -= self.cfg['cam']['crop_edge'] * 2
            w -= self.cfg['cam']['crop_edge'] * 2
            cx -= self.cfg['cam']['crop_edge']
            cy -= self.cfg['cam']['crop_edge']
        print('cx:  {};  cy:  {}'.format(cx, cy))
        rays_d = get_camera_rays(h, w, fx, fy, cx, cy, type='OpenCV')
        return rays_d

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

    def update_current_scene(self, index):
        self.current_scene_id = self.scenes_id[index]

    def shuffle_scenes(self):
        np.random.shuffle(self.scenes_id)
