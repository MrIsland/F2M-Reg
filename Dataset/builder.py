import os
import pickle
import time
import torch
import numpy as np
import open3d as o3d
from functools import partial
from torch.utils.data import DataLoader
import cpp_wrappers.cpp_subsampling.grid_subsampling as cpp_subsampling
import cpp_wrappers.cpp_neighbors.radius_neighbors as cpp_neighbors
from scipy.spatial.transform import Rotation
from model.feature_hybrid.kpfcn_config import *
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
RGBD_3D_ROOT = None
SCANNET_ROOT = None

def batch_grid_subsampling_kpconv(points, batches_len, features=None, labels=None, sampleDl=0.1, max_p=0, verbose=0, random_grid_orient=True):
    if features is None and labels is None:
        s_points, s_len = cpp_subsampling.subsample_batch(points, batches_len, sampleDl=sampleDl, max_p=max_p, verbose=verbose)
        return (torch.from_numpy(s_points), torch.from_numpy(s_len))
    elif labels is None:
        s_points, s_len, s_features = cpp_subsampling.subsample_batch(points, batches_len, features=features, sampleDl=sampleDl, max_p=max_p, verbose=verbose)
        return (torch.from_numpy(s_points), torch.from_numpy(s_len), torch.from_numpy(s_features))
    elif features is None:
        s_points, s_len, s_labels = cpp_subsampling.subsample_batch(points, batches_len, classes=labels, sampleDl=sampleDl, max_p=max_p, verbose=verbose)
        return (torch.from_numpy(s_points), torch.from_numpy(s_len), torch.from_numpy(s_labels))
    else:
        s_points, s_len, s_features, s_labels = cpp_subsampling.subsample_batch(points, batches_len, features=features, classes=labels, sampleDl=sampleDl, max_p=max_p, verbose=verbose)
        return (torch.from_numpy(s_points), torch.from_numpy(s_len), torch.from_numpy(s_features), torch.from_numpy(s_labels))

def batch_neighbors_kpconv(queries, supports, q_batches, s_batches, radius, max_neighbors):
    neighbors = cpp_neighbors.batch_query(queries, supports, q_batches, s_batches, radius=radius)
    if max_neighbors > 0:
        return torch.from_numpy(neighbors[:, :max_neighbors])
    else:
        return torch.from_numpy(neighbors)

def calibrate_neighbors(dataset, config, collate_fn, keep_ratio=0.8, samples_threshold=2000):
    deform_radius = float(config['hybrid_feature_network']['KPFCN']['deform_radius'])
    hist_n = int(np.ceil(4 / 3 * np.pi * (deform_radius + 1) ** 3))
    neighb_hists = np.zeros((int(config['hybrid_feature_network']['KPFCN']['num_layers']), hist_n), dtype=np.int32)
    dataset.part = 0
    for i in range(len(dataset)):
        batched_input = collate_fn([dataset[i]], config, neighborhood_limits=[hist_n] * 5)
        counts = [torch.sum(neighb_mat < neighb_mat.shape[0], dim=1).numpy() for neighb_mat in batched_input['neighbors']]
        hists = [np.bincount(c, minlength=hist_n)[:hist_n] for c in counts]
        neighb_hists += np.vstack(hists)
        if np.min(np.sum(neighb_hists, axis=1)) > samples_threshold:
            break
    dataset.part = -1
    cumsum = np.cumsum(neighb_hists.T, axis=0)
    percentiles = np.sum(cumsum < keep_ratio * cumsum[hist_n - 1, :], axis=0)
    neighborhood_limits = percentiles
    return neighborhood_limits

def collate_fn_geo(list_data, config, neighborhood_limits):
    num_layers = config['hybrid_feature_network']['KPFCN']['num_layers']
    if num_layers == 3:
        architectures = kpfcn_backbone3
    elif num_layers == 4:
        architectures = kpfcn_backbone4
    batched_points_list = []
    batched_features_list = []
    batched_lengths_list = []
    batched_rgbs_0_list = []
    batched_rgbs_1_list = []
    batched_deps_0_list = []
    batched_deps_1_list = []
    batched_Rt_0_list = []
    batched_Rt_1_list = []
    batched_K_list = []
    batched_uid = []
    src_pcd_list = []
    tgt_pcd_list = []
    for ind, batch_i in enumerate(list_data):
        src_pcd = batch_i['src_pcd']
        tgt_pcd = batch_i['tgt_pcd']
        src_pcd_list.append(src_pcd.unsqueeze(0))
        tgt_pcd_list.append(tgt_pcd.unsqueeze(0))
        batched_points_list.append(src_pcd)
        batched_points_list.append(tgt_pcd)
        batched_features_list.append(batch_i['src_feats'])
        batched_features_list.append(batch_i['tgt_feats'])
        batched_lengths_list.append(len(src_pcd))
        batched_lengths_list.append(len(tgt_pcd))
        batched_rgbs_0_list.append(batch_i['rgb_0'].unsqueeze(0))
        batched_rgbs_1_list.append(batch_i['rgb_1'].unsqueeze(0))
        batched_deps_0_list.append(batch_i['depth_0'].unsqueeze(0))
        batched_deps_1_list.append(batch_i['depth_1'].unsqueeze(0))
        batched_Rt_0_list.append(batch_i['Rt_0'].unsqueeze(0))
        batched_Rt_1_list.append(batch_i['Rt_1'].unsqueeze(0))
        batched_K_list.append(batch_i['K'].unsqueeze(0))
        batched_uid.append(batch_i['uid'])
    batched_features = torch.cat(batched_features_list)
    batched_points = torch.cat(batched_points_list)
    batched_lengths = torch.tensor(batched_lengths_list).int()
    batched_uid = torch.tensor(batched_uid)
    src_pcd_list = torch.vstack(src_pcd_list)
    tgt_pcd_list = torch.vstack(tgt_pcd_list)
    batched_rgbs_0_list = torch.vstack(batched_rgbs_0_list)
    batched_rgbs_1_list = torch.vstack(batched_rgbs_1_list)
    batched_deps_0_list = torch.vstack(batched_deps_0_list)
    batched_deps_1_list = torch.vstack(batched_deps_1_list)
    batched_Rt_0_list = torch.vstack(batched_Rt_0_list)
    batched_Rt_1_list = torch.vstack(batched_Rt_1_list)
    batched_K_list = torch.vstack(batched_K_list)
    first_subsampling_dl = float(config['hybrid_feature_network']['KPFCN']['first_subsampling_dl'])
    conv_radius = float(config['hybrid_feature_network']['KPFCN']['conv_radius'])
    r_normal = first_subsampling_dl * conv_radius
    layer_blocks = []
    layer = 0
    input_points = []
    input_neighbors = []
    input_pools = []
    input_upsamples = []
    input_batches_len = []
    for block_i, block in enumerate(architectures):
        if 'global' in block or 'upsample' in block:
            break
        if not ('pool' in block or 'strided' in block):
            layer_blocks += [block]
            if block_i < len(architectures) - 1 and (not 'upsample' in architectures[block_i + 1]):
                continue
        if layer_blocks:
            if np.any(['deformable' in blck for blck in layer_blocks[:-1]]):
                r = r_normal * config['hybrid_feature_network']['KPFCN']['deform_radius'] / config['hybrid_feature_network']['KPFCN']['conv_radius']
            else:
                r = r_normal
            conv_i = batch_neighbors_kpconv(batched_points, batched_points, batched_lengths, batched_lengths, r, neighborhood_limits[layer])
        else:
            conv_i = torch.zeros((0, 1), dtype=torch.int64)
        if 'pool' in block or 'strided' in block:
            dl = 2 * r_normal / config['hybrid_feature_network']['KPFCN']['conv_radius']
            pool_p, pool_b = batch_grid_subsampling_kpconv(batched_points, batched_lengths, sampleDl=dl)
            if 'deformable' in block:
                r = r_normal * config['hybrid_feature_network']['KPFCN']['deform_radius'] / config['hybrid_feature_network']['KPFCN']['conv_radius']
            else:
                r = r_normal
            pool_i = batch_neighbors_kpconv(pool_p, batched_points, pool_b, batched_lengths, r, neighborhood_limits[layer])
            up_i = batch_neighbors_kpconv(batched_points, pool_p, batched_lengths, pool_b, 2 * r, neighborhood_limits[layer])
        else:
            pool_i = torch.zeros((0, 1), dtype=torch.int64)
            pool_p = torch.zeros((0, 3), dtype=torch.float32)
            pool_b = torch.zeros((0,), dtype=torch.int64)
            up_i = torch.zeros((0, 1), dtype=torch.int64)
        input_points += [batched_points.float()]
        input_neighbors += [conv_i.long()]
        input_pools += [pool_i.long()]
        input_upsamples += [up_i.long()]
        input_batches_len += [batched_lengths]
        batched_points = pool_p
        batched_lengths = pool_b
        r_normal *= 2
        layer += 1
        layer_blocks = []
    dict_inputs = {'src_pcd_list': src_pcd_list, 'tgt_pcd_list': tgt_pcd_list, 'points': input_points, 'neighbors': input_neighbors, 'pools': input_pools, 'upsamples': input_upsamples, 'features': batched_features.float(), 'stack_lengths': input_batches_len, 'rgb_0': batched_rgbs_0_list, 'rgb_1': batched_rgbs_1_list, 'depth_0': batched_deps_0_list, 'depth_1': batched_deps_1_list, 'Rt_0': batched_Rt_0_list, 'Rt_1': batched_Rt_1_list, 'K': batched_K_list, 'uid': batched_uid}
    return dict_inputs

def filter_holes(point):
    idx = (point != torch.zeros(3)).sum(-1) > 2
    return point[idx]

def voxel_downsample(point, voxel_size):
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(point.numpy())
    point_cloud = point_cloud.voxel_down_sample(voxel_size)
    return torch.from_numpy(np.array(point_cloud.points))

def collate_fn_hybrid(list_data, config, neighborhood_limits):
    num_layers = config['hybrid_feature_network']['KPFCN']['num_layers']
    if num_layers == 3:
        architectures = kpfcn_backbone3
    elif num_layers == 4:
        architectures = kpfcn_backbone4
    batched_points_list = []
    batched_features_list = []
    batched_lengths_list = []
    batched_points_list_img = [[] for i in range(num_layers)]
    batched_lengths_list_img = [[] for i in range(num_layers)]
    batched_rgbs_0_list = []
    batched_rgbs_1_list = []
    batched_deps_0_list = []
    batched_deps_1_list = []
    batched_Rt_0_list = []
    batched_Rt_1_list = []
    batched_K_list = []
    batched_uid = []
    batched_src_pcd_img = []
    batched_tgt_pcd_img = []
    batched_ref_img_path = []
    batched_tgt_img_path = []
    for ind, batch_i in enumerate(list_data):
        src_pcd = batch_i['src_pcd_list']['src_pcd_0']
        tgt_pcd = batch_i['tgt_pcd_list']['tgt_pcd_0']
        if config['hybrid_matching']['filter']:
            src_pcd = filter_holes(src_pcd)
            tgt_pcd = filter_holes(tgt_pcd)
        else:
            src_pcd = src_pcd.squeeze()
            tgt_pcd = tgt_pcd.squeeze()
        if config['hybrid_matching']['voxel_downsample']:
            src_pcd = voxel_downsample(src_pcd, float(config['hybrid_matching']['voxel_size']))
            tgt_pcd = voxel_downsample(tgt_pcd, float(config['hybrid_matching']['voxel_size']))
        batched_points_list.append(src_pcd)
        batched_points_list.append(tgt_pcd)
        batched_features_list.append(torch.ones(len(src_pcd), 1))
        batched_features_list.append(torch.ones(len(tgt_pcd), 1))
        batched_lengths_list.append(len(src_pcd))
        batched_lengths_list.append(len(tgt_pcd))
        batched_uid.append(batch_i['uid'])
        batched_src_pcd_img.append(batch_i['src_pcd_list']['src_pcd_0'])
        batched_tgt_pcd_img.append(batch_i['tgt_pcd_list']['tgt_pcd_0'])
        batched_ref_img_path.append(batch_i['path_0'][-12:])
        batched_tgt_img_path.append(batch_i['path_1'][-12:])
        for i in range(num_layers):
            batched_points_list_img[i].append(batch_i['src_pcd_list']['src_pcd_{}'.format(i)].squeeze(0))
            batched_points_list_img[i].append(batch_i['tgt_pcd_list']['tgt_pcd_{}'.format(i)].squeeze(0))
            batched_lengths_list_img[i].append(batch_i['src_pcd_list']['src_pcd_{}'.format(i)].shape[-2])
            batched_lengths_list_img[i].append(batch_i['tgt_pcd_list']['tgt_pcd_{}'.format(i)].shape[-2])
        batched_rgbs_0_list.append(batch_i['rgb_0'].unsqueeze(0))
        batched_rgbs_1_list.append(batch_i['rgb_1'].unsqueeze(0))
        batched_deps_0_list.append(batch_i['depth_0'].unsqueeze(0))
        batched_deps_1_list.append(batch_i['depth_1'].unsqueeze(0))
        batched_Rt_0_list.append(batch_i['Rt_0'].unsqueeze(0))
        batched_Rt_1_list.append(batch_i['Rt_1'].unsqueeze(0))
        batched_K_list.append(batch_i['K'].unsqueeze(0))
    batched_features = torch.cat(batched_features_list)
    batched_points = torch.cat(batched_points_list)
    batched_lengths = torch.tensor(batched_lengths_list).int()
    batched_uid = torch.tensor(batched_uid)
    batched_src_pcd_img = torch.cat(batched_src_pcd_img)
    batched_tgt_pcd_img = torch.cat(batched_tgt_pcd_img)
    for i in range(num_layers):
        batched_points_list_img[i] = torch.cat(batched_points_list_img[i])
        batched_lengths_list_img[i] = torch.tensor(batched_lengths_list_img[i]).int()
    batched_rgbs_0_list = torch.vstack(batched_rgbs_0_list)
    batched_rgbs_1_list = torch.vstack(batched_rgbs_1_list)
    batched_deps_0_list = torch.vstack(batched_deps_0_list)
    batched_deps_1_list = torch.vstack(batched_deps_1_list)
    batched_Rt_0_list = torch.vstack(batched_Rt_0_list)
    batched_Rt_1_list = torch.vstack(batched_Rt_1_list)
    batched_K_list = torch.vstack(batched_K_list)
    first_subsampling_dl = float(config['hybrid_feature_network']['KPFCN']['first_subsampling_dl'])
    conv_radius = float(config['hybrid_feature_network']['KPFCN']['conv_radius'])
    r_normal = first_subsampling_dl * conv_radius
    layer_blocks = []
    layer = 0
    input_points = []
    input_neighbors = []
    input_pools = []
    input_upsamples = []
    input_batches_len = []
    p2i_list = []
    i2p_list = []
    for block_i, block in enumerate(architectures):
        if 'global' in block or 'upsample' in block:
            break
        if not ('pool' in block or 'strided' in block):
            layer_blocks += [block]
            if block_i < len(architectures) - 1 and (not 'upsample' in architectures[block_i + 1]):
                continue
        if layer_blocks:
            if np.any(['deformable' in blck for blck in layer_blocks[:-1]]):
                r = r_normal * config['hybrid_feature_network']['KPFCN']['deform_radius'] / config['hybrid_feature_network']['KPFCN']['conv_radius']
            else:
                r = r_normal
            conv_i = batch_neighbors_kpconv(batched_points, batched_points, batched_lengths, batched_lengths, r, neighborhood_limits[layer])
            p2i_list.append(batch_neighbors_kpconv(batched_points_list_img[layer], batched_points, batched_lengths_list_img[layer], batched_lengths, r, config['hybrid_matching']['num_p2i']).long())
            i2p_list.append(batch_neighbors_kpconv(batched_points, batched_points_list_img[layer], batched_lengths, batched_lengths_list_img[layer], r, config['hybrid_matching']['num_i2p']).long())
        else:
            conv_i = torch.zeros((0, 1), dtype=torch.int64)
        if 'pool' in block or 'strided' in block:
            dl = 2 * r_normal / config['hybrid_feature_network']['KPFCN']['conv_radius']
            pool_p, pool_b = batch_grid_subsampling_kpconv(batched_points, batched_lengths, sampleDl=dl)
            if 'deformable' in block:
                r = r_normal * config['hybrid_feature_network']['KPFCN']['deform_radius'] / config['hybrid_feature_network']['KPFCN']['conv_radius']
            else:
                r = r_normal
            pool_i = batch_neighbors_kpconv(pool_p, batched_points, pool_b, batched_lengths, r, neighborhood_limits[layer])
            up_i = batch_neighbors_kpconv(batched_points, pool_p, batched_lengths, pool_b, 2 * r, neighborhood_limits[layer])
        else:
            pool_i = torch.zeros((0, 1), dtype=torch.int64)
            pool_p = torch.zeros((0, 3), dtype=torch.float32)
            pool_b = torch.zeros((0,), dtype=torch.int64)
            up_i = torch.zeros((0, 1), dtype=torch.int64)
        input_points += [batched_points.float()]
        input_neighbors += [conv_i.long()]
        input_pools += [pool_i.long()]
        input_upsamples += [up_i.long()]
        input_batches_len += [batched_lengths]
        batched_points = pool_p
        batched_lengths = pool_b
        r_normal *= 2
        layer += 1
        layer_blocks = []
    rots = []
    trans = []
    for i in range(len(input_batches_len[0])):
        euler_ab = np.random.rand(3) * np.pi * 2 / config['hybrid_feature_network']['KPFCN']['rot_factor']
        rot_ab = Rotation.from_euler('zyx', euler_ab).as_matrix().astype(np.float32)
        rots.append(torch.from_numpy(rot_ab))
    if config['hybrid_feature_network']['KPFCN']['rot_augment']:
        for i in range(num_layers):
            start_length = 0
            end_length = 0
            for j, batch in enumerate(input_batches_len[i]):
                end_length += batch
                point_raw = input_points[i][start_length:end_length]
                point_raw = torch.matmul(rots[j], point_raw.T).T
                input_points[i][start_length:end_length] = point_raw
                start_length += batch
    dict_inputs = {'points_img': [batched_src_pcd_img, batched_tgt_pcd_img], 'p2i_list': p2i_list, 'i2p_list': i2p_list, 'points': input_points, 'neighbors': input_neighbors, 'pools': input_pools, 'upsamples': input_upsamples, 'features': batched_features.float(), 'stack_lengths': input_batches_len, 'rgb_0': batched_rgbs_0_list, 'rgb_1': batched_rgbs_1_list, 'depth_0': batched_deps_0_list, 'depth_1': batched_deps_1_list, 'Rt_0': batched_Rt_0_list, 'Rt_1': batched_Rt_1_list, 'K': batched_K_list, 'uid': batched_uid, 'pics': {'ref': batched_ref_img_path, 'tgt': batched_tgt_img_path}}
    return dict_inputs
