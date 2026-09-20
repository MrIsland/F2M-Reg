import torch
import torch.optim as optim
import numpy as np
import cv2
from Dataset.ThreeMatch_Hybrid import ThreeMatch_Hybrid
from Dataset.ScanNet_Hybrid import ScanNet_Hybrid
from Dataset.ThreeMatch_Valid_Hybrid import ThreeMatch_Valid_Hybrid
from Dataset.ScanNet_Valid_Hybrid import ScanNet_Valid_Hybrid
from Dataset.Sim_rgbd_Hybrid import Sim_RGBD_Hybrid
from utils.common import grayscale
from tqdm import tqdm
import time
import collections
from .builder import collate_fn_hybrid, collate_fn_geo, calibrate_neighbors
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def get_dataset_hybrid(config, split='train', neighborhood_limits=None):
    if config['hybrid_matching']['input_type'] == 'hybrid':
        collate_fn = collate_fn_hybrid
    elif config['hybrid_matching']['input_type'] == 'geo':
        collate_fn = collate_fn_geo
    else:
        raise ValueError('Unsupported input_type')
    if config['name'] == 'Sim_RGBD':
        dataset = Sim_RGBD_Hybrid(config, config['pkl'][split]['data_path'], split)
    elif config['name'] == '3DMatch':
        dataset = ThreeMatch_Hybrid(config, config['pkl'][split]['data_path'], split)
    elif config['name'] == 'ScanNet':
        dataset = ScanNet_Hybrid(config, config['pkl'][split]['data_path'], split)
    else:
        raise ValueError('Unsupported dataset')
    if neighborhood_limits is None:
        if config['type'] == 'sim':
            neighborhood_limits = calibrate_neighbors(dataset, config, collate_fn=collate_fn)
        elif config['type'] == 'real':
            neighborhood_limits = []
            for i in range(dataset.scenes_id.shape[0]):
                dataset.update_current_scene(i)
                neighborhood_limits.append(calibrate_neighbors(dataset, config, collate_fn=collate_fn))
    print('\n neighborhood:', neighborhood_limits)
    return (dataset, neighborhood_limits, collate_fn)

def get_dataset_hybrid_valid(config, split='valid', valid_name='ScanNet', neighborhood_limits=None):
    if config['hybrid_matching']['input_type'] == 'hybrid':
        collate_fn = collate_fn_hybrid
    elif config['hybrid_matching']['input_type'] == 'geo':
        collate_fn = collate_fn_geo
    else:
        raise ValueError('Unsupported input_type')
    if valid_name == 'Sim_RGBD':
        dataset = Sim_RGBD_Hybrid(config, config['pkl'][split]['data_path'], split)
    elif valid_name == '3DMatch':
        dataset = ThreeMatch_Valid_Hybrid(config, config['pkl'][split]['data_path'], split)
    elif valid_name == 'ScanNet':
        dataset = ScanNet_Valid_Hybrid(config, config['pkl'][split]['data_path'], split)
    else:
        raise ValueError('Unsupported dataset')
    if valid_name == 'ScanNet':
        nei = np.array([30, 30, 35])
    else:
        nei = np.array([37, 18, 22])
    return (dataset, nei, collate_fn)

def get_camera_rays(H, W, fx, fy=None, cx=None, cy=None, type='OpenGL'):
    i, j = torch.meshgrid(torch.arange(W, dtype=torch.float32), torch.arange(H, dtype=torch.float32), indexing='xy')
    if cx is None:
        cx, cy = (0.5 * W, 0.5 * H)
    if fy is None:
        fy = fx
    if type == 'OpenGL':
        dirs = torch.stack([(i - cx) / fx, -(j - cy) / fy, -torch.ones_like(i)], -1)
    elif type == 'OpenCV':
        dirs = torch.stack([(i - cx) / fx, (j - cy) / fy, torch.ones_like(i)], -1)
    else:
        raise NotImplementedError()
    rays_d = dirs
    return rays_d
