import os, sys
import torch
import numpy as np
import torch.nn as nn
from model.feature_hybrid.model_util import nn_gather
from utils.model_utils import mse2psnr, compute_loss, compute_loss_topk
from model.feature_hybrid.correspondence import get_correspondences_cpu
from utils.common import *

class CalculatePSNRAndOverlap(nn.Module):

    def __init__(self, threshold):
        super(CalculatePSNRAndOverlap, self).__init__()
        self.threshold = threshold
        self.device = 'cuda'

    def transform_pcd(self, pose, pcd):
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(pcd)
        point_cloud.transform(pose)
        return np.array(point_cloud.points)

    def forward_overlap(self, src_pcd, tgt_pcd, gt_vps, K=1):
        overlap_list = []
        for i in range(src_pcd.shape[0]):
            mask1 = (src_pcd[i].cpu() == torch.tensor([0.0, 0.0, 0.0])).all(dim=1)
            mask2 = (tgt_pcd[i].cpu() == torch.tensor([0.0, 0.0, 0.0])).all(dim=1)
            mask1 = torch.nonzero(~mask1)
            mask2 = torch.nonzero(~mask2)
            _src_pcd = src_pcd[i][mask1].squeeze()
            _tgt_pcd = tgt_pcd[i][mask2].squeeze()
            corr = get_correspondences_cpu(to_o3d_pcd(_src_pcd), to_o3d_pcd(_tgt_pcd), torch.cat([gt_vps[0][i].cpu(), torch.FloatTensor([[0, 0, 0, 1]])]), self.threshold, K=K)
            overlap_list.append(corr.shape[0] / _src_pcd.shape[0])
        return overlap_list

    def forward_psnr(self, src_pcd, tgt_pcd, src_rgb, tgt_rgb, gt_vps, K=1):
        _src_rgb, _tgt_rgb = (src_rgb.permute(0, 2, 3, 1).reshape(src_rgb.shape[0], -1, 3), tgt_rgb.permute(0, 2, 3, 1).reshape(tgt_rgb.shape[0], -1, 3))
        psnr_list = []
        for i in range(src_pcd.shape[0]):
            mask1 = (src_pcd[i].cpu() == torch.tensor([0.0, 0.0, 0.0])).all(dim=1)
            mask2 = (tgt_pcd[i].cpu() == torch.tensor([0.0, 0.0, 0.0])).all(dim=1)
            mask1 = torch.nonzero(~mask1)
            mask2 = torch.nonzero(~mask2)
            _src_pcd = src_pcd[i][mask1].squeeze()
            _tgt_pcd = tgt_pcd[i][mask2].squeeze()
            corr = get_correspondences_cpu(to_o3d_pcd(_src_pcd), to_o3d_pcd(_tgt_pcd), torch.cat([gt_vps[0][i].cpu(), torch.FloatTensor([[0, 0, 0, 1]])]), self.threshold, K=K)
            if corr.shape[0] == 0:
                psnr_list.append(torch.tensor([0]))
                continue
            assert corr[:, 0].shape[0] != 0
            _src_rgb_tmp = _src_rgb[i][corr[:, 0]]
            _tgt_rgb_tmp = _tgt_rgb[i][corr[:, 1]]
            rgb_loss = compute_loss(_src_rgb_tmp, _tgt_rgb_tmp)
            psnr = mse2psnr(rgb_loss)
            psnr_list.append(psnr)
        return psnr_list

    def forward(self, src_pcd, tgt_pcd, src_rgb, tgt_rgb, gt_vps, K=1):
        _src_rgb, _tgt_rgb = (src_rgb.permute(0, 2, 3, 1).reshape(src_rgb.shape[0], -1, 3), tgt_rgb.permute(0, 2, 3, 1).reshape(tgt_rgb.shape[0], -1, 3))
        psnr_list = []
        overlap_list = []
        for i in range(src_pcd.shape[0]):
            mask1 = (src_pcd[i].cpu() == torch.tensor([0.0, 0.0, 0.0])).all(dim=1)
            mask2 = (tgt_pcd[i].cpu() == torch.tensor([0.0, 0.0, 0.0])).all(dim=1)
            mask1 = torch.nonzero(~mask1)
            mask2 = torch.nonzero(~mask2)
            _src_pcd = src_pcd[i][mask1].squeeze()
            _tgt_pcd = tgt_pcd[i][mask2].squeeze()
            corr = get_correspondences_cpu(to_o3d_pcd(_src_pcd), to_o3d_pcd(_tgt_pcd), torch.cat([gt_vps[0][i].cpu(), torch.FloatTensor([[0, 0, 0, 1]])]), self.threshold, K=K)
            overlap_list.append(corr.shape[0] / _src_pcd.shape[0])
            if corr.shape[0] == 0:
                psnr_list.append(torch.tensor([0]))
                continue
            assert corr[:, 0].shape[0] != 0
            _src_rgb_tmp = _src_rgb[i][corr[:, 0]]
            _tgt_rgb_tmp = _tgt_rgb[i][corr[:, 1]]
            rgb_loss = compute_loss_topk(_src_rgb_tmp, _tgt_rgb_tmp)
            psnr = mse2psnr(rgb_loss)
            psnr_list.append(psnr)
        return (overlap_list, psnr_list)
