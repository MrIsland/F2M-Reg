import os, sys
import torch
import numpy as np
import torch.nn as nn
from model.feature_hybrid.model_util import nn_gather

class CalculateInlierRatio(nn.Module):

    def __init__(self, ir_threshold=0.1, fmr_threshold=0.05, rr_threshold=0.2):
        super(CalculateInlierRatio, self).__init__()
        self.ir_threshold = ir_threshold
        self.fmr_threshold = fmr_threshold
        self.rr_threshold = rr_threshold
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def apply_transform(self, points, transform_mat):
        R = transform_mat[:3, :3]
        t = transform_mat[:3, 3]
        transformed_points = torch.matmul(points, R.t()) + t
        return transformed_points

    def forward(self, correspondence, src_pcd, tgt_pcd, vps_gt, T_preds=None):
        corr_P_idx, corr_Q_idx, weights, _ = correspondence
        batch_ir = []
        batch_fmr = []
        batch_rr = []
        batch_rmse = []
        batch_size = len(corr_P_idx)
        for i in range(batch_size):
            idx_P = corr_P_idx[i].to(self.device)
            idx_Q = corr_Q_idx[i].to(self.device)
            p_point = src_pcd[i][idx_P]
            q_point = tgt_pcd[i][idx_Q]
            T_gt = vps_gt[0][i]
            T_gt = T_gt.to(self.device)
            if len(p_point) > 0:
                p_transformed_gt = self.apply_transform(p_point, T_gt)
                dists = torch.norm(p_transformed_gt - q_point, p=2, dim=1)
                num_inliers = (dists <= self.ir_threshold).sum().float()
                num_total = float(len(p_point))
                ir = num_inliers / num_total
            else:
                ir = torch.tensor(0.0).to(self.device)
            is_fmr = ir >= self.fmr_threshold
            batch_ir.append(ir)
            batch_fmr.append(is_fmr.float())
            if T_preds is not None:
                T_pred = T_preds[0][i].to(self.device)
                full_src = src_pcd[i].to(self.device)
                p_gt_full = self.apply_transform(full_src, T_gt)
                p_pred_full = self.apply_transform(full_src, T_pred)
                mse = torch.mean(torch.norm(p_gt_full - p_pred_full, dim=1) ** 2)
                rmse = torch.sqrt(mse)
                is_rr = rmse < self.rr_threshold
                batch_rmse.append(rmse)
                batch_rr.append(is_rr.float())
            else:
                batch_rr.append(torch.tensor(0.0).to(self.device))
        results = {'IR': torch.stack(batch_ir), 'FMR': torch.stack(batch_fmr), 'RR': torch.stack(batch_rr), 'RMSE': torch.stack(batch_rmse)}
        return results
