import os
import numpy as np
import torch
from pytorch3d.transforms import so3_relative_angle, so3_rotation_angle
from torch.nn import functional as F

def evaluate_pose_Rt(pr, gt, scaled=False):
    if pr.shape == (4, 4):
        pr = pr[:3, :]
    if gt.shape == (4, 4):
        gt = gt[:3, :]
    if pr.shape == (3, 4):
        pr = pr.unsqueeze(0)
    if gt.shape == (3, 4):
        gt = gt.unsqueeze(0)
    assert pr.shape[1] == 3 and pr.shape[2] == 4, 'pose should be Rt (3x4)'
    assert pr.shape == gt.shape, 'pr.shape: {};  gt.shape:  {}'.format(pr.shape, gt.shape)
    pr_t = pr[:, :, 3:4]
    pr_R = pr[:, :, 0:3]
    gt_t = gt[:, :, 3:4]
    gt_R = gt[:, :, 0:3]
    R_error = so3_relative_angle(pr_R, gt_R)
    R_mag = so3_rotation_angle(gt_R)
    R_error = R_error * 180.0 / np.pi
    R_mag = R_mag * 180.0 / np.pi
    t_abs_error = (pr_t - gt_t).norm(p=2, dim=1)
    t_mag = gt_t.norm(p=2, dim=1)
    t_ang_error = F.cosine_similarity(pr_t, gt_t, 1, 1e-08).acos()
    t_mag = t_mag * 100.0
    t_abs_error = t_abs_error * 100.0
    t_ang_error = t_ang_error * 180.0 / np.pi
    output = {'vp-mag_R': R_mag, 'vp_mag_t': t_mag, 'vp-error_R': R_error, 'vp-error_t': t_abs_error, 'vp-error_t-radian': t_ang_error}
    if scaled:
        scaling = (gt_t * pr_t).sum(dim=1) / (gt_t * gt_t).sum(dim=1).clamp(min=1e-09)
        gt_t_scaled = gt_t * scaling[:, None]
        t_rel_error = (pr_t - gt_t_scaled).norm(p=2, dim=1)
        output['vp-error_t-scaled'] = t_rel_error
    return output
