from typing import Optional
import torch
from .model_util import nn_gather
import torch
from pytorch3d import transforms as pt3d_T

@torch.jit.script
def invert_quaternion(quat):
    return quat * torch.tensor([1, -1, -1, -1]).to(quat)

@torch.jit.script
def normalize_quaternion(quat):
    norm = quat.norm(p=2, dim=-1, keepdim=True)
    w = quat[..., 0:1]
    w = torch.where(norm < 1e-09, w + 1, w)
    quat = torch.cat((w, quat[..., 1:]), dim=-1)
    norm = quat.norm(p=2, dim=-1, keepdim=True)
    quat = quat / quat.norm(p=2, dim=-1, keepdim=True)
    return quat

@torch.jit.script
def quaternion_distance(q0, q1):
    w_rel = (q0 * q1).sum(dim=1)
    w_rel = w_rel.clamp(min=-1, max=1)
    q_rel_error = 2 * w_rel.abs().acos()
    return q_rel_error

@torch.jit.script
def normalize_qt(params):
    t = params[:, 4:7]
    q = params[:, 0:4]
    q = normalize_quaternion(q)
    return torch.cat((q, t), dim=-1)

@torch.jit.script
def apply_quaternion(quaternion, point):
    if point.size(-1) != 3:
        raise ValueError(f'Points are not in 3D, f{point.shape}.')
    real_parts = point.new_zeros(point.shape[:-1] + (1,))
    point_as_quaternion = torch.cat((real_parts, point), -1)
    out = pt3d_T.quaternion_raw_multiply(pt3d_T.quaternion_raw_multiply(quaternion, point_as_quaternion), invert_quaternion(quaternion))
    return out[..., 1:]

def random_qt(batch_size: int, q_mag: float, t_mag: float):
    assert q_mag >= 0.0 and q_mag < 1.57, 'Rotation angle has to be between 0 and pi/2'
    h_mag = torch.ones(batch_size, 1) * q_mag / 2.0
    q_w = h_mag.cos()
    q_xyz = torch.randn(batch_size, 3)
    q_xyz = q_xyz / q_xyz.norm(p=2, dim=1, keepdim=True) * h_mag.sin()
    t = torch.randn(batch_size, 3)
    t = t / t.norm(p=2, dim=1, keepdim=True)
    param = torch.cat((q_w, q_xyz, t), dim=1)
    return param

@torch.jit.script
def transform_points_qt(points: torch.Tensor, viewpoint: torch.Tensor, inverse: bool=False):
    N, D = viewpoint.shape
    assert D == 7, '3 translation and 4 quat '
    q = viewpoint[:, None, 0:4]
    t = viewpoint[:, None, 4:7]
    q = normalize_quaternion(q)
    if inverse:
        points = points - t
        points = apply_quaternion(invert_quaternion(q), points)
    else:
        points = apply_quaternion(q, points)
        points = points + t
    return points

def transform_points_Rt(points: torch.Tensor, viewpoint: torch.Tensor, inverse: bool=False):
    if viewpoint.shape == (3, 4):
        viewpoint = viewpoint.unsqueeze(0)
    N, H, W = viewpoint.shape
    assert H == 3 and W == 4, 'Rt is B x 3 x 4 '
    t = viewpoint[:, :, 3]
    r = viewpoint[:, :, 0:3]
    r = r.transpose(1, 2).contiguous()
    if inverse:
        points = points - t[:, None, :]
        points = points.bmm(r.inverse())
    else:
        points = points.bmm(r)
        points = points + t[:, None, :]
    return points

def align(corres, P, Q, align_cfg=None, gt_pose=None, return_chamfer=False):
    corr_P_idx, corr_Q_idx, weights, _ = corres
    corr_P = nn_gather(P, corr_P_idx)
    corr_Q = nn_gather(Q, corr_Q_idx)
    Rt = randomized_weighted_procrustes(corr_P, corr_Q, weights, align_cfg)
    corr_P_rot = transform_points_Rt(corr_P, Rt)
    dist_PQ = (corr_P_rot - corr_Q).norm(p=2, dim=2)
    weights_norm = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-09)
    corr_loss = (weights_norm * dist_PQ).sum(dim=1)
    return (Rt, corr_loss)

def randomized_weighted_procrustes(pts_ref, pts_tar, weights, align_cfg=None):
    batch_size, num_pts, _ = pts_ref.shape
    N = align_cfg['num_seeds']
    subset = align_cfg['point_ratio']
    if subset < 1.0:
        num_matches = int(subset * num_pts)
        indices = torch.LongTensor(batch_size, N, num_matches).to(device=pts_ref.device)
    else:
        num_matches = num_pts
    pts_ref_c = pts_ref.unsqueeze(1).repeat(1, N, 1, 1)
    pts_tar_c = pts_tar.unsqueeze(1).repeat(1, N, 1, 1)
    if subset < 1.0:
        indices.random_(num_pts)
        pts_ref_c = pts_ref_c.gather(2, indices.unsqueeze(3).repeat(1, 1, 1, 3))
        pts_tar_c = pts_tar_c.gather(2, indices.unsqueeze(3).repeat(1, 1, 1, 3))
        if weights is not None:
            weights_c = weights.unsqueeze(1).repeat(1, N, 1)
            weights_c = weights_c.gather(2, indices)
        else:
            weights_c = None
    elif weights is not None:
        weights_c = weights.unsqueeze(1).repeat(1, N, 1)
    else:
        weights_c = None
    pts_ref_c = pts_ref_c.view(batch_size * N, num_matches, 3).contiguous()
    pts_tar_c = pts_tar_c.view(batch_size * N, num_matches, 3).contiguous()
    weights_c = weights_c.view(batch_size * N, num_matches).contiguous()
    Rt = paired_svd(pts_ref_c, pts_tar_c, weights_c)
    Rt = Rt.view(batch_size, N, 3, 4).contiguous()
    best_loss = 10000000000.0 * torch.ones(batch_size).to(pts_ref)
    best_seed = -1 * torch.ones(batch_size).int()
    for k in range(N):
        c_Rt = Rt[:, k]
        pts_ref_rot = transform_points_Rt(pts_ref, c_Rt, inverse=False)
        c_chamfer = (pts_ref_rot - pts_tar).norm(dim=2, p=2)
        if weights is not None:
            c_chamfer = weights * c_chamfer
        c_chamfer = c_chamfer.mean(dim=1)
        better_indices = (c_chamfer < best_loss).detach()
        best_loss[better_indices] = c_chamfer[better_indices]
        best_seed[better_indices] = k
    Rt = Rt[torch.arange(batch_size), best_seed.long()]
    return Rt

@torch.jit.script
def paired_svd(X, Y, weights: Optional[torch.Tensor]=None):
    X = X.double()
    Y = Y.double()
    if weights is not None:
        eps = 1e-05
        weights = weights.double()
        weights = weights.unsqueeze(2)
        weights = weights / (weights.sum(dim=1, keepdim=True) + eps)
        X_mean = (X * weights).sum(dim=1, keepdim=True)
        Y_mean = (Y * weights).sum(dim=1, keepdim=True)
        X_c = weights * (X - X_mean)
        Y_c = weights * (Y - Y_mean)
    else:
        X_mean = X.mean(dim=1, keepdim=True)
        Y_mean = Y.mean(dim=1, keepdim=True)
        X_c = X - X_mean
        Y_c = Y - Y_mean
    reflect = torch.eye(3).to(X)
    reflect[2, 2] = -1
    H = torch.matmul(X_c.transpose(1, 2).contiguous(), Y_c)
    U, S, V = torch.svd(H)
    U_t = U.transpose(2, 1).contiguous()
    R = torch.matmul(V, U_t)
    R_det = torch.det(R)
    V_ref = torch.matmul(V, reflect[None, :, :])
    R_ref = torch.matmul(V_ref, U_t)
    R = torch.where(R_det[:, None, None] < 0, R_ref, R)
    t = Y_mean[:, 0, :, None] - torch.matmul(R, X_mean[:, 0, :, None])
    Rt = torch.cat((R, t[:, :, 0:1]), dim=2)
    return Rt.float()
