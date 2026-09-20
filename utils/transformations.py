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

@torch.jit.script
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
