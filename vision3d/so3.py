from typing import Optional, Tuple, Union
import torch
from torch import Tensor
from torch.nn import functional as F
import numpy as np
from .numeric import safe_divide

def apply_rotation(points: Tensor, rotation: Tensor, normals: Optional[Tensor]=None) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    assert rotation.dim() == 2 or (rotation.dim() == 3 and points.dim() in (2, 3)), f'Incompatible shapes between points {tuple(points.shape)} and rotation {tuple(rotation.shape)}.'
    if normals is not None:
        assert points.shape == normals.shape, f'The shapes of points {tuple(points.shape)} and normals {tuple(normals.shape)} must be the same.'
    if rotation.dim() == 2:
        input_shape = points.shape
        points = points.reshape(-1, 3)
        points = torch.matmul(points, rotation.transpose(-1, -2))
        points = points.reshape(*input_shape)
        if normals is not None:
            normals = normals.reshape(-1, 3)
            normals = torch.matmul(normals, rotation.transpose(-1, -2))
            normals = normals.reshape(*input_shape)
    elif rotation.dim() == 3 and points.dim() == 3:
        points = torch.matmul(points, rotation.transpose(-1, -2))
        if normals is not None:
            normals = torch.matmul(normals, rotation.transpose(-1, -2))
    elif rotation.dim() == 3 and points.dim() == 2:
        points = points.unsqueeze(1)
        points = torch.matmul(points, rotation.transpose(-1, -2))
        points = points.squeeze(1)
        if normals is not None:
            normals = normals.unsqueeze(1)
            normals = torch.matmul(normals, rotation.transpose(-1, -2))
            normals = normals.squeeze(1)
    if normals is not None:
        return (points, normals)
    return points

def skew_symmetric_matrix(vector: Tensor) -> Tensor:
    vector_shape = vector.shape
    matrix_shape = vector_shape[:-1] + (9, 3)
    vector_to_skew = torch.zeros(size=matrix_shape, device=vector.device, dtype=vector.dtype)
    vector_to_skew[..., 1, 2] = -1.0
    vector_to_skew[..., 2, 1] = 1.0
    vector_to_skew[..., 3, 2] = 1.0
    vector_to_skew[..., 5, 0] = -1.0
    vector_to_skew[..., 6, 1] = -1.0
    vector_to_skew[..., 7, 0] = 1.0
    skew_shape = vector_shape[:-1] + (3, 3)
    skew = torch.matmul(vector_to_skew, vector.unsqueeze(-1)).view(*skew_shape)
    return skew

def rodrigues_rotation_formula(omega: Tensor, theta: Tensor) -> Tensor:
    input_shape = omega.shape
    omega = omega.view(-1, 3)
    theta = theta.view(-1)
    skew = skew_symmetric_matrix(omega)
    sin_value = torch.sin(theta).view(-1, 1, 1)
    cos_value = torch.cos(theta).view(-1, 1, 1)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0).expand_as(skew)
    rotation = eye + sin_value * skew + (1.0 - cos_value) * torch.matmul(skew, skew)
    output_shape = input_shape[:-1] + (3, 3)
    rotation = rotation.view(*output_shape)
    return rotation

def alignment_rotation_matrix(src_vector: Tensor, tgt_vector: Tensor, eps: float=1e-05) -> Tensor:
    src_normal = torch.linalg.norm(src_vector, dim=-1)
    tgt_normal = torch.linalg.norm(tgt_vector, dim=-1)
    assert torch.all(torch.gt(src_normal, eps)), 'Zero vector found in src_vector.'
    assert torch.all(torch.gt(tgt_normal, eps)), 'Zero vector found in tgt_vector.'
    src_vector = F.normalize(src_vector, p=2, dim=-1)
    tgt_vector = F.normalize(tgt_vector, p=2, dim=-1)
    src_skew = skew_symmetric_matrix(src_vector)
    phi = torch.matmul(src_skew, tgt_vector.unsqueeze(-1)).squeeze(-1)
    opposite = torch.lt((src_vector * tgt_vector).sum(dim=-1), 0.0)
    for i in range(2):
        masks = (torch.linalg.norm(phi, dim=-1) < eps) & opposite
        if not torch.any(masks):
            break
        aux_vector = torch.zeros_like(tgt_vector)
        aux_vector[..., i] = 1.0
        new_phi = torch.matmul(src_skew, aux_vector.unsqueeze(-1)).squeeze(-1)
        new_phi = F.normalize(new_phi, p=2, dim=-1) * np.pi
        phi = torch.where(masks, new_phi, phi)
    rotation = axis_angle_to_rotation_matrix(phi)
    return rotation

def quaternion_product(x: Tensor, y: Tensor) -> Tensor:
    xw, xx, xy, xz = torch.split(x, 1, dim=-1)
    yw, yx, yy, yz = torch.split(y, 1, dim=-1)
    zw = xw * yw - xx * yx - xy * yy - xz * yz
    zx = xx * yw + xw * yx + xy * yz - xz * yy
    zy = xy * yw + xw * yy + xz * yx - xx * yz
    zz = xz * yw + xw * yz + xx * yy - xy * yx
    z = torch.cat([zw, zx, zy, zz], dim=-1)
    return z

def quaternion_conjugate(q: Tensor) -> Tensor:
    qw, qx, qy, qz = torch.split(q, 1, dim=-1)
    conjugate = torch.cat([qw, -qx, -qy, -qz], dim=-1)
    return conjugate

def quaternion_rotate(q: Tensor, x: Tensor) -> Tensor:
    q = F.normalize(q, p=2, dim=-1)
    quaternion_x = torch.cat([torch.zeros_like(x[..., :1]), x], dim=-1)
    conj_q = quaternion_conjugate(q)
    quaternion_y = quaternion_product(quaternion_product(q, quaternion_x), conj_q)
    y = quaternion_y[..., 1:]
    return y

def quaternion_to_rotation_matrix(q: Tensor) -> Tensor:
    q = F.normalize(q, p=2, dim=-1)
    qw, qx, qy, qz = torch.split(q, 1, dim=-1)
    r00 = 1.0 - 2.0 * (qy ** 2 + qz ** 2)
    r01 = 2.0 * (qx * qy - qz * qw)
    r02 = 2.0 * (qx * qz + qy * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx ** 2 + qz ** 2)
    r12 = 2.0 * (qy * qz - qx * qw)
    r20 = 2.0 * (qx * qz - qy * qw)
    r21 = 2.0 * (qy * qz + qx * qw)
    r22 = 1.0 - 2.0 * (qx ** 2 + qy ** 2)
    rotation_shape = q.shape[:-1] + (3, 3)
    rotation = torch.cat([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).view(*rotation_shape)
    return rotation

def rotation_matrix_to_quaternion(rotation: Tensor, eps: float=1e-06) -> Tensor:
    flatten_shape = rotation.shape[:-2] + (9,)
    rotation = rotation.view(*flatten_shape)
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = torch.split(rotation, 1, dim=-1)
    trace = r00 + r11 + r22
    condition1 = trace > eps
    condition2 = ~condition1 & (r00 - r11 > eps) & (r00 - r22 > eps)
    condition3 = ~condition1 & (r11 - r00 > eps) & (r11 - r22 > eps)
    condition4 = ~condition1 & (r22 - r00 > eps) & (r22 - r11 > eps)
    t = torch.sqrt(1.0 + trace)
    s = safe_divide(0.5, t)
    qw = 0.5 * t
    qx = (r21 - r12) * s
    qy = (r02 - r20) * s
    qz = (r10 - r01) * s
    q1 = torch.cat([qw, qx, qy, qz], dim=-1)
    t = torch.sqrt(1.0 + r00 - r11 - r22)
    s = safe_divide(0.5, t)
    qw = (r21 - r12) * s
    qx = 0.5 * t
    qy = (r10 + r01) * s
    qz = (r02 + r20) * s
    q2 = torch.cat([qw, qx, qy, qz], dim=-1)
    t = torch.sqrt(1.0 + r11 - r00 - r22)
    s = safe_divide(0.5, t)
    qw = (r02 - r20) * s
    qx = (r10 + r01) * s
    qy = 0.5 * t
    qz = (r21 + r12) * s
    q3 = torch.cat([qw, qx, qy, qz], dim=-1)
    t = torch.sqrt(1.0 + r22 - r00 - r11)
    s = safe_divide(0.5, t)
    qw = (r10 - r01) * s
    qx = (r02 + r20) * s
    qy = (r21 + r12) * s
    qz = 0.5 * t
    q4 = torch.cat([qw, qx, qy, qz], dim=-1)
    q = q1
    q = torch.where(condition2, q2, q)
    q = torch.where(condition3, q3, q)
    q = torch.where(condition4, q4, q)
    return q

def quaternion_to_axis_angle(q: Tensor) -> Tensor:
    q = F.normalize(q, p=2, dim=-1)
    cos_half = q[..., :1]
    sin_half = torch.linalg.norm(q[..., 1:], dim=-1, keepdim=True)
    theta = 2.0 * torch.where(cos_half < 0.0, torch.atan2(-sin_half, -cos_half), torch.atan2(sin_half, cos_half))
    omega = F.normalize(q[..., 1:], dim=-1)
    phi = omega * theta
    return phi

def axis_angle_to_quaternion(phi: Tensor) -> Tensor:
    theta = torch.linalg.norm(phi, dim=-1, keepdim=True)
    omega = safe_divide(phi, theta)
    q = torch.cat([torch.cos(0.5 * theta), omega * torch.sin(0.5 * theta)], dim=-1)
    return q

def axis_angle_to_rotation_matrix(phi: Tensor) -> Tensor:
    theta = torch.linalg.norm(phi, dim=-1)
    omega = safe_divide(phi, theta.unsqueeze(-1))
    rotation = rodrigues_rotation_formula(omega, theta)
    return rotation

def rotation_matrix_to_axis_angle(rotation: Tensor) -> Tensor:
    q = rotation_matrix_to_quaternion(rotation)
    phi = quaternion_to_axis_angle(q)
    return phi

def rotation_matrix_to_axis_angle_naive(rotation: Tensor, eps: float=1e-05) -> Tensor:
    phi_shape = rotation.shape[:-2] + (3,)
    trace = rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2]
    cos_theta = torch.clamp(0.5 * (trace - 1.0), min=-1.0, max=1.0)
    theta = torch.acos(cos_theta)
    condition2 = torch.gt(cos_theta, 1.0 - eps)
    condition3 = torch.lt(cos_theta, -1.0 + eps)
    r_x = rotation[..., 2, 1] - rotation[..., 1, 2]
    r_y = rotation[..., 0, 2] - rotation[..., 2, 0]
    r_z = rotation[..., 1, 0] - rotation[..., 0, 1]
    omega = safe_divide(torch.stack([r_x, r_y, r_z], dim=-1), 2.0 * torch.sin(theta).unsqueeze(-1))
    phi_1 = theta * omega
    phi_2 = torch.zeros(size=phi_shape).to(rotation.device)
    q = rotation_matrix_to_quaternion(rotation)
    phi_3 = theta * F.normalize(q[..., 1:], p=2, dim=-1)
    phi = phi_1
    phi = torch.where(condition2.unsqueeze(-1), phi_2, phi)
    phi = torch.where(condition3.unsqueeze(-1), phi_3, phi)
    return phi
