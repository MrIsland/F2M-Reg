from config import load_config, update_recursive, parse_args
import os, sys
import matplotlib.pyplot as plt
import torch
import numpy as np
import yaml
import cv2
import argparse
import torch.nn.functional as F
import collections
import trimesh, random
import open3d as o3d
import copy
import marching_cubes as mcubes
from scipy.spatial.transform import Rotation
from utils import camera
from utils.SE3 import *
from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix, rotation_6d_to_matrix, quaternion_to_axis_angle
trans_t = lambda t: torch.Tensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, t], [0, 0, 0, 1]]).float()
rot_phi = lambda phi: torch.Tensor([[1, 0, 0, 0], [0, np.cos(phi), -np.sin(phi), 0], [0, np.sin(phi), np.cos(phi), 0], [0, 0, 0, 1]]).float()
rot_theta = lambda th: torch.Tensor([[np.cos(th), 0, -np.sin(th), 0], [0, 1, 0, 0], [np.sin(th), 0, np.cos(th), 0], [0, 0, 0, 1]]).float()

def grayscale(colors):
    gray = lambda rgb: np.dot(rgb[..., :3], [0.299, 0.587, 0.114])
    gray_img = gray(colors)
    return gray_img

def depth2pcl(depth_img, intrinsic, depth_scale):
    fx, fy, cx, cy = (intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2])
    H, W = depth_img.shape
    h, w = np.mgrid[0:H, 0:W]
    z = depth_img / depth_scale
    x = (w - cx) * z / fx
    y = (h - cy) * z / fy
    point_cloud = np.stack([x, y, z], -1).reshape(-1, 3)
    index = point_cloud[:, -1] == 0
    ori_point_cloud = np.stack([x, y, z], -1)
    return (np.delete(point_cloud, index, axis=0), ori_point_cloud)

def pixel2pcl_procrustes(pixels, depth_imgs, intrinsic, depth_scale, matches, match_id):
    fx, fy, cx, cy = (intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2])
    x3d = []
    for i in range(len(matches)):
        depth_img = torch.FloatTensor(depth_imgs[matches[i][match_id]].astype(np.float32)).to(pixels)
        z = depth_img[pixels[i, :, 1].int(), pixels[i, :, 0].int()] / depth_scale
        x = (pixels[i, :, 0] - cx) * z / fx
        y = (pixels[i, :, 1] - cy) * z / fy
        point_cloud = torch.stack([x, y, z], -1)
        x3d.append(point_cloud)
    return x3d

def pixel2pcl(pixels, depth_imgs, intrinsic, depth_scale, matches):
    fx, fy, cx, cy = (intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2])
    pixels = pixels.detach().cpu().numpy()
    x3d = []
    for i in range(len(matches)):
        z = depth_imgs[matches[i][0]][pixels.astype(int)[i, :, 1], pixels.astype(int)[i, :, 0]] / depth_scale
        x = (pixels[i, :, 0] - cx) * z / fx
        y = (pixels[i, :, 1] - cy) * z / fy
        point_cloud = np.stack([x, y, z], -1)
        x3d.append(point_cloud)
    x3d = torch.from_numpy(np.array(x3d))
    return x3d

def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret

def matrix_to_axis_angle(rot):
    return quaternion_to_axis_angle(matrix_to_quaternion(rot))

def at_to_transform_matrix(rot, trans):
    bs = rot.shape[0]
    T = torch.eye(4).to(rot)[None, ...].repeat(bs, 1, 1)
    R = axis_angle_to_matrix(rot)
    T[:, :3, :3] = R
    T[:, :3, 3] = trans
    return T

def axis_angle_to_matrix(data):
    batch_dims = data.shape[:-1]
    theta = torch.norm(data, dim=-1, keepdim=True)
    omega = data / theta
    omega1 = omega[..., 0:1]
    omega2 = omega[..., 1:2]
    omega3 = omega[..., 2:3]
    zeros = torch.zeros_like(omega1)
    K = torch.concat([torch.concat([zeros, -omega3, omega2], dim=-1)[..., None, :], torch.concat([omega3, zeros, -omega1], dim=-1)[..., None, :], torch.concat([-omega2, omega1, zeros], dim=-1)[..., None, :]], dim=-2)
    I = torch.eye(3).expand(*batch_dims, 3, 3).to(data)
    return I + torch.sin(theta).unsqueeze(-1) * K + (1.0 - torch.cos(theta).unsqueeze(-1)) * (K @ K)

def qt_to_transform_matrix(rot, trans):
    bs = rot.shape[0]
    T = torch.eye(4).to(rot)[None, ...].repeat(bs, 1, 1)
    R = quaternion_to_matrix(rot)
    T[:, :3, :3] = R
    T[:, :3, 3] = trans
    return T

def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f'Invalid rotation matrix shape {matrix.shape}.')
    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(matrix.reshape(batch_dim + (9,)), dim=-1)
    q_abs = _sqrt_positive_part(torch.stack([1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], dim=-1))
    quat_by_rijk = torch.stack([torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1), torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1), torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1), torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1)], dim=-2)
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    return quat_candidates[F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(batch_dim + (4,))

def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack((1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r), two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r), two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))

@torch.no_grad()
def extract_mesh(query_fn, config, bounding_box, marching_cube_bound=None, color_func=None, voxel_size=None, resolution=None, isolevel=0.0, scene_name='', mesh_savepath=''):
    if marching_cube_bound is None:
        marching_cube_bound = bounding_box
    x_min, y_min, z_min = marching_cube_bound[:, 0]
    x_max, y_max, z_max = marching_cube_bound[:, 1]
    tx, ty, tz = getVoxels(x_max, x_min, y_max, y_min, z_max, z_min, voxel_size, resolution)
    query_pts = torch.stack(torch.meshgrid(tx, ty, tz, indexing='ij'), -1).to(torch.float32)
    sh = query_pts.shape
    flat = query_pts.reshape([-1, 3]).to(bounding_box[:, 0])
    if config['grid']['tcnn_encoding']:
        flat = (flat - bounding_box[:, 0]) / (bounding_box[:, 1] - bounding_box[:, 0])
    fn = get_batch_query_fn(query_fn)
    chunk = 1024 * 64
    raw = [fn(flat, i, i + chunk).cpu().data.numpy() for i in range(0, flat.shape[0], chunk)]
    raw = np.concatenate(raw, 0).astype(np.float32)
    raw = np.reshape(raw, list(sh[:-1]) + [-1])
    print('Running Marching Cubes')
    vertices, triangles = mcubes.marching_cubes(raw.squeeze(), isolevel, truncation=3.0)
    print('done', vertices.shape, triangles.shape)
    vertices[:, :3] /= np.array([[tx.shape[0] - 1, ty.shape[0] - 1, tz.shape[0] - 1]])
    tx = tx.cpu().data.numpy()
    ty = ty.cpu().data.numpy()
    tz = tz.cpu().data.numpy()
    scale = np.array([tx[-1] - tx[0], ty[-1] - ty[0], tz[-1] - tz[0]])
    offset = np.array([tx[0], ty[0], tz[0]])
    vertices[:, :3] = scale[np.newaxis, :] * vertices[:, :3] + offset
    vertices[:, :3] = vertices[:, :3] / config['data']['sc_factor'] - config['data']['translation']
    if color_func is not None:
        if config['grid']['tcnn_encoding']:
            vert_flat = (torch.from_numpy(vertices).to(bounding_box) - bounding_box[:, 0]) / (bounding_box[:, 1] - bounding_box[:, 0])
        fn_color = get_batch_query_fn(color_func, 1)
        chunk = 1024 * 64
        raw = [fn_color(vert_flat, i, i + chunk).cpu().data.numpy() for i in range(0, vert_flat.shape[0], chunk)]
        sh = vert_flat.shape
        raw = np.concatenate(raw, 0).astype(np.float32)
        color = np.reshape(raw, list(sh[:-1]) + [-1])
        mesh = trimesh.Trimesh(vertices, triangles, process=False, vertex_colors=color)
    else:
        mesh = trimesh.Trimesh(vertices, triangles, process=False)
    os.makedirs(os.path.split(mesh_savepath)[0], exist_ok=True)
    mesh.export(mesh_savepath)
    print('Mesh saved')
    return mesh

def get_batch_query_fn(query_fn, num_args=1):
    if num_args == 1:
        fn = lambda f, i0, i1: query_fn(f[i0:i1, None, :])
    else:
        fn = lambda f, f1, i0, i1: query_fn(f[i0:i1, None, :], f1[i0:i1, :])
    return fn

def getVoxels(x_max, x_min, y_max, y_min, z_max, z_min, voxel_size=None, resolution=None):
    if not isinstance(x_max, float):
        x_max = float(x_max)
        x_min = float(x_min)
        y_max = float(y_max)
        y_min = float(y_min)
        z_max = float(z_max)
        z_min = float(z_min)
    if voxel_size is not None:
        Nx = round((x_max - x_min) / voxel_size + 0.0005)
        Ny = round((y_max - y_min) / voxel_size + 0.0005)
        Nz = round((z_max - z_min) / voxel_size + 0.0005)
        tx = torch.linspace(x_min, x_max, Nx + 1)
        ty = torch.linspace(y_min, y_max, Ny + 1)
        tz = torch.linspace(z_min, z_max, Nz + 1)
    else:
        tx = torch.linspace(x_min, x_max, resolution)
        ty = torch.linspace(y_min, y_max, resolution)
        tz = torch.linspace(z_min, z_max, resolution)
    return (tx, ty, tz)

def solve_pnp_opencv(x3d, x2d, intrinsic, dist_coeffs=np.zeros((4, 1))):
    _, rotation_vector, translation_vector, inliers = cv2.solvePnPRansac(x3d, x2d, intrinsic, dist_coeffs)
    print('inliers.size:  ', None if inliers is None else inliers.shape[0])
    rotation_vector, translation_vector = (torch.tensor(rotation_vector), torch.tensor(translation_vector))
    R = camera.lie.so3_to_SO3(rotation_vector.T)
    pose = torch.cat([R.squeeze(0), translation_vector], dim=-1).float()
    pose = torch.cat([pose, torch.tensor([0.0, 0.0, 0.0, 1.0]).unsqueeze(0)])
    return pose

def get_order(rmse12, rmse23, rmse13):
    if rmse12 <= rmse23 and rmse12 <= rmse13:
        if rmse13 <= rmse23:
            return (1, rmse12)
        else:
            return (0, rmse12)
    elif rmse23 <= rmse12 and rmse23 <= rmse13:
        if rmse13 <= rmse12:
            return (1, rmse23)
        else:
            return (2, rmse23)
    elif rmse13 <= rmse12 and rmse13 <= rmse23:
        if rmse23 <= rmse12:
            return (0, rmse13)
        else:
            return (2, rmse13)

def cal_pose_diff(pose1, pose2):
    d = torch.norm(pose1[:, 3][:3] - pose2[:, 3][:3])
    r = torch.acos((torch.trace(pose1[:3, :3] @ pose2[:3, :3]) - 1) / 2)
    return d + r * 0.01

def randomized_weighted_procrustes(pts_ref, pts_tar, weights, align_cfg):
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

def paired_svd(X, Y, weights=None):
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
    H += 1e-07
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

def write_to_file(metrics, path):
    with open(os.path.join(path, 'r_err.txt'), 'a') as file:
        for j in metrics['vp-error_R']:
            file.write('{}\n'.format(j))
    with open(os.path.join(path, 't_err.txt'), 'a') as file:
        for j in metrics['vp-error_t']:
            file.write('{}\n'.format(j))
    with open(os.path.join(path, 'chamfer_err.txt'), 'a') as file:
        for j in metrics['chamfer']:
            file.write('{}\n'.format(j))
    with open(os.path.join(path, 'r_mag.txt'), 'a') as file:
        for j in metrics['vp-mag_R']:
            file.write('{}\n'.format(j))
    with open(os.path.join(path, 't_mag.txt'), 'a') as file:
        for j in metrics['vp_mag_t']:
            file.write('{}\n'.format(j))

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

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def get_grid(B: int, H: int, W: int):
    grid_x = torch.linspace(0.5, W - 0.5, W)
    grid_y = torch.linspace(0.5, H - 0.5, H)
    xs = grid_x.view(1, W).repeat(H, 1)
    ys = grid_y.view(H, 1).repeat(1, W)
    zs = torch.ones_like(xs)
    grid_xyz = torch.stack((xs, ys, zs), dim=0)
    grid_xyz = grid_xyz[None, :, :, :].repeat(B, 1, 1, 1)
    return grid_xyz

def none_grad(model):
    for p in model.parameters():
        p.grad = None
FULL_KERNEL_3 = np.ones((3, 3), np.uint8)
FULL_KERNEL_5 = np.ones((5, 5), np.uint8)
FULL_KERNEL_7 = np.ones((7, 7), np.uint8)
FULL_KERNEL_9 = np.ones((9, 9), np.uint8)
FULL_KERNEL_31 = np.ones((31, 31), np.uint8)
CROSS_KERNEL_3 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
CROSS_KERNEL_5 = np.asarray([[0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]], dtype=np.uint8)
DIAMOND_KERNEL_5 = np.array([[0, 0, 1, 0, 0], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [0, 0, 1, 0, 0]], dtype=np.uint8)
CROSS_KERNEL_7 = np.asarray([[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]], dtype=np.uint8)
DIAMOND_KERNEL_7 = np.asarray([[0, 0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0], [0, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0, 0], [0, 0, 0, 1, 0, 0, 0]], dtype=np.uint8)

def fill_in_multiscale(depth_map, max_depth=8.0, dilation_kernel_far=CROSS_KERNEL_3, dilation_kernel_med=CROSS_KERNEL_5, dilation_kernel_near=CROSS_KERNEL_7, extrapolate=False, blur_type='bilateral', show_process=False):
    depths_in = np.float32(depth_map)
    valid_pixels_near = (depths_in > 0.01) & (depths_in <= 1.0)
    valid_pixels_med = (depths_in > 1.0) & (depths_in <= 2.0)
    valid_pixels_far = depths_in > 2.0
    s1_inverted_depths = np.copy(depths_in)
    valid_pixels = s1_inverted_depths > 0.01
    s1_inverted_depths[valid_pixels] = max_depth - s1_inverted_depths[valid_pixels]
    dilated_far = cv2.dilate(np.multiply(s1_inverted_depths, valid_pixels_far), dilation_kernel_far)
    dilated_med = cv2.dilate(np.multiply(s1_inverted_depths, valid_pixels_med), dilation_kernel_med)
    dilated_near = cv2.dilate(np.multiply(s1_inverted_depths, valid_pixels_near), dilation_kernel_near)
    valid_pixels_near = dilated_near > 0.01
    valid_pixels_med = dilated_med > 0.01
    valid_pixels_far = dilated_far > 0.01
    s2_dilated_depths = np.copy(s1_inverted_depths)
    s2_dilated_depths[valid_pixels_far] = dilated_far[valid_pixels_far]
    s2_dilated_depths[valid_pixels_med] = dilated_med[valid_pixels_med]
    s2_dilated_depths[valid_pixels_near] = dilated_near[valid_pixels_near]
    s3_closed_depths = cv2.morphologyEx(s2_dilated_depths, cv2.MORPH_CLOSE, FULL_KERNEL_5)
    s4_blurred_depths = np.copy(s3_closed_depths)
    blurred = cv2.medianBlur(s3_closed_depths, 5)
    valid_pixels = s3_closed_depths > 0.01
    s4_blurred_depths[valid_pixels] = blurred[valid_pixels]
    top_mask = np.ones(depths_in.shape, dtype=np.bool)
    for pixel_col_idx in range(s4_blurred_depths.shape[1]):
        pixel_col = s4_blurred_depths[:, pixel_col_idx]
        top_pixel_row = np.argmax(pixel_col > 0.01)
        top_mask[0:top_pixel_row, pixel_col_idx] = False
    valid_pixels = s4_blurred_depths > 0.01
    empty_pixels = ~valid_pixels & top_mask
    dilated = cv2.dilate(s4_blurred_depths, FULL_KERNEL_9)
    s5_dilated_depths = np.copy(s4_blurred_depths)
    s5_dilated_depths[empty_pixels] = dilated[empty_pixels]
    s6_extended_depths = np.copy(s5_dilated_depths)
    top_mask = np.ones(s5_dilated_depths.shape, dtype=np.bool)
    top_row_pixels = np.argmax(s5_dilated_depths > 0.01, axis=0)
    top_pixel_values = s5_dilated_depths[top_row_pixels, range(s5_dilated_depths.shape[1])]
    for pixel_col_idx in range(s5_dilated_depths.shape[1]):
        if extrapolate:
            s6_extended_depths[0:top_row_pixels[pixel_col_idx], pixel_col_idx] = top_pixel_values[pixel_col_idx]
        else:
            top_mask[0:top_row_pixels[pixel_col_idx], pixel_col_idx] = False
    s7_blurred_depths = np.copy(s6_extended_depths)
    for i in range(6):
        empty_pixels = (s7_blurred_depths < 0.01) & top_mask
        dilated = cv2.dilate(s7_blurred_depths, FULL_KERNEL_5)
        s7_blurred_depths[empty_pixels] = dilated[empty_pixels]
    blurred = cv2.medianBlur(s7_blurred_depths, 5)
    valid_pixels = (s7_blurred_depths > 0.01) & top_mask
    s7_blurred_depths[valid_pixels] = blurred[valid_pixels]
    if blur_type == 'gaussian':
        blurred = cv2.GaussianBlur(s7_blurred_depths, (5, 5), 0)
        valid_pixels = (s7_blurred_depths > 0.01) & top_mask
        s7_blurred_depths[valid_pixels] = blurred[valid_pixels]
    elif blur_type == 'bilateral':
        blurred = cv2.bilateralFilter(s7_blurred_depths, 5, 0.5, 2.0)
        s7_blurred_depths[valid_pixels] = blurred[valid_pixels]
    s8_inverted_depths = np.copy(s7_blurred_depths)
    valid_pixels = np.where(s8_inverted_depths > 0.01)
    s8_inverted_depths[valid_pixels] = max_depth - s8_inverted_depths[valid_pixels]
    depths_out = s8_inverted_depths
    process_dict = None
    if show_process:
        process_dict = collections.OrderedDict()
        process_dict['s0_depths_in'] = depths_in
        process_dict['s1_inverted_depths'] = s1_inverted_depths
        process_dict['s2_dilated_depths'] = s2_dilated_depths
        process_dict['s3_closed_depths'] = s3_closed_depths
        process_dict['s4_blurred_depths'] = s4_blurred_depths
        process_dict['s5_combined_depths'] = s5_dilated_depths
        process_dict['s6_extended_depths'] = s6_extended_depths
        process_dict['s7_blurred_depths'] = s7_blurred_depths
        process_dict['s8_inverted_depths'] = s8_inverted_depths
        process_dict['s9_depths_out'] = depths_out
    return (depths_out, process_dict)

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

def validate_pose(rot, gt_rot, trans, gt_trans):
    from pytorch3d.transforms import so3_relative_angle, so3_rotation_angle
    R_error = so3_relative_angle(rot, gt_rot)
    R_error = R_error * 180.0 / np.pi
    t_abs_error = (trans - gt_trans).norm(p=2, dim=1)
    t_abs_error = t_abs_error
    return (R_error, t_abs_error)

def to_array(tensor):
    if not isinstance(tensor, np.ndarray):
        if tensor.device == torch.device('cpu'):
            return tensor.numpy()
        else:
            return tensor.cpu().numpy()
    else:
        return tensor

def to_o3d_pcd(xyz):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(to_array(xyz))
    return pcd

def _vis_corr_and_transform(corrs, cad, scan, trans):
    src_corr_points = corrs[:, :3]
    ref_corr_points = corrs[:, 3:]
    length = len(corrs)
    correspondences = np.arange(len(corrs)).reshape(len(corrs), 1)
    correspondences = np.concatenate((correspondences, correspondences + length), axis=1)
    correspondences = np.array(correspondences)
    src_corr_points = (trans[:3, :3] @ src_corr_points.T).T + trans[:3, 3]
    points = np.concatenate((ref_corr_points.cpu().numpy(), src_corr_points.cpu().numpy()), axis=0)
    colors = [[1.0, 0.0, 0.0] for i in range(len(correspondences))]
    line_set = o3d.geometry.LineSet(points=o3d.utility.Vector3dVector(points), lines=o3d.utility.Vector2iVector(correspondences))
    line_set.colors = o3d.utility.Vector3dVector(colors)
    vis = o3d.visualization.Visualizer()
    vis.create_window('vis_corr_and_transform')
    opt = vis.get_render_option()
    src_pcd_before = to_o3d_pcd(cad)
    tgt_pcd_before = to_o3d_pcd(scan)
    src_pcd_after = copy.deepcopy(src_pcd_before)
    src_pcd_after.transform(trans.cpu().numpy())
    tgt_pcd_before.paint_uniform_color([0, 1, 0])
    src_pcd_before.paint_uniform_color([0, 0, 1])
    src_pcd_after.paint_uniform_color([0.5, 0.5, 1])
    tgt_pcd_before.estimate_normals()
    src_pcd_before.estimate_normals()
    vis.add_geometry(tgt_pcd_before)
    vis.add_geometry(src_pcd_after)
    vis.add_geometry(line_set)
    vis.run()

def vis_corr_and_transform(corr, pcd1, pcd2, transform):
    from model.feature_hybrid.model_util import nn_gather
    corr_P_idx, corr_Q_idx, weights, _ = corr
    corr_P = nn_gather(pcd1, corr_P_idx)
    corr_Q = nn_gather(pcd2, corr_Q_idx)
    _vis_corr_and_transform(torch.cat([corr_P[0], corr_Q[0]], dim=-1), pcd1[0], pcd2[0], transform)

def vis_corr_and_transform_2(corr, src_pcd, tgt_pcd, transform):
    _vis_corr_and_transform(torch.cat([src_pcd[corr[:, 0]], tgt_pcd[corr[:, 1]]], dim=-1), src_pcd, tgt_pcd, transform)

def knn(x, k, ignore_self=False, normalized=True):
    inner = 2 * torch.matmul(x, x.transpose(2, 1))
    if normalized:
        pairwise_distance = 2 - inner
    else:
        xx = torch.sum(x ** 2, dim=-1, keepdim=True)
        pairwise_distance = xx - inner + xx.transpose(2, 1)
    if ignore_self is False:
        idx = pairwise_distance.topk(k=k, dim=-1, largest=False)[1]
    else:
        idx = pairwise_distance.topk(k=k + 1, dim=-1, largest=False)[1][:, :, 1:]
    return idx

def rigid_transform_3d(A, B, weights=None, weight_threshold=0):
    bs = A.shape[0]
    if weights is None:
        weights = torch.ones_like(A[:, :, 0])
    weights[weights < weight_threshold] = 0
    centroid_A = torch.sum(A * weights[:, :, None], dim=1, keepdim=True) / (torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-06)
    centroid_B = torch.sum(B * weights[:, :, None], dim=1, keepdim=True) / (torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-06)
    Am = A - centroid_A
    Bm = B - centroid_B
    Weight = torch.diag_embed(weights)
    H = Am.permute(0, 2, 1) @ Weight @ Bm
    U, S, Vt = torch.svd(H.cpu())
    U, S, Vt = (U.to(weights.device), S.to(weights.device), Vt.to(weights.device))
    delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
    eye = torch.eye(3)[None, :, :].repeat(bs, 1, 1).to(A.device)
    eye[:, -1, -1] = delta_UV
    R = Vt @ eye @ U.permute(0, 2, 1)
    t = centroid_B.permute(0, 2, 1) - R @ centroid_A.permute(0, 2, 1)
    return integrate_trans(R, t)

def square_distance(src, dst, normalised=False):
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    if normalised:
        dist += 2
    else:
        dist += torch.sum(src ** 2, dim=-1)[:, :, None]
        dist += torch.sum(dst ** 2, dim=-1)[:, None, :]
    dist = torch.clamp(dist, min=1e-12, max=None)
    return dist

def random_sample_rotation(rotation_factor: float=1.0) -> np.ndarray:
    euler = np.random.rand(3) * np.pi * 2 / rotation_factor
    rotation = Rotation.from_euler('zyx', euler).as_matrix()
    return rotation

def vis_covariance_matrix(src_feats_list):
    import matplotlib.pyplot as plt
    len_src_list = len(src_feats_list)
    for i in range(len_src_list):
        src_feat = src_feats_list[i]
        choice = np.random.permutation(src_feat.size(0))[:500]
        _src_feat = src_feat[choice]
        _src_feat = torch.nn.functional.normalize(_src_feat, p=2, dim=1)
        similarity_matrix = F.cosine_similarity(_src_feat.unsqueeze(1), _src_feat.unsqueeze(0), dim=2)
        similarity_matrix = similarity_matrix.detach().cpu().numpy()
        plt.imshow(similarity_matrix, cmap='viridis', interpolation='none')
        plt.colorbar()
        plt.title('Cosine similarity(nn_ratio)')
        plt.show()
    print('vis_covaiance_matrix')

def get_rgb_loss(pred, gt, cover=None):
    from torch import nn as nn
    pixel_loss = nn.functional.l1_loss(pred, gt, reduction='none')
    if cover is not None:
        assert len(cover.shape) == 4
        cover = cover.float()
        cover_weight = cover.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-05)
        pixel_loss = pixel_loss * cover / cover_weight
    return (pixel_loss.mean(dim=(1, 2, 3)), pixel_loss)
