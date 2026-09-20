import torch
from pytorch3d.ops.knn import knn_points
import open3d as o3d
import numpy as np
from torch.nn.functional import cosine_similarity, log_softmax, normalize
from .model_util import nn_gather
from scipy.spatial import cKDTree
from vision3d.mutual_topk_select import batch_mutual_topk_select

@torch.jit.script
def calculate_ratio_test(dists):
    dists = (1 - dists).clamp(min=1e-09)
    ratio = dists[:, :, 0:1] / dists[:, :, 1:2]
    weight = 1 - ratio
    return weight

@torch.jit.script
def get_topk_matches(dists, idx, num_corres: int):
    dist, idx_source = torch.topk(dists, k=num_corres, dim=1)
    idx_target = idx.gather(1, idx_source)
    return (idx_source, idx_target, dist)

def get_correspondences_mutual(P1, P2, num_corres, P1_X, P2_X, metric='cosine', ratio_test=False, descending_num=None):
    batch_size, num_points, feature_dimension = P1.shape
    assert metric in ['euclidean', 'cosine']
    if metric == 'cosine':
        P1 = P1 / P1.norm(dim=2, keepdim=True).clamp(min=1e-09)
        P2 = P2 / P2.norm(dim=2, keepdim=True).clamp(min=1e-09)
    if ratio_test:
        K = 2
    else:
        K = 1
    dists_1, idx_1, _ = knn_points(P1, P2, K=K)
    dists_2, idx_2, _ = knn_points(P2, P1, K=K)
    idx_1 = idx_1[:, :, 0:1]
    idx_2 = idx_2[:, :, 0:1]
    cosine_1 = 1 - 0.5 * dists_1
    cosine_2 = 1 - 0.5 * dists_2
    if metric == 'cosine':
        dists_1 = cosine_1
        dists_2 = cosine_2
    if ratio_test:
        weights_1 = calculate_ratio_test(dists_1)
        weights_2 = calculate_ratio_test(dists_2)
    else:
        weights_1 = dists_1[:, :, 0:1]
        weights_2 = dists_2[:, :, 0:1]
    valid_z1 = P1_X[:, :, 2] != 0
    valid_z2 = P2_X[:, :, 2] != 0
    valid_znn1 = P2_X[:, :, 2].gather(1, idx_1.squeeze(2)) != 0.0
    valid_znn2 = P1_X[:, :, 2].gather(1, idx_2.squeeze(2)) != 0.0
    valid_1 = (valid_z1 & valid_znn1).float()
    valid_2 = (valid_z2 & valid_znn2).float()
    weights_1 = weights_1 * valid_1.unsqueeze(2)
    weights_2 = weights_2 * valid_2.unsqueeze(2)
    m12_idx1, m12_idx2, m12_dist = get_topk_matches(weights_1, idx_1, num_corres)
    m21_idx2, m21_idx1, m21_dist = get_topk_matches(weights_2, idx_2, num_corres)
    cosine_1 = cosine_1[:, :, 0:1].gather(1, m12_idx1)
    cosine_2 = cosine_2[:, :, 0:1].gather(1, m21_idx2)
    corr_dict = {}
    final_corr1, final_corr2 = ([], [])
    final_weight = []
    score_mat = torch.zeros(P1.shape[0], P2.shape[1], 1, device=P1.device) - 1
    score_mat = score_mat.long()
    score_mat.scatter_(1, m21_idx2, m21_idx1)
    selected_idx = torch.gather(score_mat, 1, m12_idx2)
    mutual_mask = torch.eq(m12_idx1, selected_idx)
    for b in range(batch_size):
        if descending_num is not None:
            final_corr1.append(m12_idx1[b][mutual_mask[b]][:descending_num])
            final_corr2.append(m12_idx2[b][mutual_mask[b]][:descending_num])
            final_weight.append(m12_dist[b][mutual_mask[b]][:descending_num])
        else:
            final_corr1.append(m12_idx1[b][mutual_mask[b]])
            final_corr2.append(m12_idx2[b][mutual_mask[b]])
            final_weight.append(m12_dist[b][mutual_mask[b]])
    des_corr1, des_corr2, des_weight = ([], [], [])
    if descending_num is not None:
        for b in range(batch_size):
            weight = final_weight[b]
            corr1 = final_corr1[b]
            corr2 = final_corr2[b]
            sorted_indices = torch.argsort(weight, descending=True)
            top_500_indices = sorted_indices[:500]
            des_corr1.append(corr1[top_500_indices])
            des_corr2.append(corr2[top_500_indices])
    return (final_corr1, final_corr2, final_weight, None)

def get_correspondences(P1, P2, num_corres, P1_X, P2_X, metric='cosine', ratio_test=False):
    batch_size, num_points, feature_dimension = P1.shape
    assert metric in ['euclidean', 'cosine']
    if metric == 'cosine':
        P1 = P1 / P1.norm(dim=2, keepdim=True).clamp(min=1e-09)
        P2 = P2 / P2.norm(dim=2, keepdim=True).clamp(min=1e-09)
    if ratio_test:
        K = 2
    else:
        K = 1
    dists_1, idx_1, _ = knn_points(P1, P2, K=K)
    dists_2, idx_2, _ = knn_points(P2, P1, K=K)
    idx_1 = idx_1[:, :, 0:1]
    idx_2 = idx_2[:, :, 0:1]
    cosine_1 = 1 - 0.5 * dists_1
    cosine_2 = 1 - 0.5 * dists_2
    if metric == 'cosine':
        dists_1 = cosine_1
        dists_2 = cosine_2
    if ratio_test:
        weights_1 = calculate_ratio_test(dists_1)
        weights_2 = calculate_ratio_test(dists_2)
    else:
        weights_1 = dists_1[:, :, 0:1]
        weights_2 = dists_2[:, :, 0:1]
    valid_z1 = P1_X[:, :, 2] != 0
    valid_z2 = P2_X[:, :, 2] != 0
    valid_znn1 = P2_X[:, :, 2].gather(1, idx_1.squeeze(2)) != 0.0
    valid_znn2 = P1_X[:, :, 2].gather(1, idx_2.squeeze(2)) != 0.0
    valid_1 = (valid_z1 & valid_znn1).float()
    valid_2 = (valid_z2 & valid_znn2).float()
    weights_1 = weights_1 * valid_1.unsqueeze(2)
    weights_2 = weights_2 * valid_2.unsqueeze(2)
    m12_idx1, m12_idx2, m12_dist = get_topk_matches(weights_1, idx_1, num_corres)
    m21_idx2, m21_idx1, m21_dist = get_topk_matches(weights_2, idx_2, num_corres)
    cosine_1 = cosine_1[:, :, 0:1].gather(1, m12_idx1)
    cosine_2 = cosine_2[:, :, 0:1].gather(1, m21_idx2)
    matches_idx1 = torch.cat((m12_idx1, m21_idx1), dim=1).squeeze(dim=2)
    matches_idx2 = torch.cat((m12_idx2, m21_idx2), dim=1).squeeze(dim=2)
    matches_dist = torch.cat((m12_dist, m21_dist), dim=1).squeeze(dim=2)
    matches_cosn = torch.cat((cosine_1, cosine_2), dim=1).squeeze(dim=2)
    return (matches_idx1, matches_idx2, matches_dist, matches_cosn)

def transfer_correspondances(corr, pc_0, pc_1, v2g_cfg, project_fn, residual):
    corr_F_0 = nn_gather(pc_0.features_padded(), corr[0])
    corr_F_1 = nn_gather(pc_1.features_padded(), corr[1])
    v2g_weight = cosine_similarity(corr_F_0, corr_F_1, dim=2)
    v2g_weight = (1 + v2g_weight) / 2.0
    assert project_fn is not None
    corr_F_0_p = project_fn(corr_F_0)
    corr_F_1_p = project_fn(corr_F_1)
    sim_0 = cosine_similarity(corr_F_0.detach(), corr_F_1_p, dim=2)
    sim_1 = cosine_similarity(corr_F_0_p, corr_F_1.detach(), dim=2)
    sim_s = 2 + sim_0 + sim_1
    if v2g_cfg.weight == 'residual':
        sim_s = normalize(sim_s, p=1, dim=1)
        v2g_loss = (sim_s * residual.detach()).sum(dim=1)
    elif v2g_cfg.weight == 'lowe':
        lowe_dist = normalize(corr[2].detach(), p=1, dim=1)
        v2g_loss = ((4 - sim_s) * lowe_dist).sum(dim=1)
    elif v2g_cfg.weight == 'none':
        v2g_loss = 4 - sim_s.mean(dim=1)
    else:
        raise ValueError()
    return (v2g_loss, v2g_weight)
import open3d as o3d
import torch
import numpy as np

def icp_refinement_tensor(src_tensor, tgt_tensor, init_pose_tensor, device='cuda:0'):
    device_o3d = o3d.core.Device(device)
    src_t = o3d.t.geometry.PointCloud(device_o3d)
    src_t.point.positions = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(src_tensor.float()))
    tgt_t = o3d.t.geometry.PointCloud(device_o3d)
    tgt_t.point.positions = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(tgt_tensor.float()))
    init_pose_t = o3d.core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(init_pose_tensor.float()))
    estimation = o3d.t.pipelines.registration.TransformationEstimationPointToPoint()
    max_correspondence_distance = 0.05
    criteria = o3d.t.pipelines.registration.ICPConvergenceCriteria(relative_fitness=1e-05, relative_rmse=1e-05, max_iteration=100000)
    reg_res = o3d.t.pipelines.registration.icp(src_t, tgt_t, max_correspondence_distance, init_pose_t, estimation, criteria)
    final_pose_tensor = torch.from_dlpack(reg_res.transformation.to_dlpack())
    return (final_pose_tensor, reg_res.fitness, reg_res.inlier_rmse)

def get_correspondences_cpu(src_pcd, tgt_pcd, trans, search_voxel_size, K=None):
    src_pcd.transform(trans)
    pcd_tree = o3d.geometry.KDTreeFlann(tgt_pcd)
    correspondences = []
    for i, point in enumerate(src_pcd.points):
        [count, idx, _] = pcd_tree.search_radius_vector_3d(point, search_voxel_size)
        if K is not None:
            idx = idx[:K]
        for j in idx:
            correspondences.append([i, j])
    correspondences = torch.from_numpy(np.array(correspondences))
    return correspondences

def apply_transform(points: np.ndarray, transform: np.ndarray, normals=None):
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    points = np.matmul(points, rotation.T) + translation
    if normals is not None:
        normals = np.matmul(normals, rotation.T)
        return (points, normals)
    else:
        return points

def get_nearest_neighbor(q_points: np.ndarray, s_points: np.ndarray, return_index: bool=False):
    s_tree = cKDTree(s_points)
    distances, indices = s_tree.query(q_points, k=1)
    if return_index:
        return (distances, indices)
    else:
        return distances

def compute_overlap(ref_points, src_points, transform=None, positive_radius=0.075):
    if transform is not None:
        src_points = apply_transform(src_points, transform)
    nn_distances = get_nearest_neighbor(ref_points, src_points)
    overlap = np.mean(nn_distances < positive_radius)
    return overlap

def get_correspondences_gpu(src_pcd, tgt_pcd, transform, search_voxel_size):
    src_pcd.transform(transform)
    src_pcd_ = np.array(src_pcd.points)
    tgt_pcd_ = np.array(tgt_pcd.points)
    pcd_tree = cKDTree(tgt_pcd_)
    indices_list = pcd_tree.query_ball_point(src_pcd_, search_voxel_size)
    corr_indices = np.array([(i, j) for i, indices in enumerate(indices_list) for j in indices], dtype=np.long)
    return torch.from_numpy(corr_indices)
