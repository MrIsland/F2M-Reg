from typing import Optional
import torch
from torch import Tensor
from vision3d.se3 import get_transform_from_rotation_translation

def weighted_procrustes(src_points: Tensor, tgt_points: Tensor, weights: Optional[Tensor]=None, weight_threshold: float=0.0, eps: float=1e-05):
    if src_points.dim() == 2:
        src_points = src_points.unsqueeze(0)
        tgt_points = tgt_points.unsqueeze(0)
        if weights is not None:
            weights = weights.unsqueeze(0)
        squeeze_first = True
    else:
        squeeze_first = False
    batch_size = src_points.shape[0]
    if weights is None:
        weights = torch.ones_like(src_points[:, :, 0])
    weights = torch.where(torch.lt(weights, weight_threshold), torch.zeros_like(weights), weights)
    weights = weights / (torch.sum(weights, dim=1, keepdim=True) + eps)
    weights = weights.unsqueeze(2)
    src_centroid = torch.sum(src_points * weights, dim=1, keepdim=True)
    tgt_centroid = torch.sum(tgt_points * weights, dim=1, keepdim=True)
    src_points_centered = src_points - src_centroid
    tgt_points_centered = tgt_points - tgt_centroid
    H = src_points_centered.permute(0, 2, 1) @ (weights * tgt_points_centered)
    if not torch.isfinite(H).all():
        raise ValueError('Non-finite correspondence covariance')
    U, _, V = torch.svd(H.cpu())
    Ut, V = (U.transpose(1, 2).to(H.device), V.to(H.device))
    eye = torch.eye(3, device=H.device, dtype=H.dtype).unsqueeze(0).repeat(batch_size, 1, 1)
    eye[:, -1, -1] = torch.sign(torch.det(V @ Ut))
    rotation = V @ eye @ Ut
    translation = tgt_centroid.permute(0, 2, 1) - rotation @ src_centroid.permute(0, 2, 1)
    translation = translation.squeeze(2)
    transform = get_transform_from_rotation_translation(rotation, translation)
    if squeeze_first:
        transform = transform.squeeze(0)
    return transform
