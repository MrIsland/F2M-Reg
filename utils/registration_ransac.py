import os, sys
import torch
import torch.nn as nn
from torch import Tensor
from vision3d import index_select, random_choice, weighted_procrustes, apply_transform

class SpatialConsistencyAwareRobustEstimator(nn.Module):

    def __init__(self, num_triplets: int, max_triplets: int, distance_threshold: float=0.1, acceptance_radius: float=0.1):
        super(SpatialConsistencyAwareRobustEstimator, self).__init__()
        self.num_triplets = num_triplets
        self.max_triplets = max_triplets
        self.distance_threshold = distance_threshold
        self.acceptance_radius = acceptance_radius

    def solve_one_sample(self, src_corr_points: Tensor, tgt_corr_points: Tensor, corr_weights: Tensor) -> Tensor:
        with torch.no_grad():
            num_correspondences = src_corr_points.shape[0]
            triplet_indices = torch.randint(num_correspondences, size=(self.num_triplets, 3), device=src_corr_points.device)
            sel_src_corr_points = index_select(src_corr_points, triplet_indices, dim=0)
            sel_tgt_corr_points = index_select(tgt_corr_points, triplet_indices, dim=0)
            sel_corr_weights = index_select(corr_weights, triplet_indices, dim=0)
            src_lengths_01 = torch.linalg.norm(sel_src_corr_points[:, 0] - sel_src_corr_points[:, 1], dim=-1)
            src_lengths_02 = torch.linalg.norm(sel_src_corr_points[:, 0] - sel_src_corr_points[:, 2], dim=-1)
            src_lengths_12 = torch.linalg.norm(sel_src_corr_points[:, 1] - sel_src_corr_points[:, 2], dim=-1)
            tgt_lengths_01 = torch.linalg.norm(sel_tgt_corr_points[:, 0] - sel_tgt_corr_points[:, 1], dim=-1)
            tgt_lengths_02 = torch.linalg.norm(sel_tgt_corr_points[:, 0] - sel_tgt_corr_points[:, 2], dim=-1)
            tgt_lengths_12 = torch.linalg.norm(sel_tgt_corr_points[:, 1] - sel_tgt_corr_points[:, 2], dim=-1)
            sc_masks_01 = torch.lt((src_lengths_01 - tgt_lengths_01).abs(), self.distance_threshold)
            sc_masks_02 = torch.lt((src_lengths_02 - tgt_lengths_02).abs(), self.distance_threshold)
            sc_masks_12 = torch.lt((src_lengths_12 - tgt_lengths_12).abs(), self.distance_threshold)
            src_dist_masks_01 = torch.gt(src_lengths_01, 0.5 * self.distance_threshold)
            src_dist_masks_02 = torch.gt(src_lengths_02, 0.5 * self.distance_threshold)
            src_dist_masks_12 = torch.gt(src_lengths_12, 0.5 * self.distance_threshold)
            tgt_dist_masks_01 = torch.gt(tgt_lengths_01, 0.5 * self.distance_threshold)
            tgt_dist_masks_02 = torch.gt(tgt_lengths_02, 0.5 * self.distance_threshold)
            tgt_dist_masks_12 = torch.gt(tgt_lengths_12, 0.5 * self.distance_threshold)
            dist_masks_01 = torch.logical_and(src_dist_masks_01, tgt_dist_masks_01)
            dist_masks_02 = torch.logical_and(src_dist_masks_02, tgt_dist_masks_02)
            dist_masks_12 = torch.logical_and(src_dist_masks_12, tgt_dist_masks_12)
            triplet_masks_01 = torch.logical_and(sc_masks_01, dist_masks_01)
            triplet_masks_02 = torch.logical_and(sc_masks_02, dist_masks_02)
            triplet_masks_12 = torch.logical_and(sc_masks_12, dist_masks_12)
            triplet_masks = torch.logical_and(triplet_masks_01, torch.logical_and(triplet_masks_02, triplet_masks_12))
            if bool(triplet_masks.any()) is True:
                sel_src_corr_points = sel_src_corr_points[triplet_masks]
                sel_tgt_corr_points = sel_tgt_corr_points[triplet_masks]
                sel_corr_weights = sel_corr_weights[triplet_masks]
            if sel_tgt_corr_points.shape[0] > self.max_triplets:
                sel_indices = random_choice(sel_src_corr_points.shape[0], size=self.max_triplets, replace=False)
                sel_src_corr_points = sel_src_corr_points[sel_indices]
                sel_tgt_corr_points = sel_tgt_corr_points[sel_indices]
                sel_corr_weights = sel_corr_weights[sel_indices]
            transforms = weighted_procrustes(sel_src_corr_points, sel_tgt_corr_points, sel_corr_weights)
            src_corr_points = src_corr_points.unsqueeze(0)
            tgt_corr_points = tgt_corr_points.unsqueeze(0)
            aligned_src_corr_points = apply_transform(src_corr_points, transforms)
            corr_errors = torch.linalg.norm(aligned_src_corr_points - tgt_corr_points, dim=-1)
            corr_masks = torch.lt(corr_errors, self.acceptance_radius)
            best_indices = corr_masks.float().mean(1).argmax()
            corr_masks = corr_masks[best_indices]
            src_corr_points = src_corr_points.squeeze(0)
            tgt_corr_points = tgt_corr_points.squeeze(0)
        src_corr_points = src_corr_points[corr_masks]
        tgt_corr_points = tgt_corr_points[corr_masks]
        corr_weights = corr_weights[corr_masks]
        transform = weighted_procrustes(src_corr_points, tgt_corr_points, corr_weights)
        return transform

    def forward(self, src_corr_points: Tensor, tgt_corr_points: Tensor, corr_weights: Tensor) -> Tensor:
        batch_size, num_correspondences = corr_weights.shape
        transform = []
        for batch_index in range(batch_size):
            cur_src_corr_points = src_corr_points[batch_index]
            cur_tgt_corr_points = tgt_corr_points[batch_index]
            cur_corr_weights = corr_weights[batch_index]
            cur_transform = self.solve_one_sample(cur_src_corr_points, cur_tgt_corr_points, cur_corr_weights)
            transform.append(cur_transform)
        transform = torch.stack(transform, dim=0)
        return transform
