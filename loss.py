import os, sys
import numpy as np
import torch
import torch.nn as nn
from model.feature_hybrid.model_util import nn_gather
from utils.transformations import transform_points_Rt
from sklearn.metrics import precision_recall_fscore_support
import torch.nn.functional as F
from utils.common import square_distance

class FineMatching(nn.Module):

    def __init__(self, cfg):
        super(FineMatching, self).__init__()
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.positive_radius = self.cfg['hybrid_matching']['positive_radius']

    def forward(self, corr_i, gt_vps, P1_X, P2_X):
        coor1 = corr_i[0]
        coor2 = corr_i[1]
        point1 = P1_X.gather(1, coor1.unsqueeze(-1).expand(-1, -1, 3))
        point2 = P2_X.gather(1, coor2.unsqueeze(-1).expand(-1, -1, 3))
        vis = self.transform_RT(point1, gt_vps, point2)
        prediction = self.normalize_zero_one(corr_i[2].reshape(-1))
        loss = self.get_weighted_bce_loss(prediction, vis.reshape(-1))
        acc = vis.mean()
        num_corres = vis.reshape(-1).size()[0]
        correct_corres = vis.sum()
        output = {'loss': loss, 'acc': acc, 'num_corres': num_corres, 'correct_corres': correct_corres}
        return output

    def transform_RT(self, ref_point, RT, tar_point):
        vis = torch.zeros_like(ref_point[:, :, 0])
        for i in range(ref_point.shape[0]):
            trans_point = transform_points_Rt(ref_point[None, i], RT[None, i])
            vis[i] = (trans_point[0] - tar_point[i]).norm(dim=1) < self.positive_radius
        return vis

    def get_weighted_bce_loss(self, prediction, gt):
        loss = nn.BCELoss(reduction='none')
        class_loss = loss(prediction, gt)
        weights = torch.ones_like(gt)
        w_negative = gt.sum() / gt.size(0)
        w_positive = 1 - w_negative
        if (gt >= 0.5).any() == True:
            weights[gt >= 0.5] = w_positive
            weights[gt < 0.5] = w_negative
            w_class_loss = torch.mean(weights * class_loss)
        else:
            print('根本没有正确的corres哟')
            weights[gt < 0.5] = w_negative
            w_class_loss = torch.mean(weights * class_loss)
        return w_class_loss

    def normalize_zero_one(self, prediction, mmin=0.0, mmax=1):
        return (prediction - mmin) / (mmax - mmin)

class Circle_loss_2(nn.Module):

    def __init__(self, cfg, log_scale=16, pos_optimal=0.1, neg_optimal=1.4):
        super(Circle_loss_2, self).__init__()
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.positive_radius = self.cfg['hybrid_matching']['positive_radius']
        self.pos_radius = self.cfg['loss']['pos_radius']
        self.safe_radius = self.cfg['loss']['safe_radius']
        self.log_scale = log_scale
        self.pos_optimal = pos_optimal
        self.neg_optimal = neg_optimal
        self.pos_margin = self.cfg['loss']['pos_margin']
        self.neg_margin = self.cfg['loss']['neg_margin']
        self.max_points = self.cfg['hybrid_matching']['num_correspondences']

    def forward(self, corr, gt_vps, src_pcd_list, tgt_pcd_list, src_feats_list, tgt_feats_list, valid_id):
        coords_dist_list, feats_dist_list = ([], [])
        for idx in range(len(src_pcd_list)):
            if idx not in valid_id:
                continue
            src_pcd, tgt_pcd = (src_pcd_list[idx], tgt_pcd_list[idx])
            src_feats, tgt_feats = (src_feats_list[idx], tgt_feats_list[idx])
            vps = gt_vps[0][idx]
            src_pcd = (vps[:3, :3] @ src_pcd.T).T + vps[:3, 3]
            src_pcd = src_pcd.squeeze()
            correspondence = corr[idx]
            if correspondence.size(0) > self.max_points:
                choice = np.random.permutation(correspondence.size(0))[:self.max_points]
                correspondence = correspondence[choice]
            src_idx = correspondence[:, 0]
            tgt_idx = correspondence[:, 1]
            src_pcd, tgt_pcd = (src_pcd[src_idx], tgt_pcd[tgt_idx])
            src_feats, tgt_feats = (src_feats[src_idx], tgt_feats[tgt_idx])
            src_feats = torch.nn.functional.normalize(src_feats, p=2, dim=1)
            tgt_feats = torch.nn.functional.normalize(tgt_feats, p=2, dim=1)
            coords_dist = torch.sqrt(square_distance(src_pcd[None, :, :], tgt_pcd[None, :, :]).squeeze(0))
            feats_dist = torch.sqrt(square_distance(src_feats[None, :, :], tgt_feats[None, :, :], normalised=True)).squeeze(0)
            coords_dist_list.append(coords_dist)
            feats_dist_list.append(feats_dist)
        coords_dist_tensor = torch.stack([coords_dist_list[i] for i in range(len(coords_dist_list))])
        feats_dist_tensor = torch.stack([feats_dist_list[i] for i in range(len(feats_dist_list))])
        circle_loss = self.get_circle_loss(coords_dist_tensor, feats_dist_tensor)
        return circle_loss

    def get_circle_loss(self, coords_dist, feats_dist):
        pos_mask = coords_dist < self.pos_radius
        neg_mask = coords_dist > self.safe_radius
        row_sel = ((pos_mask.sum(-1) > 0) * (neg_mask.sum(-1) > 0)).detach()
        col_sel = ((pos_mask.sum(-2) > 0) * (neg_mask.sum(-2) > 0)).detach()
        pos_weight = feats_dist - 100000.0 * (~pos_mask).float()
        pos_weight = pos_weight - self.pos_optimal
        pos_weight = torch.max(torch.zeros_like(pos_weight), pos_weight).detach()
        neg_weight = feats_dist + 100000.0 * (~neg_mask).float()
        neg_weight = self.neg_optimal - neg_weight
        neg_weight = torch.max(torch.zeros_like(neg_weight), neg_weight).detach()
        lse_pos_row = torch.logsumexp(self.log_scale * (feats_dist - self.pos_margin) * pos_weight, dim=-1)
        lse_pos_col = torch.logsumexp(self.log_scale * (feats_dist - self.pos_margin) * pos_weight, dim=-2)
        lse_neg_row = torch.logsumexp(self.log_scale * (self.neg_margin - feats_dist) * neg_weight, dim=-1)
        lse_neg_col = torch.logsumexp(self.log_scale * (self.neg_margin - feats_dist) * neg_weight, dim=-2)
        loss_row = F.softplus(lse_pos_row + lse_neg_row) / self.log_scale
        loss_col = F.softplus(lse_pos_col + lse_neg_col) / self.log_scale
        circle_loss = (loss_row[row_sel].mean() + loss_col[col_sel].mean()) / 2
        return circle_loss

    def transform_RT(self, ref_point, RT, tar_point):
        vis = torch.zeros_like(ref_point[:, :, 0])
        pcd = []
        for i in range(ref_point.shape[0]):
            trans_point = transform_points_Rt(ref_point[None, i], RT[None, i])
            pcd.append(trans_point)
            vis[i] = (trans_point[0] - tar_point[i]).norm(dim=1) < self.positive_radius
        pcd = torch.cat([pcd[i] for i in range(len(pcd))])
        return (vis, pcd)

class Circle_loss(nn.Module):

    def __init__(self, cfg, log_scale=16, pos_optimal=0.1, neg_optimal=1.4):
        super(Circle_loss, self).__init__()
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.positive_radius = self.cfg['hybrid_matching']['positive_radius']
        self.pos_radius = self.cfg['loss']['pos_radius']
        self.safe_radius = self.cfg['loss']['safe_radius']
        self.log_scale = log_scale
        self.pos_optimal = pos_optimal
        self.neg_optimal = neg_optimal
        self.pos_margin = self.cfg['loss']['pos_margin']
        self.neg_margin = self.cfg['loss']['neg_margin']

    def forward(self, corr, gt_vps, P1_X, P2_X, P1_F, P2_F):
        corr_P_idx, corr_Q_idx, weights, _ = corr
        corr_P_X = nn_gather(P1_X, corr_P_idx)
        corr_P_F = nn_gather(P1_F, corr_P_idx)
        corr_Q_X = nn_gather(P2_X, corr_Q_idx)
        corr_Q_F = nn_gather(P2_F, corr_Q_idx)
        vis, corr_P_X = self.transform_RT(corr_P_X, gt_vps[0].float(), corr_Q_X)
        corr_P_F = torch.nn.functional.normalize(corr_P_F, p=2, dim=1)
        corr_Q_F = torch.nn.functional.normalize(corr_Q_F, p=2, dim=1)
        coords_dist = torch.sqrt(square_distance(corr_P_X, corr_Q_X))
        feats_dist = torch.sqrt(square_distance(corr_P_F, corr_Q_F, normalised=True))
        circle_loss = self.get_circle_loss(coords_dist, feats_dist)
        num_corres = vis.reshape(-1).size()[0]
        correct_corres = vis.sum()
        return {'loss': circle_loss, 'acc': vis.mean(), 'num_corres': num_corres, 'correct_corres': correct_corres}

    def get_circle_loss(self, coords_dist, feats_dist):
        pos_mask = coords_dist < self.pos_radius
        neg_mask = coords_dist > self.safe_radius
        row_sel = ((pos_mask.sum(-1) > 0) * (neg_mask.sum(-1) > 0)).detach()
        col_sel = ((pos_mask.sum(-2) > 0) * (neg_mask.sum(-2) > 0)).detach()
        pos_weight = feats_dist - 100000.0 * (~pos_mask).float()
        pos_weight = pos_weight - self.pos_optimal
        pos_weight = torch.max(torch.zeros_like(pos_weight), pos_weight).detach()
        neg_weight = feats_dist + 100000.0 * (~neg_mask).float()
        neg_weight = self.neg_optimal - neg_weight
        neg_weight = torch.max(torch.zeros_like(neg_weight), neg_weight).detach()
        lse_pos_row = torch.logsumexp(self.log_scale * (feats_dist - self.pos_margin) * pos_weight, dim=-1)
        lse_pos_col = torch.logsumexp(self.log_scale * (feats_dist - self.pos_margin) * pos_weight, dim=-2)
        lse_neg_row = torch.logsumexp(self.log_scale * (self.neg_margin - feats_dist) * neg_weight, dim=-1)
        lse_neg_col = torch.logsumexp(self.log_scale * (self.neg_margin - feats_dist) * neg_weight, dim=-2)
        loss_row = F.softplus(lse_pos_row + lse_neg_row) / self.log_scale
        loss_col = F.softplus(lse_pos_col + lse_neg_col) / self.log_scale
        circle_loss = (loss_row[row_sel].mean() + loss_col[col_sel].mean()) / 2
        return circle_loss

    def transform_RT(self, ref_point, RT, tar_point):
        vis = torch.zeros_like(ref_point[:, :, 0])
        pcd = []
        for i in range(ref_point.shape[0]):
            trans_point = transform_points_Rt(ref_point[None, i], RT[None, i])
            pcd.append(trans_point)
            vis[i] = (trans_point[0] - tar_point[i]).norm(dim=1) < self.positive_radius
        pcd = torch.cat([pcd[i] for i in range(len(pcd))])
        return (vis, pcd)

class Cor_loss(nn.Module):

    def __init__(self, cfg):
        super(Cor_loss, self).__init__()
        self.cfg = cfg

    def forward(self, output, pose):
        corr = output['corres_1']
        corr_P_idx, corr_Q_idx, weights, _ = corr
        pcs_X = output['pcs_X']
        pcs_F = output['pcs_F']
        corr_P = nn_gather(pcs_X[0], corr_P_idx)
        corr_Q = nn_gather(pcs_X[1], corr_Q_idx)
        corr_P_rot = transform_points_Rt(corr_P, pose)
        dist_PQ = (corr_P_rot - corr_Q).norm(p=2, dim=2)
        weights_norm = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-09)
        corr_loss = (weights_norm * dist_PQ).sum(dim=1)
        return sum(corr_loss)
