import time
import torch
from torch import nn as nn
from model.feature_hybrid.block import UnaryBlock
from utils.transformations import transform_points_Rt
from .alignment import align
from .backbones import *
from .correspondence import get_correspondences
from .model_util import get_grid, grid_to_pointcloud, points_to_ndc
from .renderer import PointsRenderer
from pytorch3d.ops.knn import knn_points
from .correspondence import calculate_ratio_test, get_topk_matches
import warnings
from utils.metrics import evaluate_pose_Rt

class PCReg_KPURes18_MSF(nn.Module):

    def __init__(self, cfg):
        super(PCReg_KPURes18_MSF, self).__init__()
        chan_in = 3
        self.cfg = cfg
        feat_dim = cfg['hybrid_feature_network']['feat_dim']
        pretrained = False
        encode_I = URes18EncoderGN(chan_in, feat_dim)
        encode_P = KPFCN(cfg)
        self.cnn_pre_stages = nn.Sequential(encode_I.inconv, encode_I.layer1)
        self.pcd_pre_stages = nn.ModuleList()
        for i in range(0, 2):
            self.pcd_pre_stages.append(encode_P.encoder_blocks[i])
        self.cnn_ds_0 = encode_I.layer2
        self.pcd_ds_0 = nn.ModuleList()
        for i in range(2, 5):
            self.pcd_ds_0.append(encode_P.encoder_blocks[i])
        self.cnn_ds_1 = encode_I.layer3
        self.pcd_ds_1 = nn.ModuleList()
        for i in range(5, 8):
            self.pcd_ds_1.append(encode_P.encoder_blocks[i])
        self.cnn_up_0 = encode_I.up1
        self.pcd_up_0 = nn.ModuleList()
        for i in range(0, 2):
            self.pcd_up_0.append(encode_P.decoder_blocks[i])
        self.cnn_up_1 = nn.Sequential(encode_I.up2, encode_I.outconv)
        self.pcd_up_1 = nn.ModuleList()
        for i in range(2, 4):
            self.pcd_up_1.append(encode_P.decoder_blocks[i])
        use_batch_norm = cfg['hybrid_feature_network']['KPFCN']['use_batch_norm']
        batch_norm_momentum = cfg['hybrid_feature_network']['KPFCN']['batch_norm_momentum']
        self.fuse_p2i_ds_0 = nn.ModuleList()
        self.fuse_p2i_ds_0.append(UnaryBlock(128, 64, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_ds_0.append(nn.Sequential(nn.Conv2d(64 * 2, 64, 1), nn.GroupNorm(32, 64), nn.ReLU()))
        self.fuse_i2p_ds_0 = nn.ModuleList()
        self.fuse_i2p_ds_0.append(UnaryBlock(64, 128, use_batch_norm, batch_norm_momentum))
        self.fuse_i2p_ds_0.append(UnaryBlock(128 * 2, 128, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_ds_1 = nn.ModuleList()
        self.fuse_p2i_ds_1.append(UnaryBlock(256, 128, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_ds_1.append(nn.Sequential(nn.Conv2d(128 * 2, 128, 1), nn.GroupNorm(32, 128), nn.ReLU()))
        self.fuse_i2p_ds_1 = nn.ModuleList()
        self.fuse_i2p_ds_1.append(UnaryBlock(128, 256, use_batch_norm, batch_norm_momentum))
        self.fuse_i2p_ds_1.append(UnaryBlock(256 * 2, 256, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_ds_2 = nn.ModuleList()
        self.fuse_p2i_ds_2.append(UnaryBlock(512, 256, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_ds_2.append(nn.Sequential(nn.Conv2d(256 * 2, 256, 1), nn.GroupNorm(32, 256), nn.ReLU()))
        self.fuse_i2p_ds_2 = nn.ModuleList()
        self.fuse_i2p_ds_2.append(UnaryBlock(256, 512, use_batch_norm, batch_norm_momentum))
        self.fuse_i2p_ds_2.append(UnaryBlock(512 * 2, 512, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_up_0 = nn.ModuleList()
        self.fuse_p2i_up_0.append(UnaryBlock(256, 128, use_batch_norm, batch_norm_momentum))
        self.fuse_p2i_up_0.append(nn.Sequential(nn.Conv2d(128 * 2, 128, 1), nn.GroupNorm(32, 128), nn.ReLU()))
        self.fuse_i2p_up_0 = nn.ModuleList()
        self.fuse_i2p_up_0.append(UnaryBlock(128, 256, use_batch_norm, batch_norm_momentum))
        self.fuse_i2p_up_0.append(UnaryBlock(256 * 2, 256, use_batch_norm, batch_norm_momentum))
        self.align_cfg = cfg['align']
        self.renderer = PointsRenderer(self.align_cfg)
        self.num_corres = cfg['hybrid_matching']['num_correspondences']
        self.pointcloud_source = cfg['hybrid_matching']['pointcloud_source']
        self.map = Fusion_CATL(feat_dim)

    def forward(self, batch, rgbs, K, deps, vps=None):
        n_views = 2
        output = {}
        B, _, H, W = rgbs[0].shape
        feat_p_encode = []
        feat_i_encode = []
        feat_p = batch['features'].clone().detach()
        for block_op in self.pcd_pre_stages:
            feat_p = block_op(feat_p, batch)
        feat_i = [self.cnn_pre_stages(rgbs[i]) for i in range(n_views)]
        feat_p2i = self.gather_p2i(feat_p, batch['p2i_list'][0].squeeze())
        feat_p2i = self.fuse_p2i_ds_0[0](feat_p2i)
        feat_p2i = self.fusep2i(feat_i, feat_p2i, self.fuse_p2i_ds_0[1])
        feat_i2p = self.gather_i2p(feat_i, batch['i2p_list'][0])
        feat_i2p = self.fuse_i2p_ds_0[0](feat_i2p.max(1)[0])
        feat_i2p = self.fusei2p(feat_p, feat_i2p, self.fuse_i2p_ds_0[1])
        feat_p = feat_p + feat_i2p
        feat_i = [feat_i[i] + feat_p2i[i] for i in range(n_views)]
        feat_p_encode.append(feat_p)
        feat_i_encode.append(feat_i)
        for block_op in self.pcd_ds_0:
            feat_p = block_op(feat_p, batch)
        feat_i = [self.cnn_ds_0(feat_i[i]) for i in range(n_views)]
        feat_p2i = self.gather_p2i(feat_p, batch['p2i_list'][1].squeeze())
        feat_p2i = self.fuse_p2i_ds_1[0](feat_p2i)
        feat_p2i = self.fusep2i(feat_i, feat_p2i, self.fuse_p2i_ds_1[1])
        feat_i2p = self.gather_i2p(feat_i, batch['i2p_list'][1])
        feat_i2p = self.fuse_i2p_ds_1[0](feat_i2p.max(1)[0])
        feat_i2p = self.fusei2p(feat_p, feat_i2p, self.fuse_i2p_ds_1[1])
        feat_p = feat_p + feat_i2p
        feat_i = [feat_i[i] + feat_p2i[i] for i in range(n_views)]
        feat_p_encode.append(feat_p)
        feat_i_encode.append(feat_i)
        for block_op in self.pcd_ds_1:
            feat_p = block_op(feat_p, batch)
        feat_i = [self.cnn_ds_1(feat_i[i]) for i in range(n_views)]
        feat_p2i = self.gather_p2i(feat_p, batch['p2i_list'][2].squeeze())
        feat_p2i = self.fuse_p2i_ds_2[0](feat_p2i)
        feat_p2i = self.fusep2i(feat_i, feat_p2i, self.fuse_p2i_ds_2[1])
        feat_i2p = self.gather_i2p(feat_i, batch['i2p_list'][2])
        feat_i2p = self.fuse_i2p_ds_2[0](feat_i2p.max(1)[0])
        feat_i2p = self.fusei2p(feat_p, feat_i2p, self.fuse_i2p_ds_2[1])
        feat_p = feat_p + feat_i2p
        feat_i = [feat_i[i] + feat_p2i[i] for i in range(n_views)]
        for block_i, block_op in enumerate(self.pcd_up_0):
            if block_i % 2 == 1:
                feat_p = torch.cat([feat_p, feat_p_encode.pop()], dim=1)
            feat_p = block_op(feat_p, batch)
        feat_i = [self.cnn_up_0(torch.cat((F.interpolate(feat_i[i], scale_factor=2.0, mode='bilinear', align_corners=True), feat_i_encode[-1][i]), dim=1)) for i in range(n_views)]
        feat_p2i = self.gather_p2i(feat_p, batch['p2i_list'][1].squeeze())
        feat_p2i = self.fuse_p2i_up_0[0](feat_p2i)
        feat_p2i = self.fusep2i(feat_i, feat_p2i, self.fuse_p2i_up_0[1])
        feat_i2p = self.gather_i2p(feat_i, batch['i2p_list'][1])
        feat_i2p = self.fuse_i2p_up_0[0](feat_i2p.max(1)[0])
        feat_i2p = self.fusei2p(feat_p, feat_i2p, self.fuse_i2p_up_0[1])
        feat_p = feat_p + feat_i2p
        feat_i = [feat_i[i] + feat_p2i[i] for i in range(n_views)]
        for block_i, block_op in enumerate(self.pcd_up_1):
            if block_i % 2 == 1:
                feat_p = torch.cat([feat_p, feat_p_encode.pop()], dim=1)
            feat_p = block_op(feat_p, batch)
        feat_i = [self.cnn_up_1(torch.cat((F.interpolate(feat_i[i], scale_factor=2.0, mode='bilinear', align_corners=True), feat_i_encode[-2][i]), dim=1)) for i in range(n_views)]
        pcs_X = batch['points_img']
        pcs_F = self.map(feat_i, feat_p, batch)
        return (pcs_X, pcs_F)

    def gather_p2i(self, feat_p, idx):
        feat_p = torch.cat((feat_p, torch.zeros_like(feat_p[:1, :])), 0)
        return feat_p[idx]

    def gather_i2p(self, feat_i, idx):
        src_feat_i, tgt_feat_i = feat_i
        B, C, H, W = src_feat_i.shape
        feat_i2p = []
        for i in range(B):
            feat_i2p.append(src_feat_i[i].reshape(C, H * W).permute(1, 0))
            feat_i2p.append(tgt_feat_i[i].reshape(C, H * W).permute(1, 0))
        feat_i2p = torch.cat(feat_i2p, 0)
        feat_i2p = torch.cat((feat_i2p, torch.zeros_like(feat_i2p[:1, :])), 0)
        return feat_i2p[idx]

    def fusep2i(self, feat_i, feat_p2i, layer):
        src_feat_i, tgt_feat_i = feat_i
        B, C, H, W = src_feat_i.shape
        src_feat_p2i = []
        tgt_feat_p2i = []
        for i in range(2 * B):
            if i % 2 == 0:
                src_feat_p2i.append(feat_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
            else:
                tgt_feat_p2i.append(feat_p2i[i * H * W:(i + 1) * H * W].unsqueeze(0))
        src_feat_p2i = torch.vstack(src_feat_p2i).permute(0, 2, 1).reshape(B, C, H, W)
        tgt_feat_p2i = torch.vstack(tgt_feat_p2i).permute(0, 2, 1).reshape(B, C, H, W)
        src_feat_p2i = torch.cat([src_feat_i, src_feat_p2i], 1)
        tgt_feat_p2i = torch.cat([tgt_feat_i, tgt_feat_p2i], 1)
        src_feat_p2i = layer(src_feat_p2i)
        tgt_feat_p2i = layer(tgt_feat_p2i)
        return [src_feat_p2i, tgt_feat_p2i]

    def fusei2p(self, feat_p, feat_i2p, layer):
        feat_i2p = torch.cat([feat_p, feat_i2p], -1)
        feat_i2p = layer(feat_i2p)
        return feat_i2p

    def generate_pointclouds(self, K, deps, vps=None):
        n_views = len(deps)
        B, _, H, W = deps[0].shape
        grid = get_grid(B, H, W)
        grid = grid.to(deps[0])
        K_inv = K.inverse()
        pcs_X = [grid_to_pointcloud(K_inv, deps[i], None, grid)[0] for i in range(n_views)]
        if vps is not None:
            pcs_X_rot = [transform_points_Rt(pcs_X[i + 1], vps[i + 1], inverse=True) for i in range(n_views - 1)]
            pcs_X = pcs_X[0:1] + pcs_X_rot
            pcs_X = torch.cat(pcs_X, dim=1).detach().cpu()
        return pcs_X
