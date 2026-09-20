import os, sys
import numpy as np
import torch
import argparse
from utils.common import *
from BaseEngine import BaseEngine
from Dataset.utils import get_dataset_hybrid, get_dataset_hybrid_valid
from torch.utils.data import DataLoader
from functools import partial
from tqdm import tqdm
from model.feature_hybrid.correspondence import *
from model.feature_hybrid.alignment import *
from utils.metrics import evaluate_pose_Rt
from pytorch3d.loss import chamfer_distance
from utils.registration_ransac import SpatialConsistencyAwareRobustEstimator
from utils.calculate_inlier_ratio import CalculateInlierRatio
from utils.model_utils import mse2psnr, compute_loss
import matplotlib.pyplot as plt
from utils.calculate_psnr_overlap import CalculatePSNRAndOverlap
from utils.SC2_PCR import Matcher
from utils.robust_icp import *
ERROR_WRITE = False
cnt = 0

class test(BaseEngine):

    def __init__(self, cfg, split='test'):
        super(test, self).__init__(cfg)
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.dataset, self.neighborhood_limits, self.collate_fn = get_dataset_hybrid_valid(cfg, split=split, valid_name=self.cfg['pkl']['dataset_type'])
        self.n_views = self.cfg['hybrid_matching']['n_views']
        if self.n_views != 2:
            raise ValueError('Registration evaluation requires n_views=2')
        self.num_corres = self.cfg['hybrid_matching']['num_correspondences']
        self.test_loader = DataLoader(self.dataset, batch_size=self.cfg['hybrid_matching']['batch_size'], num_workers=self.cfg['data']['num_workers'], shuffle=False, collate_fn=partial(self.collate_fn, config=self.cfg, neighborhood_limits=self.neighborhood_limits))
        self.align = SpatialConsistencyAwareRobustEstimator(num_triplets=2000, max_triplets=512)
        self.ir_caculator = CalculateInlierRatio(ir_threshold=0.05, fmr_threshold=0.05, rr_threshold=0.1)
        self.PsnrAndOverlap_calculator = CalculatePSNRAndOverlap(threshold=0.025)
        self.Matcher = Matcher(inlier_threshold=0.1, num_node=5000, use_mutual=False, d_thre=0.1, num_iterations=10, ratio=0.95, nms_radius=0.1, max_points=5000, k1=30, k2=20)

    def load_checkpoint(self):
        ckpt_path = self.cfg['ckpt']['ckpt_path']
        ckpt_name = self.cfg['ckpt']['ckpt_name']
        ckpt_path = os.path.join(ckpt_path, ckpt_name)
        print('Restoring checkpoint P{}'.format(ckpt_path))
        ckpt = torch.load(ckpt_path, map_location=self.device)
        iter = ckpt['step']
        old_dict = ckpt['model']
        model_dict = {}
        for k in old_dict:
            if 'module' == k[0:6]:
                print('??????????????????????????????????????')
                model_dict[k[7:]] = old_dict[k]
            else:
                model_dict[k] = old_dict[k]
        self.model.load_state_dict(model_dict)
        self.model.to(self.device)
        print('load_checkpoint')

    def forward_test_batch_ransac_cosine_mutual(self, batch):
        global cnt
        B, _, H, W = batch['rgb_0'].shape
        for k, v in batch.items():
            if type(v) == list:
                batch[k] = [item.to(self.device) for item in v]
            elif type(v) in [dict, float, type(None), np.ndarray]:
                pass
            else:
                batch[k] = v.to(self.device)
        gt_rgb = [batch[f'rgb_{i}'] for i in range(self.n_views)]
        gt_dep = [batch[f'depth_{i}'] for i in range(self.n_views)]
        gt_vps = [batch[f'Rt_{i}'] for i in range(self.n_views)]
        K = batch['K'].to(self.device)
        with torch.no_grad():
            pcs_X, pcs_F = self.model(batch, gt_rgb, K, gt_dep)
        vps = gt_vps[1:]
        generate_vps = []
        cor_loss = []
        for i in range(1, self.n_views):
            corr_i = get_correspondences_mutual(P1=pcs_F[0], P2=pcs_F[i], P1_X=pcs_X[0], P2_X=pcs_X[i], num_corres=2500, ratio_test=False)
        corr_P_idx, corr_Q_idx, weights, _ = corr_i
        generate_vps = []
        for i in range(len(corr_P_idx)):
            tmp_corr_P = corr_P_idx[i].unsqueeze(0)
            tmp_corr_Q = corr_Q_idx[i].unsqueeze(0)
            tmp_weight = weights[i].unsqueeze(0).to(self.device)
            tmp_point_P = nn_gather(pcs_X[0][i].unsqueeze(0), tmp_corr_P.to(self.device))
            tmp_point_Q = nn_gather(pcs_X[1][i].unsqueeze(0), tmp_corr_Q.to(self.device))
            Rt_i = self.align(tmp_point_P, tmp_point_Q, tmp_weight.float())
            generate_vps.append(Rt_i[:, :3])
        Rt_i = torch.cat([generate_vps[i] for i in range(len(generate_vps))])
        generate_vps = []
        generate_vps.append(Rt_i)
        pcs_X_rot = [transform_points_Rt(pcs_X[i + 1], generate_vps[i], inverse=True) for i in range(self.n_views - 1)]
        inlier_ratio = self.ir_caculator(corr_i, pcs_X[0], pcs_X[1], vps, generate_vps)
        overlap_list, psnr_list = self.PsnrAndOverlap_calculator(pcs_X[0], pcs_X[1], gt_rgb[0], gt_rgb[1], vps)
        pcs_X = pcs_X[0:1] + pcs_X_rot
        pr_pc = torch.cat(pcs_X, dim=1).detach().cpu()
        gt_pc = self.model.generate_pointclouds(K, gt_dep, gt_vps)
        metrics = {'instance_id': batch['uid']}
        metrics['IR'] = inlier_ratio['IR']
        metrics['FMR'] = inlier_ratio['FMR']
        metrics['RR'] = inlier_ratio['RR']
        p_metrics = evaluate_pose_Rt(generate_vps[0], gt_vps[1])
        for _k in p_metrics:
            metrics[f'{_k}'] = p_metrics[_k].detach().cpu()
        cham = chamfer_distance(pr_pc.to(self.device), gt_pc.to(self.device), batch_reduction=None)[0].cpu()
        metrics['chamfer'] = cham
        if ERROR_WRITE:
            with open('statistics/3DMatch_rr_fmr_ir.txt', 'a') as file:
                for i in range(len(overlap_list)):
                    if psnr_list[i] > 6 and p_metrics['vp-error_R'][i].item() > 20 or overlap_list[i] < 0.1:
                        import cv2
                        odd_img_path = './statistics/odd_image_couple_scannet'
                        img_pair1 = os.path.join(odd_img_path, 'odd_{}.png'.format(cnt))
                        cnt += 1
                        img_pair2 = os.path.join(odd_img_path, 'odd_{}.png'.format(cnt))
                        cnt += 1
                        cv2.imwrite(img_pair1, np.array(gt_rgb[0].permute(0, 2, 3, 1)[i].cpu() * 255))
                        cv2.imwrite(img_pair2, np.array(gt_rgb[1].permute(0, 2, 3, 1)[i].cpu() * 255))
        return metrics

    def forward_test_batch_ransac_cosine_upcr(self, batch):
        global cnt
        B, _, H, W = batch['rgb_0'].shape
        for k, v in batch.items():
            if type(v) == list:
                batch[k] = [item.to(self.device) for item in v]
            elif type(v) in [dict, float, type(None), np.ndarray]:
                pass
            else:
                batch[k] = v.to(self.device)
        gt_rgb = [batch[f'rgb_{i}'] for i in range(self.n_views)]
        gt_dep = [batch[f'depth_{i}'] for i in range(self.n_views)]
        gt_vps = [batch[f'Rt_{i}'] for i in range(self.n_views)]
        K = batch['K'].to(self.device)
        with torch.no_grad():
            pcs_X, pcs_F = self.model(batch, gt_rgb, K, gt_dep)
        vps = gt_vps[1:]
        generate_vps = []
        for i in range(1, self.n_views):
            corr_i = get_correspondences_mutual(P1=pcs_F[0], P2=pcs_F[i], P1_X=pcs_X[0], P2_X=pcs_X[i], num_corres=2000, ratio_test=False)
        corr_P_idx, corr_Q_idx, weights, _ = corr_i
        inlier_threshold = 0.1
        generate_vps = []
        for i in range(len(corr_P_idx)):
            tmp_corr_P = corr_P_idx[i].unsqueeze(0)
            tmp_corr_Q = corr_Q_idx[i].unsqueeze(0)
            tmp_weight = weights[i].unsqueeze(0).to(self.device)
            tmp_point_P = nn_gather(pcs_X[0][i].unsqueeze(0), tmp_corr_P.to(self.device))
            tmp_point_Q = nn_gather(pcs_X[1][i].unsqueeze(0), tmp_corr_Q.to(self.device))
            Rt_coarse = self.align(tmp_point_P, tmp_point_Q, tmp_weight.float())
            R_coarse = Rt_coarse[:, :3, :3]
            t_coarse = Rt_coarse[:, :3, 3].unsqueeze(-1)
            P_trans = torch.matmul(R_coarse, tmp_point_P.permute(0, 2, 1)) + t_coarse
            P_trans = P_trans.permute(0, 2, 1)
            diff = torch.norm(tmp_point_Q - P_trans, dim=-1)
            inlier_mask = (diff < inlier_threshold).float()
            if inlier_mask.sum() < 6:
                print('Warning: Too few inliers found, using all points.')
                refined_weight = tmp_weight
                Rt_refined = self.align(tmp_point_P, tmp_point_Q, refined_weight.float())
                Rt_refined = Rt_refined.to(tmp_point_P)
            else:
                refined_weight = tmp_weight * inlier_mask
                mask_bool = inlier_mask.bool()
                P_inliers = tmp_point_P[mask_bool]
                Q_inliers = tmp_point_Q[mask_bool]
                tmp_weight_inliers = tmp_weight[mask_bool]
                P_inliers = P_inliers.unsqueeze(0)
                Q_inliers = Q_inliers.unsqueeze(0)
                Rt_refined = self.Matcher.SC2_PCR(P_inliers, Q_inliers)
                Rt_refined = iterative_custom_refinement(P_inliers.squeeze(0), Q_inliers.squeeze(0), Rt_refined.squeeze(0), align_method=self.align, base_weights=tmp_weight_inliers.squeeze(0))
                Rt_refined = Rt_refined.unsqueeze(0).to(P_inliers)
            generate_vps.append(Rt_refined[:, :3])
        Rt_i = torch.cat([generate_vps[i] for i in range(len(generate_vps))])
        generate_vps = []
        generate_vps.append(Rt_i)
        pcs_X_rot = [transform_points_Rt(pcs_X[i + 1], generate_vps[i], inverse=True) for i in range(self.n_views - 1)]
        inlier_ratio = self.ir_caculator(corr_i, pcs_X[0], pcs_X[1], vps, generate_vps)
        overlap_list, psnr_list = self.PsnrAndOverlap_calculator(pcs_X[0], pcs_X[1], gt_rgb[0], gt_rgb[1], vps)
        pcs_X = pcs_X[0:1] + pcs_X_rot
        pr_pc = torch.cat(pcs_X, dim=1).detach().cpu()
        gt_pc = self.model.generate_pointclouds(K, gt_dep, gt_vps)
        metrics = {'instance_id': batch['uid']}
        metrics['IR'] = inlier_ratio['IR']
        metrics['FMR'] = inlier_ratio['FMR']
        metrics['RR'] = inlier_ratio['RR']
        p_metrics = evaluate_pose_Rt(generate_vps[0], gt_vps[1])
        for _k in p_metrics:
            metrics[f'{_k}'] = p_metrics[_k].detach().cpu()
        cham = chamfer_distance(pr_pc.to(self.device), gt_pc.to(self.device), batch_reduction=None)[0].cpu()
        metrics['chamfer'] = cham
        return metrics

    def test(self):
        if self.cfg['ckpt']['load_ckpt'] == True:
            self.load_checkpoint()
        all_metrics = {}
        self.model.eval()
        num = 0
        tqdm_loader = tqdm(self.test_loader, disable=False, dynamic_ncols=True)
        for i, batch in enumerate(tqdm_loader):
            method = self.cfg.get('evaluation', {}).get('estimator', 'refined_sc2')
            if method == 'ransac':
                b_metrics = self.forward_test_batch_ransac_cosine_mutual(batch)
            elif method == 'refined_sc2':
                b_metrics = self.forward_test_batch_ransac_cosine_upcr(batch)
            else:
                raise ValueError('Unknown estimator: ' + method)
            if b_metrics is None:
                continue
            for metric in b_metrics:
                final_metric = b_metrics[metric]
                if metric in all_metrics:
                    all_metrics[metric] = torch.cat((all_metrics[metric], final_metric), dim=0)
                else:
                    all_metrics[metric] = final_metric
        print('-------------- test mode | All scene --------------')
        r_acc = []
        t_acc = []
        c_acc = []
        ir_acc = []
        if not all_metrics:
            raise ValueError('The evaluation dataset contains no valid pairs')
        r_err = all_metrics['vp-error_R']
        t_err = all_metrics['vp-error_t']
        c_err = all_metrics['chamfer'] * 1000
        i_err = all_metrics['IR']
        inlier_ratio_thresholds = [0.3, 0.5, 0.7]
        for error in [5, 10, 45]:
            r_acc.append((r_err <= error).float().mean().item())
        for error in [5, 10, 25]:
            t_acc.append((t_err <= error).float().mean().item())
        for error in [1, 5, 10]:
            c_acc.append((c_err <= error).float().mean().item())
        r_acc_str = '  |  '.join([f'{x * 100:4.1f}' for x in r_acc])
        t_acc_str = '  |  '.join([f'{x * 100:4.1f}' for x in t_acc])
        c_acc_str = '  |  '.join([f'{x * 100:4.1f}' for x in c_acc])
        print(f'Rotation Accuracies:        {r_acc_str} |  mean:  {r_err.mean()} ;median:  {r_err.median()}')
        print(f'Translation Accuracies:     {t_acc_str} |  mean:  {t_err.mean()} ;median:  {t_err.median()}')
        print(f'Chamfer Accuracies:         {c_acc_str} |  mean:  {c_err.mean()} ;median:  {c_err.median()}')
        print(f'excel format: {r_acc_str} | {r_err.mean()} | {r_err.median()} | {t_acc_str} | {t_err.mean()} | {t_err.median()} | {c_acc_str} | {c_err.mean()} | {c_err.median()}')
        print('-----------------------------------------------------------')
        write_to_file(all_metrics, path=os.path.join(self.cfg['data']['output'], 'metrics'))

def main_real_test(args):
    cfg = args.cfg
    if args.ckpt_path is not None:
        cfg['ckpt']['ckpt_name'] = args.ckpt_name
        cfg['ckpt']['ckpt_path'] = args.ckpt_path
    matching_real_test = test(cfg, split='test')
    matching_real_test.test()

def main_sim_test(args):
    cfg = args.cfg
    if args.ckpt_path is not None:
        cfg['ckpt']['ckpt_name'] = args.ckpt_name
        cfg['ckpt']['ckpt_path'] = args.ckpt_path
    matching_sim_test = test(cfg, split='test')
    matching_sim_test.test()
if __name__ == '__main__':
    setup_seed(seed=1001)
    args = parse_args()
    if args.cfg['type'] == 'sim':
        main_sim_test(args)
    elif args.cfg['type'] == 'real':
        main_real_test(args)
    else:
        raise ValueError('Evaluation requires type sim or real')
