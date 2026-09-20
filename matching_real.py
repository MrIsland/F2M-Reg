import os, sys
import time
import numpy as np
import torch.autograd
from tqdm import tqdm
from utils.save_utils import save_poses, save_poses_list, save_poses_range
from model.scene_rep import JointEncoding
from functools import partial
from BaseEngine import BaseEngine
from torch.utils.tensorboard import SummaryWriter
from Dataset.utils import get_dataset_hybrid, get_dataset_hybrid_valid
from torch.utils.data import DataLoader
from utils.common import *
from model.feature_hybrid.correspondence import *
from model.feature_hybrid.alignment import *
from loss import FineMatching, Circle_loss_2, Circle_loss, Cor_loss
from utils.metrics import evaluate_pose_Rt
from pytorch3d.loss import chamfer_distance
from utils.SC2_PCR import Matcher
from Mapping_pixel_dataset import Mapping_Pixel_Dataset
from utils.printTime import getCurrentDatetime
from utils.registration_ransac import SpatialConsistencyAwareRobustEstimator
from model.feature_hybrid.model_util import points_to_ndc

class Matching_Real(BaseEngine):

    def __init__(self, cfg, split='train'):
        super(Matching_Real, self).__init__(cfg)
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.dataset, self.neighborhood_limits, self.collate_fn = get_dataset_hybrid(cfg, split=split)
        self.Matcher = Matcher()
        self.path_tsboard = os.path.join(self.cfg['data']['output'], 'tsboard_sim')
        self.create_writer(self.path_tsboard)
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.get_pose_representation()
        self.num_scenes = self.dataset.scenes_id.shape[0]
        self.n_views = self.cfg['hybrid_matching']['n_views']
        self.num_corres = self.cfg['hybrid_matching']['num_correspondences']
        self.num_epochs = self.cfg['training']['sim']['num_epochs']
        self.cnt = 0
        self.ckpt_name = None
        self.loss_fn = Circle_loss(self.cfg)
        self.loss_fn_2 = Circle_loss_2(self.cfg)
        self.loss_fn_cor_loss = Cor_loss(self.cfg)
        self.loss_fn_fine_matching = FineMatching(self.cfg)
        self.overlap_radius = self.cfg['hybrid_matching']['overlap_radius']
        self.eval_step = self.cfg['training']['eval_step']
        self.step = 0
        self.step_epoch = 0
        self.best_loss = 1000000000.0
        self.pointcloud_source = self.cfg['hybrid_matching']['pointcloud_source']
        self.align = SpatialConsistencyAwareRobustEstimator(num_triplets=1000, max_triplets=256)
        valid_dataset, valid_nei, valid_collate_fn = get_dataset_hybrid_valid(cfg, split='valid', valid_name=cfg['name'])
        self.valid_loader = DataLoader(valid_dataset, batch_size=self.cfg['hybrid_matching']['batch_size'], num_workers=self.cfg['data']['num_workers'], shuffle=False, collate_fn=partial(valid_collate_fn, config=self.cfg, neighborhood_limits=valid_nei))

    def train(self):
        if self.cfg['ckpt']['load_ckpt'] == True:
            self.load_checkpoint()
        for iter in range(0, self.num_epochs):
            self.dataset.shuffle_scenes()
            for scene in range(0, self.num_scenes):
                self.update_scene(scene)
                rays_d = self.get_scene_rays_d()
                while self.dataset.update_part():
                    self.train_scene(iter, scene, rays_d)
                self.record_done_scene()
                if (scene + 1) % 50 == 0:
                    self.save_ckpt_scene_iter(scene + 1, iter + 1)
            self.save_ckpt_scene_iter(scene + 1, iter + 1)

    def train_scene(self, iter, scene, rays_d):
        print('-------------- iter:  {} |  scene: {}-{} --------------'.format(iter, self.current_scene, self.dataset.part))
        model_NeRF, optimizer_nerf, data_loader, bbox_dict = self.get_scene_optim_loader()
        mapping_pixel_dataset = Mapping_Pixel_Dataset(self.cfg, self.dataset.h, self.dataset.w, self.dataset.__len__() + 1, self.dataset.num_rays_per_frame, self.device)
        self.model.train()
        t_loader = tqdm(data_loader, disable=False, dynamic_ncols=True)
        current_scene_num_frames = self.dataset.data_dict[self.cfg['name']][self.current_scene]['ori_num_frames']
        print('current_scene_num_frames:  {}'.format(current_scene_num_frames))
        init_matrix = torch.from_numpy(np.array([[0.0, 0.0, 1.0, 0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])).float()
        global_poses = [init_matrix for i in range(current_scene_num_frames)]
        self.optimization(model_NeRF, global_poses, rays_d, t_loader, optimizer_nerf, bbox_dict, mapping_pixel_dataset)
        if self.step > self.cfg['training']['eval_step']:
            none_grad(self.model)
            self.validate()
            self.step_epoch += 1
            self.step = 0
            self.model.train()
        if self.cfg['mesh']['mesh_scene_flag'] and self.current_scene in self.cfg['mesh']['mesh_scenes']:
            begin = self.dataset.part * self.dataset.subscene_frames
            est_c2w_pose = []
            for i in range(self.dataset.__len__() + 1):
                id = begin + i * self.dataset.view_spacing
                est_c2w_pose.append(global_poses[id])
            est_c2w_pose = torch.stack([est_c2w_pose[i] for i in range(len(est_c2w_pose))])
            save_path = os.path.join(self.cfg['data']['output'], str(iter), self.current_scene)
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            self.save_NeRF_ckpt(model_NeRF, est_c2w_pose, bbox_dict['bound'], bbox_dict['marching_cubes_bound'], save_path)
            self.save_mesh('_part{}'.format(self.dataset.part), iter, model_NeRF, bbox_dict['bound'], bbox_dict['marching_cubes_bound'])

    def forward_test_batch(self, batch):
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
        import time
        with torch.no_grad():
            pcs_X, pcs_F = self.model(batch, gt_rgb, K, gt_dep)
        vps = gt_vps[1:]
        for i in range(1, self.n_views):
            corr_i = get_correspondences(P1=pcs_F[0], P2=pcs_F[i], P1_X=pcs_X[0], P2_X=pcs_X[i], num_corres=5000, ratio_test=False)
            corr_P_idx, corr_Q_idx, weights, _ = corr_i
            corr_P = nn_gather(pcs_X[0], corr_P_idx)
            corr_Q = nn_gather(pcs_X[i], corr_Q_idx)
            Rt_i = self.align(corr_P, corr_Q, weights)
            corr_P_rot = transform_points_Rt(corr_P, Rt_i[:, :3])
            dist_PQ = (corr_P_rot - corr_Q).norm(p=2, dim=2)
            weights_norm = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-09)
            corr_loss = (weights_norm * dist_PQ).sum(dim=1)
        return sum(corr_loss)

    def get_loss_from_ret(self, ret, rgb=True, sdf=True, depth=False, fs=True, smooth=False):
        loss = 0
        if rgb:
            loss_rgb = ret['rgb_loss']
            loss += self.cfg['training']['rgb_weight'] * ret['rgb_loss']
        if depth:
            loss += self.cfg['training']['depth_weight'] * ret['depth_loss']
        if sdf:
            loss_sdf = ret['sdf_loss']
            loss += self.cfg['training']['sdf_weight'] * ret['sdf_loss']
        if fs:
            loss_fs = ret['fs_loss']
            loss += self.cfg['training']['fs_weight'] * ret['fs_loss']
        if smooth and self.cfg['training']['smooth_weight'] > 0:
            loss += self.cfg['training']['smooth_weight'] * self.smoothness(self.cfg['training']['smooth_pts'], self.cfg['training']['smooth_vox'], margin=self.cfg['training']['smooth_margin'])
        return loss

    def select_samples(self, H, W, samples):
        indice = random.sample(range(H * W), int(samples))
        indice = torch.tensor(indice)
        return indice

    def get_scene_optim_loader(self):
        bbox = torch.from_numpy(np.array([[-3.0, 7.0], [-5.0, 5.0], [-4.0, 4.0]])).to(self.device)
        marching_cubes = torch.from_numpy(np.array([[-3.0, 7.0], [-5.0, 5.0], [-4.0, 4.0]])).to(self.device)
        model_NeRF = JointEncoding(self.cfg, bbox).to(self.device)
        bbox_dict = {'bound': bbox, 'marching_cubes_bound': marching_cubes}
        trainable_parameters = [{'params': model_NeRF.decoder.parameters(), 'weight_decay': 1e-06, 'lr': float(self.cfg['mapping']['lr_decoder'])}, {'params': model_NeRF.embed_fn.parameters(), 'eps': 1e-15, 'lr': float(self.cfg['mapping']['lr_embed'])}]
        if not self.cfg['grid']['oneGrid']:
            trainable_parameters.append({'params': model_NeRF.embed_fn_color.parameters(), 'eps': 1e-15, 'lr': float(self.cfg['mapping']['lr_embed_color'])})
        optimizer_nerf = torch.optim.Adam(trainable_parameters, betas=(0.9, 0.99))
        data_loader = DataLoader(self.dataset, batch_size=self.cfg['hybrid_matching']['batch_size'], num_workers=self.cfg['data']['num_workers'], shuffle=False, collate_fn=partial(self.collate_fn, config=self.cfg, neighborhood_limits=self.neighborhood_limits[self.dataset.current_scene_id]))
        return (model_NeRF, optimizer_nerf, data_loader, bbox_dict)

    def update_scene(self, index):
        self.dataset.update_current_scene(index)
        self.current_scene = self.dataset.scenes[self.dataset.current_scene_id]

    def create_writer(self, path):
        self.writer = SummaryWriter(log_dir=path)
        if not os.path.exists(path):
            os.makedirs(path)

    def build_optimizer(self, network=None):
        if network == None:
            network = self.model
        params = network.parameters()
        return torch.optim.Adam(params, lr=float(self.cfg['training']['sim']['optimizer_lr']), eps=0.0001, weight_decay=float(self.cfg['training']['sim']['weight_decay']))

    def build_scheduler(self):
        return torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=1)

    def save_ckpt_scene_iter(self, scene_iter, iter):
        model_state = self.model.state_dict()
        optim_state = self.optimizer.state_dict()
        if self.ckpt_name is not None:
            name = self.ckpt_name + '|_{}_{}_{:07d}'.format(self.cfg['name'], self.cfg['type'], iter)
        else:
            name = 'checkpoint_{}_{}_iter_{}_scene_iter_{:07d}.pkl'.format(self.cfg['name'], self.cfg['type'], iter, scene_iter)
        checkpoint = {'model': model_state, 'optim': optim_state, 'step': iter, 'cfg': self.cfg, 'type': self.cfg['type'], 'name': name}
        path = os.path.join(self.cfg['data']['output'], name)
        print('Save a checkpoint {}'.format(name))
        torch.save(checkpoint, path)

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
                model_dict[k[7:]] = old_dict[k]
            else:
                model_dict[k] = old_dict[k]
        self.model.load_state_dict(model_dict)
        self.model.to(self.device)
        self.optimizer.load_state_dict(ckpt['optim'])
        print('load_checkpoint')

    def save_mesh(self, i, iter, model, bounding_box, marching_cube_bound, voxel_size=0.05):
        path = os.path.join(self.cfg['data']['output'], str(iter), self.current_scene)
        if not os.path.exists(path):
            os.makedirs(path)
        mesh_savepath = os.path.join(path, 'mesh_track{}.ply'.format(i))
        extract_mesh(model.query_sdf, self.cfg, bounding_box, color_func=model.query_color, marching_cube_bound=marching_cube_bound, voxel_size=voxel_size, mesh_savepath=mesh_savepath)

    def optimization(self, model_NeRF, global_poses, rays_d, t_loader, optimizer_nerf, bbox_dict, mapping_pixel_dataset):
        self.first_frame_mapping(model_NeRF, optimizer_nerf, rays_d, bbox_dict, mapping_pixel_dataset, self.cfg['mapping']['first_iters'])
        valid = False
        for i, batch in enumerate(t_loader):
            self.step += 1
            output = self.Init_batch_cao_ransac(batch, global_poses, i, feature_grad=True, valid=valid)
            self.tracking_mapping(batch, global_poses, model_NeRF, optimizer_nerf, rays_d, i, mapping_pixel_dataset, valid=valid, tracking_n_iters=self.cfg['tracking']['iters'], mapping_n_iters=self.cfg['mapping']['iters'])
            self.matcher_optimization(batch, output, global_poses, i)

    def first_frame_mapping(self, model_NeRF, optimizer_nerf, batch_rays_d, bbox_dict, mapping_pixel_dataset, n_iters=100):
        c2w = torch.from_numpy(np.array([[0.0, 0.0, 1.0, 0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])).float().to(self.device)
        model_NeRF.train()
        current_frame_id = self.dataset.part * self.dataset.subscene_frames
        print('First frame mapping...  current_frame_id:  {}'.format(current_frame_id))
        depth_img, rgb_img = self.dataset.get_ori_rgb_depth(self.current_scene, current_frame_id, self.device)
        mapping_pixel_dataset.add_frames(batch_rays_d, rgb_img, depth_img, self.dataset.part * self.dataset.subscene_frames, filter_depth=self.cfg['mapping']['filter_depth'])
        for i in range(n_iters):
            optimizer_nerf.zero_grad()
            indice = self.select_samples(self.dataset.h, self.dataset.w, self.cfg['mapping']['sample'])
            indice_h, indice_w = (indice % self.dataset.h, indice // self.dataset.h)
            rays_d_cam = batch_rays_d.squeeze(0)[indice_h, indice_w, :].to(self.device)
            target_s = rgb_img.squeeze(0)[indice_h, indice_w, :].to(self.device)
            target_d = depth_img.squeeze(0)[indice_h, indice_w].to(self.device).unsqueeze(-1)
            rays_o = c2w[None, :3, -1].repeat(self.cfg['mapping']['sample'], 1)
            rays_d = torch.sum(rays_d_cam[..., None, :] * c2w[:3, :3], -1)
            ret = model_NeRF.forward(rays_o, rays_d, target_s, target_d)
            loss = self.get_loss_from_ret(ret)
            loss.backward()
            optimizer_nerf.step()
        if self.cfg['mapping']['first_mesh']:
            self.save_mesh('_part{}_frame{}'.format(self.dataset.part, current_frame_id), self.step_epoch, model_NeRF, bbox_dict['bound'], bbox_dict['marching_cubes_bound'])

    def matcher_optimization(self, batch, output_ori, global_poses, iter):
        import time
        vps = []
        for idx in range(batch['uid'].shape[0]):
            uid = batch['uid'][idx]
            _uid = iter * self.cfg['hybrid_matching']['batch_size']
            tuple_id = self.dataset.instances[self.current_scene][self.dataset.part][_uid + idx][2]
            vps.append(torch.inverse(global_poses[tuple_id[1]]) @ global_poses[tuple_id[0]])
        vps_final = [torch.cat([vps[p][:3].unsqueeze(0).to(self.device) for p in range(len(vps))])]
        self.optimizer.zero_grad()
        loss, flag = self.forward_batch_matcher(batch, output_ori, vps_final)
        if flag is False:
            return
        loss += self.loss_fn_cor_loss(output_ori, vps_final[0])
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        self.writer.add_scalar('Loss/Real/loss', loss, self.cnt)
        self.cnt += 1

    def Init_batch_cao_ransac(self, batch, global_poses, iter, feature_grad=False, valid=True):
        B, _, H, W = batch['rgb_0'].shape
        self.model.train()
        output = {}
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
        if feature_grad == True:
            pcs_X, pcs_F = self.model(batch, gt_rgb, K, gt_dep)
        else:
            with torch.no_grad():
                pcs_X, pcs_F = self.model(batch, gt_rgb, K, gt_dep)
        output['pcs_X'] = pcs_X
        output['pcs_F'] = pcs_F
        vps = gt_vps[1:]
        generate_vps = []
        generate_vps_tmp = []
        cor_loss = []
        for i in range(1, self.n_views):
            corr_i = get_correspondences(P1=pcs_F[0], P2=pcs_F[i], P1_X=pcs_X[0], P2_X=pcs_X[i], num_corres=256, ratio_test=True)
            ori_vps = []
            refine_pose = []
            gradient_pose_ransac = []
            Rt_i, corr_loss_i = align(corr_i, pcs_X[0], pcs_X[i], self.cfg['align'])
            cor_loss.append(corr_loss_i)
            gradient_pose_ransac.append(Rt_i[:, :3])
            Rt_i = torch.cat([gradient_pose_ransac[p] for p in range(len(gradient_pose_ransac))])
            generate_vps.append(Rt_i)
            output[f'corres_{i}'] = corr_i
            output[f'vp_{i}'] = Rt_i
        if valid == True:
            print('------- Init_batch_pose -------')
            list_angle, list_dis, list_tuple_id = ([], [], [])
            for i in range(generate_vps[0].shape[0]):
                _uid = iter * self.cfg['hybrid_matching']['batch_size']
                tuple_id = self.dataset.instances[self.current_scene][self.dataset.part][_uid + i][2]
                print('tuple_id:    {}'.format(tuple_id))
                rot = generate_vps[0][i][:3, :3].detach().cpu().unsqueeze(0)
                trans = generate_vps[0][i][:3, 3].detach().cpu().unsqueeze(0)
                gt_rot = vps[0][i][:3, :3].detach().cpu().unsqueeze(0)
                gt_trans = vps[0][i][:3, 3].detach().cpu().unsqueeze(0)
                angle, dis = validate_pose(rot, gt_rot, trans, gt_trans)
                print('angle:  {}°,  dis:   {}m'.format(angle.numpy(), dis.numpy()))
                list_angle.append(angle)
                list_dis.append(dis)
                list_tuple_id.append(tuple_id)
            self.record_valid_pose_error('Init_batch_pose', list_angle, list_dis, list_tuple_id)
            print('------- Init_batch_pose -------')
        for idx, Rt in enumerate(output['vp_1']):
            uid = batch['uid'][idx]
            _uid = iter * self.cfg['hybrid_matching']['batch_size']
            tuple_id = self.dataset.instances[self.current_scene][self.dataset.part][_uid + idx][2]
            global_poses[tuple_id[0]] = global_poses[tuple_id[1]] @ torch.cat([Rt.detach().cpu(), torch.FloatTensor([[0, 0, 0, 1]])])
        return output

    def forward_batch_matcher(self, batch, output_ori, vps, vis_covariance_flag=False):
        pcs_X = output_ori['pcs_X']
        pcs_F = output_ori['pcs_F']
        corr_list, src_pcd_list, tgt_pcd_list = ([], [], [])
        src_feats_list, tgt_feats_list = ([], [])
        valid_id = []
        for i in range(vps[0].shape[0]):
            mask1 = (pcs_X[0][i] == torch.tensor([0.0, 0.0, 0.0]).to(self.device)).all(dim=1)
            mask2 = (pcs_X[1][i] == torch.tensor([0.0, 0.0, 0.0]).to(self.device)).all(dim=1)
            mask1 = torch.nonzero(~mask1)
            mask2 = torch.nonzero(~mask2)
            src_pcd = pcs_X[0][i][mask1].squeeze()
            tgt_pcd = pcs_X[1][i][mask2].squeeze()
            src_feats = pcs_F[0][i][mask1].squeeze()
            tgt_feats = pcs_F[1][i][mask2].squeeze()
            src_pcd_list.append(src_pcd)
            tgt_pcd_list.append(tgt_pcd)
            src_feats_list.append(src_feats)
            tgt_feats_list.append(tgt_feats)
            corr = get_correspondences_gpu(to_o3d_pcd(src_pcd), to_o3d_pcd(tgt_pcd), torch.cat([vps[0][i].cpu(), torch.FloatTensor([[0, 0, 0, 1]])]), self.overlap_radius)
            corr_list.append(corr)
            if corr.shape[0] < 256:
                uid = batch['uid']
                tmp = self.dataset.part * self.dataset.subscene_frames
                tuple_id = (tmp + 20 * (uid[i] + 1), tmp + 20 * uid[i])
                print('corr少于256 tuple_id:  {}'.format(tuple_id))
                continue
            valid_id.append(i)
        if vis_covariance_flag is True:
            vis_covariance_matrix(src_feats_list)
        if len(valid_id) == 0:
            return (0, False)
        loss = self.loss_fn_2(corr_list, vps, src_pcd_list, tgt_pcd_list, src_feats_list, tgt_feats_list, valid_id)
        return (loss, True)

    def tracking_mapping(self, batch, global_poses, model_NeRF, optimizer_nerf, batch_rays_d, iter, mapping_pixel_dataset, valid=True, tracking_n_iters=10, mapping_n_iters=10):
        model_NeRF.train()
        batch_size = batch['uid'].shape[0]
        tuple_id_list = []
        for idx in range(batch_size):
            uid = batch['uid'][idx]
            _uid = iter * self.cfg['hybrid_matching']['batch_size']
            tuple_id = self.dataset.instances[self.current_scene][self.dataset.part][_uid + idx][2]
            cur_c2w = global_poses[tuple_id[0]]
            tuple_id_list.append(tuple_id[0])
            depth_img, rgb_img = self.dataset.get_ori_rgb_depth(self.current_scene, tuple_id[0], self.device)
            self.freeze_model_NeRF(model_NeRF)
            indice = None
            best_sdf_loss = None
            thresh = 0
            iW = self.cfg['tracking']['ignore_edge_W']
            iH = self.cfg['tracking']['ignore_edge_H']
            cur_rot, cur_trans, pose_optimizer = self.get_pose_param_optim(cur_c2w[None, ...], mapping=False)
            for i in range(tracking_n_iters):
                c2w_est = self.matrix_from_tensor(cur_rot, cur_trans).to(self.device)
                if indice is None:
                    indice = self.select_samples(self.dataset.h - iH * 2, self.dataset.w - iW * 2, self.cfg['tracking']['sample'])
                    indice_h, indice_w = (indice % (self.dataset.h - iH * 2), indice // (self.dataset.h - iH * 2))
                    rays_d_cam = batch_rays_d.squeeze(0)[iH:-iH, iW:-iW, :][indice_h, indice_w, :].to(self.device)
                target_s = rgb_img.squeeze(0)[iH:-iH, iW:-iW, :][indice_h, indice_w, :].to(self.device)
                target_d = depth_img.squeeze(0)[iH:-iH, iW:-iW][indice_h, indice_w].to(self.device).unsqueeze(-1)
                rays_o = c2w_est[..., :3, -1].repeat(self.cfg['tracking']['sample'], 1)
                rays_d = torch.sum(rays_d_cam[..., None, :] * c2w_est[:, :3, :3], -1)
                ret = model_NeRF.forward(rays_o, rays_d, target_s, target_d)
                loss = self.get_loss_from_ret(ret)
                if best_sdf_loss is None:
                    best_sdf_loss = loss.cpu().item()
                    best_c2w_est = c2w_est.detach()
                with torch.no_grad():
                    c2w_est = self.matrix_from_tensor(cur_rot, cur_trans)
                    if loss.cpu().item() < best_sdf_loss:
                        best_sdf_loss = loss.cpu().item()
                        best_c2w_est = c2w_est.detach()
                        thresh = 0
                    else:
                        thresh += 1
                if thresh > self.cfg['tracking']['wait_iters']:
                    break
                pose_optimizer.zero_grad()
                loss.backward()
                pose_optimizer.step()
            if self.cfg['tracking']['best']:
                global_poses[tuple_id[0]] = best_c2w_est.detach().cpu().clone()[0]
            else:
                global_poses[tuple_id[0]] = c2w_est.detach().cpu().clone()[0]
            if tuple_id[0] % self.cfg['mapping']['map_every'] == 0:
                mapping_pixel_dataset.add_frames(batch_rays_d, rgb_img, depth_img, tuple_id[0])
                self.mapping_optim_pose(global_poses, model_NeRF, optimizer_nerf, mapping_pixel_dataset, idx, tuple_id_list, n_iters=mapping_n_iters)
        if valid == True:
            gt_vps = [batch[f'Rt_{i}'] for i in range(self.n_views)]
            vps = gt_vps[1:]
            print('------- tracking_mapping -------')
            list_angle, list_dis, list_tuple_id = ([], [], [])
            for i in range(len(tuple_id_list)):
                uid = batch['uid'][i]
                _uid = iter * self.cfg['hybrid_matching']['batch_size']
                tuple_id = self.dataset.instances[self.current_scene][self.dataset.part][_uid + i][2]
                est_trans_matrix = np.linalg.inv(global_poses[tuple_id[1]].numpy()) @ global_poses[tuple_id[0]].numpy()
                rot = torch.from_numpy(est_trans_matrix[:3, :3]).unsqueeze(0)
                trans = torch.from_numpy(est_trans_matrix[:3, 3]).unsqueeze(0)
                gt_rot = vps[0][i][:3, :3].detach().cpu().unsqueeze(0)
                gt_trans = vps[0][i][:3, 3].detach().cpu().unsqueeze(0)
                angle, dis = validate_pose(rot, gt_rot, trans, gt_trans)
                print('tuple_id: {}-{} angle:  {}°,  dis:   {}m'.format(tuple_id[0], tuple_id[1], angle.numpy(), dis.numpy()))
                list_angle.append(angle)
                list_dis.append(dis)
                list_tuple_id.append(tuple_id)
            self.record_valid_pose_error('tracking_mapping', list_angle, list_dis, list_tuple_id)
            print('------- tracking_mapping -------')

    def mapping_optim_pose(self, global_poses, model_NeRF, optimizer_nerf, mapping_pixel_dataset, current_idx, tuple_id_list, n_iters):
        self.unfreeze_model_NeRF(model_NeRF)
        num_frames = mapping_pixel_dataset.frame_ids.shape[0]
        final_frame_id = mapping_pixel_dataset.frame_ids[num_frames - 1]
        poses = torch.stack([global_poses[i] for i in range(0, final_frame_id + 1)]).to(self.device)
        poses_fixed = torch.nn.parameter.Parameter(poses[:tuple_id_list[0]])
        cur_rot, cur_trans, pose_optimizer = self.get_pose_param_optim(poses[tuple_id_list[0]:])
        pose_optim = self.matrix_from_tensor(cur_rot, cur_trans).to(self.device)
        poses_all = torch.cat([poses_fixed, pose_optim], dim=0)
        if pose_optimizer is not None:
            pose_optimizer.zero_grad()
        optimizer_nerf.zero_grad()
        for i in range(n_iters):
            rays, ids = mapping_pixel_dataset.sample_global_rays(self.cfg['mapping']['sample'])
            rays_d_cam = rays[..., :3].to(self.device)
            target_s = rays[..., 3:6].to(self.device)
            target_d = rays[..., 6:7].to(self.device)
            rays_d = torch.sum(rays_d_cam[..., None, None, :] * poses_all[ids, None, :3, :3], -1)
            rays_o = poses_all[ids, None, :3, -1].repeat(1, rays_d.shape[1], 1).reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)
            ret = model_NeRF.forward(rays_o, rays_d, target_s, target_d)
            loss = self.get_loss_from_ret(ret)
            optimizer_nerf.zero_grad()
            loss.backward(retain_graph=True)
            optimizer_nerf.step()
            if pose_optimizer is not None and (i + 1) % self.cfg['mapping']['pose_accum_step'] == 0:
                pose_optimizer.step()
                pose_optim = self.matrix_from_tensor(cur_rot, cur_trans).to(self.device)
                poses_all = torch.cat([poses_fixed, pose_optim], dim=0)
                pose_optimizer.zero_grad()
        if pose_optimizer is not None:
            pose_optim = self.matrix_from_tensor(cur_rot, cur_trans)
            poses_all = torch.cat([poses_fixed, pose_optim], dim=0)
            for i in tuple_id_list:
                global_poses[i] = poses_all[i].detach().cpu().clone()

    def freeze_model_NeRF(self, model_NeRF):
        for param in model_NeRF.embed_fn.parameters():
            param.requires_grad = False
        for param in model_NeRF.decoder.parameters():
            param.requires_grad = False

    def unfreeze_model_NeRF(self, model_NeRF):
        for param in model_NeRF.embed_fn.parameters():
            param.requires_grad_(True)
        for param in model_NeRF.decoder.parameters():
            param.requires_grad_(True)

    def get_pose_param_optim(self, poses, mapping=True):
        task = 'mapping' if mapping else 'tracking'
        cur_trans = torch.nn.parameter.Parameter(poses[:, :3, 3])
        cur_rot = torch.nn.parameter.Parameter(self.matrix_to_tensor(poses[:, :3, :3]))
        pose_optimizer = torch.optim.Adam([{'params': cur_rot, 'lr': self.cfg[task]['lr_rot']}, {'params': cur_trans, 'lr': self.cfg[task]['lr_trans']}])
        return (cur_rot, cur_trans, pose_optimizer)

    def get_pose_representation(self):
        if self.cfg['training']['rot_rep'] == 'axis_angle':
            self.matrix_to_tensor = matrix_to_axis_angle
            self.matrix_from_tensor = at_to_transform_matrix
        elif self.cfg['training']['rot_rep'] == 'quat':
            self.matrix_to_tensor = matrix_to_quaternion
            self.matrix_from_tensor = qt_to_transform_matrix
        else:
            raise NotImplementedError

    def get_scene_rays_d(self):
        K = self.dataset.data_dict[self.cfg['name']][self.current_scene]['instances'][0]['intrinsic'].copy()
        rgb = self.dataset.get_rgb(self.dataset.data_dict[self.cfg['name']][self.current_scene]['instances'][0]['rgb_path'])
        K[0, :] *= self.dataset.w / rgb.width
        K[1, :] *= self.dataset.h / rgb.height
        fx, fy, cx, cy = (K[0][0], K[1][1], K[0][2], K[1][2])
        rays_d = self.dataset.get_rays_d(fx, fy, cx, cy, self.dataset.h, self.dataset.w)
        return rays_d

    def validate(self, split='valid'):
        if split == 'valid':
            data_loader = self.valid_loader
        self.model.eval()
        tqdm_loader = tqdm(data_loader, disable=False, dynamic_ncols=True)
        v_loss = 0
        for i, batch in enumerate(tqdm_loader):
            loss = self.forward_test_batch(batch)
            v_loss += loss
        v_loss /= len(data_loader)
        self.writer.add_scalar('loss/validate_loss', v_loss, self.step_epoch * self.cfg['training']['eval_step'] + self.step)
        if v_loss < self.best_loss:
            self.best_loss = v_loss
            print('Best model so far, with a loss of {}'.format(self.best_loss))
            self.save_ckpt_best_loss()

    def save_ckpt_best_loss(self):
        model_state = self.model.state_dict()
        optim_state = self.optimizer.state_dict()
        name = 'best_loss_valid_{}.pkl'.format(self.step_epoch * self.cfg['training']['eval_step'] + self.step)
        checkpoint = {'model': model_state, 'optim': optim_state, 'step': self.step_epoch * self.cfg['training']['eval_step'] + self.step, 'cfg': self.cfg, 'type': self.cfg['type'], 'name': name}
        path = os.path.join(self.cfg['data']['output'], name)
        print('Save a checkpoint {}'.format(name))
        torch.save(checkpoint, path)

    def record_done_scene(self):
        path = os.path.join(self.cfg['data']['output'], 'record_done_scene.txt')
        with open(path, 'a') as f:
            f.write('{} have doen at {}\n'.format(self.current_scene, getCurrentDatetime()))

    def record_valid_pose_error(self, txt_file, angle, dis, list_tuple_id):
        path = os.path.join(self.cfg['data']['output'], txt_file + '.txt')
        with open(path, 'a') as f:
            for i in range(len(angle)):
                f.write('{} {} {} {}\n'.format(angle[i], dis[i], list_tuple_id[i][0], list_tuple_id[i][1]))

    def save_NeRF_ckpt(self, model_NeRF, est_c2w_pose, bound, marching_cubes_bound, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        save_dict = {'pose': est_c2w_pose, 'model': model_NeRF.state_dict(), 'bound': bound, 'marching_cubes_bound': marching_cubes_bound}
        final_save_path = os.path.join(save_path, 'NeRF_ckpt_part{}.pt'.format(self.dataset.part))
        torch.save(save_dict, final_save_path)
        print('Save the checkpoint !!!')
