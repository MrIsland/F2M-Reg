import os, sys
import json
import cv2
import copy
import torch.autograd
from tqdm import tqdm, trange
from torch.utils.tensorboard import SummaryWriter
from BaseEngine import BaseEngine
from Dataset.utils import get_dataset_hybrid
from torch.utils.data import DataLoader
from utils.common import *
from functools import partial
from model.feature_hybrid.correspondence import *
from model.feature_hybrid.alignment import *
from loss import FineMatching, Circle_loss, Circle_loss_2, Cor_loss
from utils.printTime import getCurrentDatetime
torch.autograd.set_detect_anomaly(True)

class Matching_Sim(BaseEngine):

    def __init__(self, cfg):
        super(Matching_Sim, self).__init__(cfg)
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.dataset, neighborhood_limits, collate_fn = get_dataset_hybrid(cfg)
        self.data_loader = DataLoader(self.dataset, batch_size=self.cfg['hybrid_matching']['batch_size'], num_workers=cfg['data']['num_workers'], shuffle=True, collate_fn=partial(collate_fn, config=self.cfg, neighborhood_limits=neighborhood_limits))
        self.path_tsboard = os.path.join(self.cfg['data']['output'], 'tsboard_sim')
        self.create_writer(self.path_tsboard)
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        self.n_views = self.cfg['hybrid_matching']['n_views']
        self.num_corres = self.cfg['hybrid_matching']['num_correspondences']
        self.num_epochs = self.cfg['training']['sim']['num_epochs']
        self.overlap_radius = self.cfg['hybrid_matching']['overlap_radius']
        self.loss_fn = Circle_loss(self.cfg)
        self.loss_fn_2 = Circle_loss_2(self.cfg)
        self.loss_fn_cor_loss = Cor_loss(self.cfg)
        self.ckpt_name = None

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

    def train(self):
        if self.cfg['ckpt']['load_ckpt'] == True:
            self.load_checkpoint()
        for iter in range(0, self.num_epochs):
            print('-------------- iter:  {} --------------'.format(iter))
            self.train_epoch(iter)
            with torch.no_grad():
                self.save_ckpt(iter + 1)
        self.save_ckpt(self.num_epochs)

    def train_epoch(self, iter):
        self.model.train()
        t_loader = tqdm(self.data_loader, disable=False, dynamic_ncols=True)
        dict = self.create_dict()
        for i, batch in enumerate(t_loader):
            self.optimizer.zero_grad()
            loss, flag = self.forward_batch(batch)
            if flag == False:
                continue
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            self.writer.add_scalar('Loss/loss', loss, i + iter * t_loader.__len__())

    def forward_batch(self, batch, valid=False):
        B, _, H, W = batch['rgb_0'].shape
        output = {}
        output['num_corres'] = 0
        output['correct_corres'] = 0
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
        pcs_X, pcs_F = self.model(batch, gt_rgb, K, gt_dep)
        output['pcs_X'] = pcs_X
        output['pcs_F'] = pcs_F
        vps = gt_vps[1:]
        generate_vps = []
        cor_loss = []
        for i in range(1, self.n_views):
            corr_i = get_correspondences(P1=pcs_F[0], P2=pcs_F[i], P1_X=pcs_X[0], P2_X=pcs_X[i], num_corres=256, ratio_test=False)
            Rt_i, cor_loss_i = align(corr_i, pcs_X[0], pcs_X[i], self.cfg['align'])
            generate_vps.append(Rt_i)
            cor_loss.append(cor_loss_i)
            output[f'corres_{i}'] = corr_i
            output[f'vp_{i}'] = Rt_i
        if valid == True:
            for i in range(generate_vps[0].shape[0]):
                rot = generate_vps[0][i][:3, :3].detach().cpu().unsqueeze(0)
                trans = generate_vps[0][i][:3, 3].detach().cpu().unsqueeze(0)
                gt_rot = vps[0][i][:3, :3].detach().cpu().unsqueeze(0)
                gt_trans = vps[0][i][:3, 3].detach().cpu().unsqueeze(0)
                angle, dis = validate_pose(rot, gt_rot, trans, gt_trans)
                print('angle:  {}°,  dis:   {}m'.format(angle.numpy(), dis.numpy()))
            vis_corr_and_transform(output['corres_1'], pcs_X[0], pcs_X[1], torch.cat([vps[0][0], torch.FloatTensor([[0, 0, 0, 1]]).to(vps[0][0])]))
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
                continue
                uid = batch['uid']
                tmp = self.dataset.part * self.dataset.subscene_frames
                tuple_id = (tmp + 20 * (uid[i] + 1), tmp + 20 * uid[i])
                print('corr少于256 tuple_id:  {}'.format(tuple_id))
                continue
            valid_id.append(i)
        if len(valid_id) == 0:
            return (0, False)
        loss = self.loss_fn_2(corr_list, vps, src_pcd_list, tgt_pcd_list, src_feats_list, tgt_feats_list, valid_id)
        loss += self.loss_fn_cor_loss(output, vps[0])
        print('!!!!  loss:  {}'.format(loss))
        return (loss, True)

    def save_ckpt(self, iter):
        model_state = self.model.state_dict()
        optim_state = self.optimizer.state_dict()
        if self.ckpt_name is not None:
            name = self.ckpt_name + '_{}_{}_{:07d}|'.format(self.cfg['name'], self.cfg['type'], iter)
        else:
            name = 'checkpoint_{}_{}_{:07d}.pkl'.format(self.cfg['name'], self.cfg['type'], iter)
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
                print(k)
            else:
                model_dict[k] = old_dict[k]
        self.model.load_state_dict(model_dict)
        self.model.to(self.device)
        self.optimizer.load_state_dict(ckpt['optim'])
        print('load_checkpoint')

    @staticmethod
    def create_dict():
        return {'num_corres': 0, 'correct_corres': 0}
