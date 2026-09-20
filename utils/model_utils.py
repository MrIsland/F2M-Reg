import torch
import torch.nn.functional as F
from model.feature_hybrid.feature_hybrid import PCReg_KPURes18_MSF
from math import exp, log, floor

def mse2psnr(x):
    return -10.0 * torch.log(x) / torch.log(torch.Tensor([10.0])).to(x)

def sample_pdf(bins, weights, N_importance, det=False, eps=1e-05):
    device = weights.device
    weights = weights + 1e-05
    pdf = weights / torch.sum(weights, -1, keepdim=True)
    cdf = torch.cumsum(pdf, -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1], device=device), cdf], -1)
    if det:
        u = torch.linspace(0.0 + 0.5 / N_importance, 1.0 - 0.5 / N_importance, steps=N_importance, device=device)
        u = u.expand(list(cdf.shape[:-1]) + [N_importance])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [N_importance], device=device)
    u = u.contiguous()
    inds = torch.searchsorted(cdf, u, right=True)
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], -1)
    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-05, torch.ones_like(denom, device=device), denom)
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
    return samples

def batchify(fn, chunk=1024 * 64):
    if chunk is None:
        return fn

    def ret(inputs, inputs_dir=None):
        if inputs_dir is not None:
            return torch.cat([fn(inputs[i:i + chunk], inputs_dir[i:i + chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
        return torch.cat([fn(inputs[i:i + chunk]) for i in range(0, inputs.shape[0], chunk)], 0)
    return ret

def get_masks(z_vals, target_d, truncation):
    front_mask = torch.where(z_vals < target_d - truncation, torch.ones_like(z_vals), torch.zeros_like(z_vals))
    back_mask = torch.where(z_vals > target_d + truncation, torch.ones_like(z_vals), torch.zeros_like(z_vals))
    depth_mask = torch.where(target_d > 0.0, torch.ones_like(target_d), torch.zeros_like(target_d))
    sdf_mask = (1.0 - front_mask) * (1.0 - back_mask) * depth_mask
    num_fs_samples = torch.count_nonzero(front_mask)
    num_sdf_samples = torch.count_nonzero(sdf_mask)
    num_samples = num_sdf_samples + num_fs_samples
    fs_weight = 1.0 - num_fs_samples / num_samples
    sdf_weight = 1.0 - num_sdf_samples / num_samples
    return (front_mask, sdf_mask, fs_weight, sdf_weight)

def compute_loss(prediction, target, loss_type='l2'):
    if loss_type == 'l2':
        return F.mse_loss(prediction, target)
    elif loss_type == 'l1':
        return F.l1_loss(prediction, target)
    raise Exception('Unsupported loss type')

def compute_loss_topk(prediction, target, K=0.3, loss_type='l2'):
    if loss_type == 'l2':
        loss_map = F.mse_loss(prediction, target, reduction='none')
    elif loss_type == 'l1':
        loss_map = F.l1_loss(prediction, target, reduction='none')
    else:
        raise Exception('Unsupported loss type')
    Bs, N_samples = loss_map.shape
    topk_num = int(N_samples * K)
    if topk_num == 0:
        topk_num = 1
    loss_topk, _ = torch.topk(loss_map, topk_num, dim=1, largest=True)
    loss = loss_topk.mean()
    return loss

def get_sdf_loss(z_vals, target_d, predicted_sdf, truncation, loss_type=None, grad=None):
    front_mask, sdf_mask, fs_weight, sdf_weight = get_masks(z_vals, target_d, truncation)
    fs_loss = compute_loss(predicted_sdf * front_mask, torch.ones_like(predicted_sdf) * front_mask, loss_type) * fs_weight
    sdf_loss = compute_loss((z_vals + predicted_sdf * truncation) * sdf_mask, target_d * sdf_mask, loss_type) * sdf_weight
    if grad is not None:
        eikonal_loss = ((grad.norm(2, dim=-1) - 1) ** 2 * sdf_mask / sdf_mask.sum()).sum()
        return (fs_loss, sdf_loss, eikonal_loss)
    return (fs_loss, sdf_loss)

def coordinates(voxel_dim, device: torch.device, flatten=True):
    if type(voxel_dim) is int:
        nx = ny = nz = voxel_dim
    else:
        nx, ny, nz = (voxel_dim[0], voxel_dim[1], voxel_dim[2])
    x = torch.arange(0, nx, dtype=torch.long, device=device)
    y = torch.arange(0, ny, dtype=torch.long, device=device)
    z = torch.arange(0, nz, dtype=torch.long, device=device)
    x, y, z = torch.meshgrid(x, y, z, indexing='ij')
    if not flatten:
        return torch.stack([x, y, z], dim=-1)
    return torch.stack((x.flatten(), y.flatten(), z.flatten()))

def build_model(cfg):
    name = cfg['hybrid_feature_network']['model']
    if name != 'PCReg_KPURes18_MSF':
        raise ValueError('Unsupported release model: ' + name)
    return PCReg_KPURes18_MSF(cfg)
