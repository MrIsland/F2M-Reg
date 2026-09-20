import pytorch3d
import torch
from pytorch3d.renderer import compositing as compositing
from pytorch3d.renderer.points import rasterize_points
from torch import nn as nn

@torch.jit.script
def linear_alpha(dist_xy, radius: float):
    dists2 = dist_xy.permute(0, 3, 1, 2)
    dists_norm = dists2 / (radius * radius)
    alpha = 1 - dists_norm
    return alpha

@torch.jit.script
def exponential_alpha(dist_xy, radius: float):
    dists2 = dist_xy.permute(0, 3, 1, 2)
    dists_norm = dists2 / (radius * radius)
    dists_norm = dists_norm.clamp(min=0.0)
    alpha = torch.exp(-1 * dists_norm)
    return alpha

class PointsRenderer(nn.Module):

    def __init__(self, render_cfg):
        super().__init__()
        self.S = render_cfg['render_size']
        self.K = render_cfg['points_per_pixel']
        radius = render_cfg['radius']
        self.r = 2 * radius / float(render_cfg['render_size'])
        if render_cfg['weight_calculation'] == 'linear':
            self.calculate_weights = linear_alpha
        elif render_cfg['weight_calculation'] == 'exponential':
            self.calculate_weights = exponential_alpha
        else:
            raise ValueError()
        if render_cfg['compositor'] == 'alpha':
            self.compositor = compositing.alpha_composite
        elif render_cfg['compositor'] == 'weighted_sum':
            self.compositor = compositing.weighted_sum
        elif render_cfg['compositor'] == 'norm_weighted_sum':
            self.compositor = compositing.norm_weighted_sum
        else:
            raise ValueError()

    def forward(self, points, features) -> torch.Tensor:
        pointcloud = pytorch3d.structures.Pointclouds(points, features=features)
        idx, zbuf, dist_xy = rasterize_points(pointcloud, self.S, self.r, self.K)
        valid_pts = (idx >= 0).float()
        valid_ray = valid_pts[:, :, :, 0]
        weights = self.calculate_weights(dist_xy, self.r)
        weights = weights.clamp(min=0.0, max=0.99)
        idx = idx.long().permute(0, 3, 1, 2).contiguous()
        feats = pointcloud.features_packed().permute(1, 0)
        feats = self.compositor(idx, weights, feats)
        w_normed = weights * (idx >= 0).float()
        w_normed = w_normed / w_normed.sum(dim=1, keepdim=True).clamp(min=1e-09)
        z_weighted = zbuf.permute(0, 3, 1, 2).contiguous() * w_normed.contiguous()
        z_weighted = z_weighted.sum(dim=1, keepdim=True)
        return {'raster_output': {'idx': idx, 'zbuf': zbuf, 'dist_xy': dist_xy, 'alphas': weights, 'points': points, 'feats': features}, 'feats': feats, 'depth': z_weighted, 'mask': valid_ray, 'valid_rays': valid_ray.mean(dim=(1, 2)), 'valid_pts': valid_pts.mean(dim=(1, 2, 3))}
