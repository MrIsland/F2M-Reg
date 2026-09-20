import numpy as np
import torch
from easydict import EasyDict as edict

def pad_poses(p: torch.Tensor) -> torch.Tensor:
    bottom = torch.broadcast_to(torch.tensor([0, 0, 0, 1.0], device=p.device, dtype=p.dtype), p[..., :1, :4].shape)
    return torch.cat((p[..., :3, :4], bottom), dim=-2)

def unpad_poses(p: torch.Tensor) -> torch.Tensor:
    return p[..., :3, :4]

def pose_inverse_4x4(mat: torch.Tensor, use_inverse: bool=False) -> torch.Tensor:
    out_mat = torch.zeros_like(mat)
    if len(out_mat.shape) == 3:
        out_mat[:, 3, 3] = 1
        R, t = (mat[:, :3, :3], mat[:, :3, 3:])
        R_inv = R.inverse() if use_inverse else R.transpose(-1, -2)
        t_inv = (-R_inv @ t)[..., 0]
        pose_inv = torch.cat([R_inv, t_inv[..., None]], dim=-1)
        out_mat[:, :3] = pose_inv
    else:
        out_mat[3, 3] = 1
        R, t = (mat[:3, :3], mat[:3, 3:])
        R_inv = R.inverse() if use_inverse else R.transpose(-1, -2)
        t_inv = (-R_inv @ t)[..., 0]
        pose_inv = torch.cat([R_inv, t_inv[..., None]], dim=-1)
        out_mat[:3] = pose_inv
    return out_mat

class Pose:

    def __call__(self, R=None, t=None):
        assert R is not None or t is not None
        if R is None:
            if not isinstance(t, torch.Tensor):
                t = torch.tensor(t)
            R = torch.eye(3, device=t.device).repeat(*t.shape[:-1], 1, 1)
        elif t is None:
            if not isinstance(R, torch.Tensor):
                R = torch.tensor(R)
            t = torch.zeros(R.shape[:-1], device=R.device)
        else:
            if not isinstance(R, torch.Tensor):
                R = torch.tensor(R)
            if not isinstance(t, torch.Tensor):
                t = torch.tensor(t)
        assert R.shape[:-1] == t.shape and R.shape[-2:] == (3, 3)
        R = R.float()
        t = t.float()
        pose = torch.cat([R, t[..., None]], dim=-1)
        assert pose.shape[-2:] == (3, 4)
        return pose

    def invert(self, pose, use_inverse=False):
        R, t = (pose[..., :3], pose[..., 3:])
        R_inv = R.inverse() if use_inverse else R.transpose(-1, -2)
        t_inv = (-R_inv @ t)[..., 0]
        pose_inv = self(R=R_inv, t=t_inv)
        return pose_inv

    def compose(self, pose_list):
        pose_new = pose_list[0]
        for pose in pose_list[1:]:
            pose_new = self.compose_pair(pose_new, pose)
        return pose_new

    def compose_pair(self, pose_a, pose_b):
        R_a, t_a = (pose_a[..., :3], pose_a[..., 3:])
        R_b, t_b = (pose_b[..., :3], pose_b[..., 3:])
        R_new = R_b @ R_a
        t_new = (R_b @ t_a + t_b)[..., 0]
        pose_new = self(R=R_new, t=t_new)
        return pose_new

class Lie:

    def so3_to_SO3(self, w):
        wx = self.skew_symmetric(w)
        theta = w.norm(dim=-1)[..., None, None]
        I = torch.eye(3, device=w.device, dtype=torch.float32)
        A = self.taylor_A(theta)
        B = self.taylor_B(theta)
        R = I + A * wx + B * wx @ wx
        return R

    def SO3_to_so3(self, R, eps=1e-07):
        trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        theta = ((trace - 1) / 2).clamp(-1 + eps, 1 - eps).acos_()[..., None, None] % np.pi
        lnR = 1 / (2 * self.taylor_A(theta) + 1e-08) * (R - R.transpose(-2, -1))
        w0, w1, w2 = (lnR[..., 2, 1], lnR[..., 0, 2], lnR[..., 1, 0])
        w = torch.stack([w0, w1, w2], dim=-1)
        return w

    def se3_to_SE3(self, wu):
        try:
            wu = torch.cat(wu, dim=0)
        except:
            pass
        w, u = wu.split([3, 3], dim=-1)
        wx = self.skew_symmetric(w)
        theta = w.norm(dim=-1)[..., None, None]
        I = torch.eye(3, device=w.device, dtype=torch.float32)
        A = self.taylor_A(theta)
        B = self.taylor_B(theta)
        C = self.taylor_C(theta)
        R = I + A * wx + B * wx @ wx
        V = I + B * wx + C * wx @ wx
        Rt = torch.cat([R, V @ u[..., None]], dim=-1)
        return Rt

    def SE3_to_se3(self, Rt, eps=1e-08):
        R, t = Rt.split([3, 1], dim=-1)
        w = self.SO3_to_so3(R)
        wx = self.skew_symmetric(w)
        theta = w.norm(dim=-1)[..., None, None]
        I = torch.eye(3, device=w.device, dtype=torch.float32)
        A = self.taylor_A(theta)
        B = self.taylor_B(theta)
        invV = I - 0.5 * wx + (1 - A / (2 * B)) / (theta ** 2 + eps) * wx @ wx
        u = (invV @ t)[..., 0]
        wu = torch.cat([w, u], dim=-1)
        return wu

    def skew_symmetric(self, w):
        w0, w1, w2 = w.unbind(dim=-1)
        O = torch.zeros_like(w0)
        wx = torch.stack([torch.stack([O, -w2, w1], dim=-1), torch.stack([w2, O, -w0], dim=-1), torch.stack([-w1, w0, O], dim=-1)], dim=-2)
        return wx

    def taylor_A(self, x, nth=10):
        ans = torch.zeros_like(x)
        denom = 1.0
        for i in range(nth + 1):
            if i > 0:
                denom *= 2 * i * (2 * i + 1)
            ans = ans + (-1) ** i * x ** (2 * i) / denom
        return ans

    def taylor_B(self, x, nth=10):
        ans = torch.zeros_like(x)
        denom = 1.0
        for i in range(nth + 1):
            denom *= (2 * i + 1) * (2 * i + 2)
            ans = ans + (-1) ** i * x ** (2 * i) / denom
        return ans

    def taylor_C(self, x, nth=10):
        ans = torch.zeros_like(x)
        denom = 1.0
        for i in range(nth + 1):
            denom *= (2 * i + 2) * (2 * i + 3)
            ans = ans + (-1) ** i * x ** (2 * i) / denom
        return ans

class Quaternion:

    def q_to_R(self, q):
        qa, qb, qc, qd = q.unbind(dim=-1)
        R = torch.stack([torch.stack([1 - 2 * (qc ** 2 + qd ** 2), 2 * (qb * qc - qa * qd), 2 * (qa * qc + qb * qd)], dim=-1), torch.stack([2 * (qb * qc + qa * qd), 1 - 2 * (qb ** 2 + qd ** 2), 2 * (qc * qd - qa * qb)], dim=-1), torch.stack([2 * (qb * qd - qa * qc), 2 * (qa * qb + qc * qd), 1 - 2 * (qb ** 2 + qc ** 2)], dim=-1)], dim=-2)
        return R

    def R_to_q(self, R, eps=1e-08):
        row0, row1, row2 = R.unbind(dim=-2)
        R00, R01, R02 = row0.unbind(dim=-1)
        R10, R11, R12 = row1.unbind(dim=-1)
        R20, R21, R22 = row2.unbind(dim=-1)
        t = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        r = (1 + t + eps).sqrt()
        qa = 0.5 * r
        qb = (R21 - R12).sign() * 0.5 * (1 + R00 - R11 - R22 + eps).sqrt()
        qc = (R02 - R20).sign() * 0.5 * (1 - R00 + R11 - R22 + eps).sqrt()
        qd = (R10 - R01).sign() * 0.5 * (1 - R00 - R11 + R22 + eps).sqrt()
        q = torch.stack([qa, qb, qc, qd], dim=-1)
        for i, qi in enumerate(q):
            if torch.isnan(qi).any():
                K = torch.stack([torch.stack([R00 - R11 - R22, R10 + R01, R20 + R02, R12 - R21], dim=-1), torch.stack([R10 + R01, R11 - R00 - R22, R21 + R12, R20 - R02], dim=-1), torch.stack([R20 + R02, R21 + R12, R22 - R00 - R11, R01 - R10], dim=-1), torch.stack([R12 - R21, R20 - R02, R01 - R10, R00 + R11 + R22], dim=-1)], dim=-2) / 3.0
                K = K[i]
                eigval, eigvec = torch.linalg.eigh(K)
                V = eigvec[:, eigval.argmax()]
                q[i] = torch.stack([V[3], V[0], V[1], V[2]])
        return q

    def invert(self, q):
        qa, qb, qc, qd = q.unbind(dim=-1)
        norm = q.norm(dim=-1, keepdim=True)
        q_inv = torch.stack([qa, -qb, -qc, -qd], dim=-1) / norm ** 2
        return q_inv

    def product(self, q1, q2):
        q1a, q1b, q1c, q1d = q1.unbind(dim=-1)
        q2a, q2b, q2c, q2d = q2.unbind(dim=-1)
        hamil_prod = torch.stack([q1a * q2a - q1b * q2b - q1c * q2c - q1d * q2d, q1a * q2b + q1b * q2a + q1c * q2d - q1d * q2c, q1a * q2c - q1b * q2d + q1c * q2a + q1d * q2b, q1a * q2d + q1b * q2c - q1c * q2b + q1d * q2a], dim=-1)
        return hamil_prod
pose = Pose()
lie = Lie()
quaternion = Quaternion()

def to_hom(X):
    X_hom = torch.cat([X, torch.ones_like(X[..., :1])], dim=-1)
    return X_hom

def world2cam(X, pose):
    X_hom = to_hom(X)
    return X_hom @ pose.transpose(-1, -2)

def cam2img(X, cam_intr):
    return X @ cam_intr.transpose(-1, -2)

def img2cam(X, cam_intr):
    return X @ cam_intr.inverse().transpose(-1, -2)

def cam2world(X, pose):
    X_hom = to_hom(X)
    pose_inv = Pose().invert(pose)
    return X_hom @ pose_inv.transpose(-1, -2)

def angle_to_rotation_matrix(a, axis):
    roll = dict(X=1, Y=2, Z=0)[axis]
    O = torch.zeros_like(a)
    I = torch.ones_like(a)
    M = torch.stack([torch.stack([a.cos(), -a.sin(), O], dim=-1), torch.stack([a.sin(), a.cos(), O], dim=-1), torch.stack([O, O, I], dim=-1)], dim=-2)
    M = M.roll((roll, roll), dims=(-2, -1))
    return M

def get_center_and_ray(opt, pose, intr=None, ray_idx=None):
    if ray_idx is None:
        with torch.no_grad():
            y_range = torch.arange(opt['h'], dtype=torch.float32, device=opt['device']).add_(0.5)
            x_range = torch.arange(opt['w'], dtype=torch.float32, device=opt['device']).add_(0.5)
            Y, X = torch.meshgrid(y_range, x_range)
            xy_grid = torch.stack([X, Y], dim=-1).view(-1, 2)
    else:
        with torch.no_grad():
            xy_grid = torch.stack([ray_idx % opt.W, ray_idx // opt.W], dim=-1).float().add_(0.5)
    batch_size = len(pose)
    xy_grid = xy_grid.repeat(batch_size, 1, 1)
    grid_3D = img2cam(to_hom(xy_grid), intr)
    center_3D = torch.zeros_like(grid_3D)
    grid_3D = cam2world(grid_3D, pose)
    center_3D = cam2world(center_3D, pose)
    ray = grid_3D - center_3D
    return (center_3D, ray)

def get_center_and_ray_by_2d(points, intr, pose, mode='center'):
    if mode == 'center':
        points = points + 0.5
    grid_3D = img2cam(to_hom(points), intr)
    center_3D = torch.zeros_like(grid_3D)
    grid_3D = cam2world(grid_3D, pose)
    center_3D = cam2world(center_3D, pose)
    ray = grid_3D - center_3D
    return (center_3D, ray)

def get_3D_points_from_depth(opt, center, ray, depth, multi_samples=False):
    if multi_samples:
        center, ray = (center[:, :, None], ray[:, :, None])
    points_3D = center + ray * depth
    return points_3D

def convert_NDC(opt, center, ray, intr, near=1):
    center = center + (near - center[..., 2:]) / ray[..., 2:] * ray
    cx, cy, cz = center.unbind(dim=-1)
    rx, ry, rz = ray.unbind(dim=-1)
    scale_x = intr[:, 0, 0] / intr[:, 0, 2]
    scale_y = intr[:, 1, 1] / intr[:, 1, 2]
    cnx = scale_x[:, None] * (cx / cz)
    cny = scale_y[:, None] * (cy / cz)
    cnz = 1 - 2 * near / cz
    rnx = scale_x[:, None] * (rx / rz - cx / cz)
    rny = scale_y[:, None] * (ry / rz - cy / cz)
    rnz = 2 * near / cz
    center_ndc = torch.stack([cnx, cny, cnz], dim=-1)
    ray_ndc = torch.stack([rnx, rny, rnz], dim=-1)
    return (center_ndc, ray_ndc)

def rotation_distance(R1, R2, eps=1e-07):
    R_diff = R1 @ R2.transpose(-2, -1)
    trace = R_diff[..., 0, 0] + R_diff[..., 1, 1] + R_diff[..., 2, 2]
    angle = ((trace - 1) / 2).clamp(-1 + eps, 1 - eps).acos_()
    return angle

def procrustes_analysis(X0, X1):
    t0 = X0.mean(dim=0, keepdim=True)
    t1 = X1.mean(dim=0, keepdim=True)
    X0c = X0 - t0
    X1c = X1 - t1
    s0 = (X0c ** 2).sum(dim=-1).mean().sqrt()
    s1 = (X1c ** 2).sum(dim=-1).mean().sqrt()
    X0cs = X0c / s0
    X1cs = X1c / s1
    U, S, V = (X0cs.t() @ X1cs).double().svd(some=True)
    R = (U @ V.t()).float()
    if R.det() < 0:
        R[2] *= -1
    sim3 = edict(t0=t0[0], t1=t1[0], s0=s0, s1=s1, R=R)
    return sim3

def get_novel_view_poses(opt, pose_anchor, N=60, scale=1):
    theta = torch.arange(N) / N * 2 * np.pi
    R_x = angle_to_rotation_matrix((theta.sin() * 0.05).asin(), 'X')
    R_y = angle_to_rotation_matrix((theta.cos() * 0.05).asin(), 'Y')
    pose_rot = pose(R=R_y @ R_x)
    pose_shift = pose(t=[0, 0, -4 * scale])
    pose_shift2 = pose(t=[0, 0, 3.8 * scale])
    pose_oscil = pose.compose([pose_shift, pose_rot, pose_shift2])
    pose_novel = pose.compose([pose_oscil, pose_anchor.cpu()[None]])
    return pose_novel
