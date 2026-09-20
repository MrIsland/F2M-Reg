import torch

def iterative_custom_refinement(point_P, point_Q, init_trans, align_method, base_weights, max_iters=20, inlier_threshold=0.05):
    device = point_P.device
    N = point_P.shape[0]
    current_trans = init_trans.clone()
    ones = torch.ones((N, 1), device=device)
    P_homo = torch.cat([point_P, ones], dim=1)
    if base_weights is None:
        base_weights = torch.ones(N, device=device)
    for i in range(max_iters):
        P_curr = (P_homo @ current_trans.T)[:, :3]
        residuals = torch.norm(P_curr - point_Q, dim=1)
        geo_mask = residuals < inlier_threshold
        iter_weights = base_weights * geo_mask.float()
        valid_count = (iter_weights > 1e-06).sum()
        if valid_count < 3:
            break
        try:
            new_trans = align_method(point_P.unsqueeze(0), point_Q.unsqueeze(0), iter_weights.unsqueeze(0))
            new_trans = new_trans.squeeze(0)
        except Exception as e:
            print(f'Solver failed at iter {i}: {e}')
            break
        diff = torch.norm(new_trans - current_trans)
        current_trans = new_trans
    return current_trans
