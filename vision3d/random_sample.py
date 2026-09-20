from typing import Optional, Union
import numpy as np
import torch
from torch import Tensor

def random_sample_from_scores(scores: Tensor, size: int, replace: bool=False) -> Tensor:
    if scores.shape[0] > size or replace:
        probs = scores / scores.sum()
        probs = probs.detach().cpu().numpy()
        sel_indices = np.random.choice(scores.shape[0], size=size, p=probs, replace=replace)
        sel_indices = torch.from_numpy(sel_indices).to(scores.device)
    else:
        sel_indices = torch.arange(scores.shape[0], device=scores.device)
    return sel_indices

def random_choice(a: Union[Tensor, int], size: int=None, replace: bool=True, p: Optional[Tensor]=None) -> Tensor:
    assert isinstance(a, (Tensor, int)), "'a' must be a 1-D tensor or int."
    device = a.device if isinstance(a, Tensor) else p.device if p is not None else torch.device('cpu')
    if p is not None:
        assert isinstance(p, Tensor) and p.dim() == 1, "'p' must be a 1-D tensor or None."
        p = p.detach().cpu().numpy()
    if isinstance(a, Tensor):
        assert a.dim() == 1, "'a' must be a 1-D tensor or int."
        sel_indices = np.random.choice(a.shape[0], size=size, replace=replace, p=p)
        sel_indices = torch.from_numpy(sel_indices).to(device)
        return a[sel_indices]
    else:
        if p is not None:
            assert a == p.shape[0], f"'a' must be equal to the length of 'p' ({a} vs {p.shape[0]})."
        sel_indices = np.random.choice(a, size=size, replace=replace, p=p)
        sel_indices = torch.from_numpy(sel_indices).to(device)
        return sel_indices
