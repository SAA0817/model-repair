"""Linear heads and matched sparse/dense repair, operating only on supplied data."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class Head:
    weight: torch.Tensor
    bias: torch.Tensor

    def logits(self, x):
        return x @ self.weight.T + self.bias


def fit_head(x, y, seed=0, steps=500, lr=0.02, weight_decay=0.01):
    torch.manual_seed(seed)
    head = torch.nn.Linear(x.shape[1], int(y.max())+1)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(x), y)
        loss.backward()
        optimizer.step()
    return Head(head.weight.detach().clone(), head.bias.detach().clone())


def objective(delta, base, xf, yf, ef, xr, mode='pooled', preservation=1., magnitude=0.01):
    old = base.logits(xf).detach()
    new = old + xf @ delta.T
    changes = F.cross_entropy(new, yf, reduction='none')-F.cross_entropy(old, yf, reduction='none')
    if mode == 'pooled':
        target = changes.mean()
    elif mode == 'consistent':
        target = torch.stack([changes[ef == e].mean() for e in torch.unique(ef)]).max()
    else:
        raise ValueError(f'Unknown mode {mode}')
    ref_old = base.logits(xr).detach()
    ref_new = ref_old + xr @ delta.T
    if len(xr) == 0:
        raise ValueError('Reference set cannot be empty')
    kl = F.kl_div(F.log_softmax(ref_new, dim=1), F.softmax(ref_old, dim=1), reduction='batchmean')
    return target + preservation*kl + magnitude*delta.square().sum()


def repair(base, xf, yf, ef, xr, mode='pooled', k=4, preservation=1., magnitude=0.01,
           steps=150, lr=0.02, selection='gradient', seed=0):
    """Forward greedy selection by objective-gradient column norm; fixed bias.

    k=None updates every column. This is a gradient-greedy approximation, not
    exhaustive candidate refitting. All methods share the same optimizer.
    """
    if not len(xf):
        raise ValueError('Feedback cannot be empty')
    width = base.weight.shape[1]
    if k is not None and not 1 <= k <= width:
        raise ValueError('Invalid sparsity')
    if k is not None and steps < k:
        raise ValueError('Need at least one optimization step per selected column')
    delta = torch.zeros_like(base.weight)
    chosen, history = [], []
    rng = np.random.default_rng(seed)
    rounds = 1 if k is None else k
    for round_index in range(rounds):
        if k is None:
            chosen = list(range(width))
        else:
            candidate = delta.clone().requires_grad_(True)
            score_loss = objective(candidate, base, xf, yf, ef, xr, mode, preservation, magnitude)
            grad = torch.autograd.grad(score_loss, candidate)[0]
            remaining = [j for j in range(width) if j not in chosen]
            if selection == 'gradient':
                selected = max(remaining, key=lambda j: float(grad[:, j].square().sum()))
            elif selection == 'random':
                selected = int(rng.choice(remaining))
            else:
                raise ValueError('Unknown selection')
            chosen.append(selected)
        values = delta[:, chosen].clone().requires_grad_(True)
        optimizer = torch.optim.Adam([values], lr=lr)
        # Match total gradient steps between sparse and dense versions.
        nsteps = steps if k is None else steps//k + int(round_index < steps % k)
        for _ in range(nsteps):
            optimizer.zero_grad()
            expanded = torch.zeros_like(delta).index_copy(1, torch.tensor(chosen), values)
            loss = objective(expanded, base, xf, yf, ef, xr, mode, preservation, magnitude)
            loss.backward()
            optimizer.step()
        delta = torch.zeros_like(delta).index_copy(1, torch.tensor(chosen), values.detach())
        history.append({'columns': chosen.copy(), 'objective': float(objective(
            delta, base, xf, yf, ef, xr, mode, preservation, magnitude))})
    return Head(base.weight+delta, base.bias.clone()), {'columns': chosen, 'history': history,
                                                      'delta_norm': float(delta.norm())}


def metrics(base, edited, x, y, groups):
    if len(x) == 0:
        return {'n': 0, 'accuracy': None, 'gain_pp': None, 'break_rate': None,
                'macro_gain_pp': None, 'worst_group_accuracy': None}
    with torch.no_grad():
        old = base.logits(x).argmax(1) == y
        new = edited.logits(x).argmax(1) == y
    per_group = {str(g): {'n': int((groups == g).sum()),
                         'before': float(old[groups == g].float().mean()),
                         'after': float(new[groups == g].float().mean())}
                 for g in torch.unique(groups).tolist()}
    return {'n': len(x), 'accuracy': float(new.float().mean()),
            'gain_pp': float((new.float()-old.float()).mean())*100,
            'break_rate': float((old & ~new).sum()/old.sum()) if old.any() else None,
            'macro_gain_pp': float(np.mean([v['after']-v['before'] for v in per_group.values()]))*100,
            'worst_group_accuracy': min(v['after'] for v in per_group.values()), 'groups': per_group}


def sample_feedback(predictions, labels, environments, pool_mask, selected, budget, seed):
    """Balanced environment/class error feedback. No replacement or silent budget reduction."""
    if budget % (2*len(selected)):
        raise ValueError('Budget must divide evenly across environments and two classes')
    rng = np.random.default_rng(seed)
    per_cell = budget//(2*len(selected))
    sampled = []
    for e in selected:
        for y in [0, 1]:
            candidates = np.flatnonzero(pool_mask & (environments == e) & (labels == y) & (predictions != labels))
            if len(candidates) < per_cell:
                raise ValueError(f'{e}, class {y}: need {per_cell} errors, have {len(candidates)}')
            sampled.extend(rng.choice(candidates, size=per_cell, replace=False).tolist())
    return np.array(sampled)
