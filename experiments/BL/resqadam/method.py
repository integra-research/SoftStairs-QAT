"""ResQAdam, Eqs. 2–7 and Appendix A. Dense momentum, compact Adam states."""
import math

import torch


def transport(m, v, left, right, c1, c2):
    mean = m / c1
    variance = v / c2 - mean.square()
    new = left @ mean @ right
    second = left.square() @ variance @ right.square() + new.square()
    return new * c1, second.clamp_min_(0) * c2


class ResQAdam(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, rank, refresh, weight_decay=0.):
        super().__init__(params, dict(lr=lr, betas=betas, rank=rank,
                                     refresh=refresh, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for w in group["params"]:
                if w.grad is not None:
                    self.update(w, self.state[w], **{k:v for k,v in group.items() if k != "params"})

    @staticmethod
    def update(w, s, lr, betas, rank, refresh, weight_decay):
        b1, b2 = betas
        t = s["step"] = s.get("step", 0) + 1
        r = min(rank, *w.shape)
        g = w.grad.float()
        if t == 1:
            s["M"] = torch.zeros_like(g, dtype=torch.bfloat16)
            s["m"] = g.new_zeros(r, r)
            s["v"] = g.new_zeros(r, r)
        M = s["M"].lerp_(g.bfloat16(), 1-b1).float()
        if t == 1 or t % refresh == 0:
            # Compact copies prevent sliced factors retaining full SVD storage.
            u, _, vh = torch.linalg.svd(M, full_matrices=False)
            U, V = u[:, :r].clone(), vh[:r].T.clone()
            del u, vh
            if t > 1:
                s["m"], s["v"] = transport(s["m"], s["v"], U.T @ s["U"], s["V"].T @ V,
                                             1-b1**(t-1), 1-b2**(t-1))
            s["U"], s["V"] = U, V
        U, V = s["U"], s["V"]
        grad = U.T @ g @ V
        m = s["m"].lerp_(grad, 1-b1)
        v = s["v"].mul_(b2).addcmul_(grad, grad, value=1-b2)
        a = (m / (1-b1**t)) / ((v / (1-b2**t)).sqrt() + 1e-8)
        principal = (U @ a @ V.T) * (math.sqrt(w.numel()) / r)
        projected = U.T @ M @ V
        residual = M - U @ projected @ V.T
        sign = residual.sign()
        delta = principal * projected.norm() + sign * (
            residual.norm() * principal.norm() / (sign.norm() + 1e-8))
        w.mul_(1-lr*weight_decay).add_(delta / (M.norm()+1e-8), alpha=-lr)
