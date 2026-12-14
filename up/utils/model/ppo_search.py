"""Task-independent bounded search policy adapted from Tao et al., NeurIPS 2021.

Reference: fundamentalvision/Parameterized-AP-Loss, tools/search.py (Apache-2.0).
One action is a vector in [0, 1]; each trial returns one scalar reward.
"""

import math

import torch
from torch.distributions import Normal

from up.utils.general.registry_factory import SEARCH_POLICY_REGISTRY


@SEARCH_POLICY_REGISTRY.register("truncated_ppo2")
class TruncatedPPO2:
    def __init__(self, mean, rounds=40, samples=8, sigma=0.2, clip=0.1, lr=0.01):
        mean = torch.as_tensor(mean, dtype=torch.float32)
        if mean.ndim != 1 or not mean.numel() or not ((mean > 0) & (mean < 1)).all():
            raise ValueError("Expected initial means strictly inside (0, 1)")
        if rounds < 1 or samples < 2 or not 0 < clip < 1 or sigma <= 0:
            raise ValueError("Invalid search schedule")
        self.logits = torch.logit(mean).detach().requires_grad_()
        self.rounds, self.samples = rounds, samples
        self.sigma, self.clip, self.lr = sigma, clip, lr
        self.normal = Normal(torch.zeros_like(mean), torch.ones_like(mean))

    def _bounds(self, sigma):
        mu = self.logits.sigmoid()
        return self.normal.cdf(-mu / sigma), self.normal.cdf((1 - mu) / sigma)

    @torch.no_grad()
    def sample(self):
        lo, hi = self._bounds(self.sigma)
        u = torch.rand(self.samples, lo.numel(), device=lo.device)
        eps = torch.finfo(lo.dtype).eps
        v = (2 * (lo + u * (hi - lo)) - 1).clamp(-1 + eps, 1 - eps)
        return (
            self.logits.sigmoid() + math.sqrt(2) * torch.erfinv(v) * self.sigma
        ).clamp(0, 1)

    def _log_prob(self, actions, sigma):
        lo, hi = self._bounds(sigma)
        z = (actions - self.logits.sigmoid()) / sigma
        return self.normal.log_prob(z) - sigma.log() - (hi - lo).log()

    def update(self, actions, rewards, round_index):
        if not 0 <= round_index < self.rounds:
            raise ValueError("Round outside search schedule")
        if (
            actions.shape != (self.samples, self.logits.numel())
            or not ((actions >= 0) & (actions <= 1)).all()
        ):
            raise ValueError("Expected bounded actions, one per trial")
        rewards = torch.as_tensor(
            rewards, device=actions.device, dtype=actions.dtype
        ).detach()
        if rewards.shape != (self.samples,) or not torch.isfinite(rewards).all():
            raise ValueError("Expected one finite reward per trial")
        advantages = rewards - rewards.mean()
        old = torch.full_like(self.logits, self.sigma)
        remaining = self.rounds - round_index
        sigma = old * (remaining - 1) / remaining if remaining > 1 else old
        actions = actions.detach()
        reference = self._log_prob(actions, old).detach()
        optimizer = torch.optim.Adam([self.logits], lr=self.lr)
        for i in range(100):
            optimizer.param_groups[0]["lr"] = self.lr * (
                i / 30 if i <= 30 else (100 - i) / 70
            )
            delta = self._log_prob(actions, sigma) - reference
            # The reference clips per coordinate, before forming the joint ratio.
            clipped = delta.clamp(math.log(1 - self.clip), math.log(1 + self.clip))
            loss = -torch.minimum(
                delta.sum(-1).exp() * advantages, clipped.sum(-1).exp() * advantages
            ).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO objective")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.sigma = sigma[0].item()
