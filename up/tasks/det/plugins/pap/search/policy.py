"""PPO over a truncated-normal policy, matching the PAP search parameterization."""

import math

import torch

from .codec import THETA_DIMS


def default_policy_parameters():
    curve_mu = [0.2, 0.2, 0.25, 0.25, 1 / 3, 1 / 3, 0.5, 0.5]
    return curve_mu * 10 + [0.5, 0.5]


def _cdf(value):
    return 0.5 * (1.0 + torch.erf(value / math.sqrt(2.0)))


def truncated_normal_log_prob(value, mean, sigma):
    alpha = -mean / sigma
    beta = (1.0 - mean) / sigma
    normalizer = (_cdf(beta) - _cdf(alpha)).clamp_min(torch.finfo(mean.dtype).tiny)
    standardized = (value - mean) / sigma
    return (
        -0.5 * standardized.square()
        - 0.5 * math.log(2.0 * math.pi)
        - sigma.log()
        - normalizer.log()
    )


class TruncatedNormalPolicy:
    def __init__(self, mean=None, sigma=None):
        if mean is None:
            mean = default_policy_parameters()
        if sigma is None:
            sigma = [0.2] * THETA_DIMS
        if len(mean) != THETA_DIMS or len(sigma) != THETA_DIMS:
            raise ValueError(f"PAP policy needs {THETA_DIMS} means and scales")
        mean = torch.tensor(mean, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
        sigma = torch.tensor(sigma, dtype=torch.float32)
        if not torch.isfinite(mean).all() or not torch.isfinite(sigma).all():
            raise ValueError("PAP policy parameters must be finite")
        if (sigma <= 0).any():
            raise ValueError("PAP policy standard deviations must be positive")
        self.mu_logits = torch.nn.Parameter(torch.logit(mean))
        self.sigma = sigma

    @property
    def mean(self):
        return self.mu_logits.sigmoid()

    def sample(self, count):
        mean = self.mean.detach()
        alpha = _cdf(-mean / self.sigma)
        beta = _cdf((1.0 - mean) / self.sigma)
        probability = alpha + torch.rand(count, THETA_DIMS) * (beta - alpha)
        eps = torch.finfo(probability.dtype).eps
        normal_sample = math.sqrt(2.0) * torch.erfinv(
            (2.0 * probability - 1.0).clamp(-1.0 + eps, 1.0 - eps)
        )
        return (mean + self.sigma * normal_sample).clamp(0.0, 1.0)

    def update(self, samples, rewards, sigma, *, lr=0.01, clip_eps=0.1, steps=100):
        if samples.ndim != 2 or samples.shape[1] != THETA_DIMS:
            raise ValueError(f"PPO samples must have shape [N, {THETA_DIMS}]")
        rewards = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
        if len(rewards) != len(samples):
            raise ValueError("Each PAP candidate must have one reward")
        if steps < 1 or clip_eps <= 0 or clip_eps >= 1:
            raise ValueError("Invalid PPO update settings")
        old_mean = self.mean.detach()
        old_sigma = self.sigma.clone()
        new_sigma = torch.as_tensor(sigma, dtype=torch.float32)
        if new_sigma.shape != old_sigma.shape or (new_sigma <= 0).any():
            raise ValueError("PPO update sigma has an invalid shape or value")
        old_log_prob = truncated_normal_log_prob(samples, old_mean, old_sigma).detach()
        advantage = rewards - rewards.mean()
        optimizer = torch.optim.Adam([self.mu_logits], lr=lr)
        low, high = math.log1p(-clip_eps), math.log1p(clip_eps)
        final_loss = None
        for step in range(steps):
            if step <= 30:
                multiplier = step / 30.0
            else:
                multiplier = 1.0 - (step - 30.0) / max(1, steps - 30.0)
            optimizer.param_groups[0]["lr"] = lr * multiplier
            log_prob = truncated_normal_log_prob(samples, self.mean, new_sigma)
            log_ratio = log_prob - old_log_prob
            ratio = log_ratio.sum(dim=-1).exp()
            clipped_ratio = log_ratio.clamp(low, high).sum(dim=-1).exp()
            objective = torch.minimum(ratio * advantage, clipped_ratio * advantage)
            loss = -objective.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
        self.sigma = new_sigma.clone()
        return {"policy_loss": final_loss, "mean_reward": float(rewards.mean())}

    def state_dict(self):
        return {
            "mu_logits": self.mu_logits.detach().clone(),
            "sigma": self.sigma.clone(),
        }

    def load_state_dict(self, state):
        mean_logits = state["mu_logits"].detach().float().reshape(-1)
        sigma = state["sigma"].detach().float().reshape(-1)
        if mean_logits.numel() != THETA_DIMS or sigma.numel() != THETA_DIMS:
            raise ValueError("Saved PAP policy has an invalid dimension")
        with torch.no_grad():
            self.mu_logits.copy_(mean_logits)
        self.sigma = sigma
