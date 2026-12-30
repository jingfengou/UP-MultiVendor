"""PPO over independent truncated-normal coordinates in the unit hypercube."""

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import torch

from up.runtime.backend import RuntimeBackend

from .trials import Trials, output_path, write_json, write_recipe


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


def _load_uniforms(path, rounds, samples, dim):
    # Hash the bytes we actually sample from, independently of mount paths.
    data = bytearray(Path(path).read_bytes())
    if len(data) != rounds * samples * dim * 4:
        raise ValueError(
            "Expected one float32 uniform per round, sample and coordinate"
        )
    draws = torch.frombuffer(data, dtype=torch.float32).reshape(rounds, samples, dim)
    if not ((draws >= 0) & (draws < 1)).all():
        raise ValueError("Policy uniforms must be in [0, 1)")
    return draws, hashlib.sha256(data).hexdigest()


class TruncatedNormalPolicy:
    def __init__(self, mean, sigma, *, device="cpu"):
        self.dim = len(mean)
        mean = torch.as_tensor(mean, dtype=torch.float32)
        sigma = torch.as_tensor(sigma, dtype=torch.float32)
        if not self.dim or mean.ndim != 1 or sigma.shape != mean.shape:
            raise ValueError("Policy means and scales must be equal-length vectors")
        if not torch.isfinite(mean).all() or not torch.isfinite(sigma).all():
            raise ValueError("Policy parameters must be finite")
        if (sigma <= 0).any():
            raise ValueError("Policy standard deviations must be positive")
        self.mu_logits = torch.nn.Parameter(torch.logit(mean.to(device), eps=1e-6))
        self.sigma = sigma.to(device)

    @property
    def mean(self):
        return self.mu_logits.sigmoid()

    def sample(self, count, uniforms=None):
        mean = self.mean.detach()
        alpha = _cdf(-mean / self.sigma)
        beta = _cdf((1.0 - mean) / self.sigma)
        if uniforms is None:
            uniforms = torch.rand(count, self.dim, device=mean.device)
        elif uniforms.shape != (count, self.dim):
            raise ValueError("Invalid shape for policy uniforms")
        probability = alpha + uniforms.to(mean) * (beta - alpha)
        eps = torch.finfo(probability.dtype).eps
        normal_sample = math.sqrt(2.0) * torch.erfinv(
            (2.0 * probability - 1.0).clamp(-1.0 + eps, 1.0 - eps)
        )
        return (mean + self.sigma * normal_sample).clamp(0.0, 1.0)

    def update(self, samples, rewards, sigma, *, lr, clip_eps, steps, warmup_steps):
        if samples.ndim != 2 or samples.shape[1] != self.dim:
            raise ValueError(f"PPO samples must have shape [N, {self.dim}]")
        device = self.mu_logits.device
        samples = samples.to(device=device, dtype=torch.float32)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device).reshape(
            -1
        )
        if len(rewards) != len(samples):
            raise ValueError("Each candidate must have one reward")
        if not torch.isfinite(rewards).all():
            raise ValueError("PPO rewards must be finite")
        if steps < 1 or lr <= 0 or warmup_steps < 0 or not 0 < clip_eps < 1:
            raise ValueError("Invalid PPO update settings")
        old_mean = self.mean.detach()
        old_sigma = self.sigma.clone()
        new_sigma = torch.as_tensor(sigma, dtype=torch.float32, device=device)
        if new_sigma.shape != old_sigma.shape or (new_sigma <= 0).any():
            raise ValueError("PPO update sigma has an invalid shape or value")
        old_log_prob = truncated_normal_log_prob(samples, old_mean, old_sigma).detach()
        advantage = rewards - rewards.mean()
        optimizer = torch.optim.Adam([self.mu_logits], lr=lr)
        low, high = math.log1p(-clip_eps), math.log1p(clip_eps)
        final_loss = None
        for step in range(steps):
            if step < warmup_steps:
                multiplier = step / warmup_steps
            else:
                multiplier = (steps - step) / (steps - warmup_steps)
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
            final_loss = loss.detach()
        self.sigma = new_sigma.clone()
        return {
            "policy_loss": float(final_loss),
            "mean_reward": float(rewards.mean()),
            "device": str(device),
            "steps": steps,
        }

    def state_dict(self):
        return {
            "mu_logits": self.mu_logits.detach().to("cpu", copy=True),
            "sigma": self.sigma.to("cpu", copy=True),
        }

    def load_state_dict(self, state):
        mean_logits = state["mu_logits"].detach().float().reshape(-1)
        sigma = state["sigma"].detach().float().reshape(-1)
        if mean_logits.numel() != self.dim or sigma.numel() != self.dim:
            raise ValueError("Saved policy has an invalid dimension")
        with torch.no_grad():
            self.mu_logits.copy_(mean_logits)
        self.sigma = sigma.to(self.mu_logits)


@dataclass(kw_only=True)
class PPOSearch:
    """PPO schedules policy updates. UP handles each candidate's complete training."""

    work_dir: str
    outputs: dict
    metric: str
    rounds: int
    samples: int
    workers: int
    gpus_per_candidate: int
    policy_lr: float
    clip_eps: float
    update_steps: int
    warmup_steps: int
    sigma: float
    seed: int
    retrain: bool
    resume: str | None = None
    policy: str | None = None
    device_groups: str | None = None
    timeout: int | None = None
    seed_per_round: bool = False
    trial_seed: int | None = None
    reward_decimals: int | None = None
    policy_device: str = "cpu"
    uniform_file: str | None = None

    def run(self, base, args):
        root = Path(self.work_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if self.policy and self.resume:
            raise ValueError("Choose either a fixed policy or a PPO checkpoint")
        if self.policy:
            theta = self.load_policy()
        else:
            if self.rounds < 1 or self.samples < 2:
                raise ValueError("PPO needs at least one round and two samples")
            trials = Trials(self, base, args)
            theta = self.optimize(root, trials)
        size = args.num_gpus_per_machine
        config = self.recipe(base, theta, size, candidate=False)
        directory = output_path(root, self.outputs["retrain_dir"])
        path = output_path(root, self.outputs["retrain_config"])
        write_recipe(config, directory, size, path)
        print(f"Exported training config {path}", flush=True)
        return path if self.retrain else None

    def payload(self, theta, **fields):
        return {"theta": theta, **self.parameters(theta), **fields}

    def optimize(self, root, trials):
        mean = self.initial_mean()
        if self.policy_device == "accelerator":
            backend = RuntimeBackend(trials.base["runtime"]["platform"])
            backend.set_device(0)
            device, rng = backend.device, backend.module
        elif self.policy_device == "cpu":
            device, rng = torch.device("cpu"), torch
        else:
            raise ValueError("policy_device must be cpu or accelerator")
        policy = TruncatedNormalPolicy(mean, [self.sigma] * len(mean), device=device)
        torch.manual_seed(self.seed)
        settings = asdict(self)
        for key in ("resume", "work_dir", "outputs", "retrain", "uniform_file"):
            settings.pop(key)
        uniforms = None
        if self.uniform_file:
            uniforms, settings["uniform_sha256"] = _load_uniforms(
                self.uniform_file, self.rounds, self.samples, len(mean)
            )
        print(
            f"PPO device={device}, uniforms={settings.get('uniform_sha256', 'native')}",
            flush=True,
        )
        # Preserve checkpoint compatibility when optional settings are disabled.
        for key, default in (
            ("policy_device", "cpu"),
            ("seed_per_round", False),
            ("trial_seed", None),
            ("reward_decimals", None),
        ):
            if settings[key] == default:
                settings.pop(key)
        settings["base"] = trials.base
        settings["world_sizes"] = [size for _, size in trials.groups]
        state = dict(settings=settings, history=[], best=None, pending=None)
        checkpoint = output_path(root, self.outputs["checkpoint"])
        if self.resume:
            state = torch.load(self.resume, map_location="cpu", weights_only=True)
            if state.get("settings") != settings:
                raise ValueError(
                    "Search checkpoint does not match the effective recipe"
                )
            policy.load_state_dict(state["policy"])
            if uniforms is None:
                rng.set_rng_state(state["torch_rng_state"])

        def save():
            state.update(
                policy=policy.state_dict(),
                torch_rng_state=rng.get_rng_state() if uniforms is None else None,
            )
            tmp = checkpoint.with_name(checkpoint.name + ".tmp")
            torch.save(state, tmp)
            tmp.replace(checkpoint)

        history = state["history"]
        for index in range(len(history), self.rounds):
            if state["pending"] is None:
                state["trial_id"] = uuid4().hex
                if self.seed_per_round:
                    torch.manual_seed(self.seed + index)
                draws = None if uniforms is None else uniforms[index]
                state["pending"] = policy.sample(self.samples, draws).cpu().tolist()
                save()
            samples = state["pending"]
            folder = output_path(root, self.outputs["round_dir"].format(round=index))
            rewards = trials(
                folder, samples, trial_id=state["trial_id"], round_index=index
            )
            remaining = self.rounds - index
            sigma = policy.sigma
            if remaining > 1:
                sigma = sigma * (remaining - 1) / remaining
            update = policy.update(
                torch.tensor(samples, dtype=torch.float32),
                rewards,
                sigma,
                lr=self.policy_lr,
                clip_eps=self.clip_eps,
                steps=self.update_steps,
                warmup_steps=self.warmup_steps,
            )
            entries = [
                self.payload(theta, ap=rewards[i], round=index, candidate=i)
                for i, theta in enumerate(samples)
            ]
            top = max(entries, key=lambda item: item["ap"])
            if state["best"] is None or top["ap"] > state["best"]["ap"]:
                state["best"] = top
            record = dict(
                round=index,
                samples=entries,
                mean_ap=sum(rewards) / len(rewards),
                policy_mean_after_update=policy.mean.detach().cpu().tolist(),
                sigma_after_update=policy.sigma.cpu().tolist(),
                ppo=update,
            )
            history.append(record)
            state["pending"] = None
            summary = self.outputs["round_summary"].format(round=index)
            write_json(output_path(root, summary), record)
            save()
            print(
                f"Round {index + 1}/{self.rounds}, mean reward {record['mean_ap']:.5f}",
                flush=True,
            )

        theta = policy.mean.detach().cpu().tolist()
        final = self.payload(
            theta, kind="final_policy_center", completed_rounds=len(history)
        )
        write_json(output_path(root, self.outputs["policy"]), final)
        write_json(
            output_path(root, self.outputs["best"]),
            dict(state["best"], kind="highest_reward_sample"),
        )
        write_json(output_path(root, self.outputs["history"]), history)
        return theta
