"""Two independent four-rank DDP groups share one PAP policy via the run folder."""

import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from speed import evaluate, report


def publish(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def plan(search, cfg, folder, index):
    if index:
        prev = json.loads((folder / f"round-{index - 1:02}/updated.json").read_text())
        logits = torch.tensor(prev["logits"], device="cuda")
        sigma = torch.tensor(prev["sigma"], device="cuda")
    else:
        logits = torch.tensor(cfg.mu, device="cuda").logit()
        sigma = torch.tensor(cfg.sigma, device="cuda")
    torch.manual_seed(42 + index)
    samples = search.TruncatedNormal(logits.sigmoid(), sigma, 0.0, 1.0).sample(
        cfg.num_samples
    )
    assert samples.shape == (8, 82)
    return dict(logits=logits.tolist(), sigma=sigma.tolist(), actions=samples.tolist())


def update(search, cfg, folder, index, state, results):
    rewards = torch.tensor(
        [json.loads(p.read_text())["ap"] for p in results], device="cuda"
    )
    assert rewards.shape == (8,) and torch.isfinite(rewards).all()
    logits = torch.tensor(state["logits"], device="cuda", requires_grad=True)
    sigma = torch.tensor(state["sigma"], device="cuda")
    remaining = cfg.sample_times - index
    new_sigma = sigma * (remaining - 1) / remaining if remaining > 1 else sigma
    theta = torch.tensor(state["actions"], device="cuda")
    search.argmax(logits, sigma, new_sigma, theta, rewards - rewards.mean(), cfg, index)
    assert torch.isfinite(logits).all()
    mu = logits.detach().sigmoid()
    points = search.Parametrized_AP_Loss.convert_theta_coordinate(
        None, mu[:-2].view(1, 10, 8)
    )[0]
    saved = dict(
        logits=logits.tolist(),
        mu=mu.tolist(),
        sigma=new_sigma.tolist(),
        rewards=rewards.tolist(),
        ctrl_points=points.tolist(),
        reg_weight=(10 ** (2 * mu[-2:] - 1)).tolist(),
    )
    publish(folder / f"round-{index:02}/updated.json", saved)
    report(
        "ppo_updated",
        round=index + 1,
        rewards=saved["rewards"],
        updates=cfg.update_per_sample,
    )


def claim(path, worker):
    # O_EXCL reserves this candidate across hosts; a restart may reclaim its own work.
    try:
        with path.open("x") as f:
            f.write(worker)
        return True
    except FileExistsError:
        return path.read_text() == worker


def run(search, cfg, loader, rank, folder, worker, build, train_epoch):
    assert cfg.total_epochs == 1 and cfg.sample_times == 40 and cfg.num_samples == 8
    lead = worker == "leader" and rank == 0
    pending = os.environ.get("PAP_PENDING_REWARDS")
    for index in range(cfg.sample_times):
        root = folder / f"round-{index:02}"
        root.mkdir(exist_ok=True)
        actions = root / "actions.json"
        done = root / "updated.json"
        if lead and not actions.exists():
            publish(actions, plan(search, cfg, folder, index))
        results = [root / f"reward-{j}.json" for j in range(cfg.num_samples)]
        while True:
            task = [None]
            if rank == 0:
                if done.exists():
                    task[0] = "next"
                elif actions.exists():
                    state = json.loads(actions.read_text())
                    for j, p in enumerate(results):
                        if (
                            not p.exists()
                            and claim(root / f"owner-{j}", worker)
                            and not p.exists()
                        ):
                            task[0] = (j, state["actions"][j])
                            break
                    if all(p.exists() for p in results):
                        if not any(
                            json.loads(p.read_text())["trained"] for p in results
                        ):
                            task[0] = "failed"
                        elif lead:
                            update(search, cfg, folder, index, state, results)
                            task[0] = "next"
            dist.broadcast_object_list(task, src=0)
            if task[0] == "failed":
                raise RuntimeError(
                    f"All candidates failed in {root}; check training logs before resuming"
                )
            if task[0] == "next":
                break
            if task[0] is None:
                time.sleep(8)
                continue
            j, theta = task[0]
            seed = 42 + index * cfg.num_samples + j
            report(
                "candidate", worker=worker, round=index + 1, candidate=j + 1, seed=seed
            )
            ddp, opt = build(search, cfg, rank, seed, theta)
            scheduler = search.utils.WarmUpScheduler(opt, cfg)
            trained = train_epoch(ddp, opt, loader, cfg, 0, scheduler)
            ap = (
                evaluate(search, cfg, ddp.module, "search", True, True)
                if trained
                else 0.0
            )
            if rank == 0:
                assert math.isfinite(ap) and 0 <= ap <= 1
                dest = results[j]
                if pending:
                    dest = Path(pending) / root.name / dest.name
                    dest.parent.mkdir(exist_ok=True)
                publish(dest, dict(ap=ap, worker=worker, seed=seed, trained=trained))
                report(
                    "reward", round=index + 1, candidate=j + 1, ap=ap, trained=trained
                )
            del ddp, opt, scheduler
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
            if pending:
                return
    if lead:
        history = [
            json.loads((folder / f"round-{i:02}/updated.json").read_text())
            for i in range(cfg.sample_times)
        ]
        for key in ("mu", "sigma"):
            np.save(
                folder / (key + ".npy"),
                np.array([cfg[key]] + [r[key] for r in history]),
            )
        np.save(
            folder / "sample_reward.npy",
            np.array([r["rewards"] for r in history])[:, :, None],
        )
        np.save(
            folder / "sample_theta.npy",
            np.array(
                [
                    json.loads((folder / f"round-{i:02}/actions.json").read_text())[
                        "actions"
                    ]
                    for i in range(cfg.sample_times)
                ]
            ),
        )
