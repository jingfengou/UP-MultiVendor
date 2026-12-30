"""The search parent schedules trials. Each trial runs the regular UP train command."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

from up.utils.general.cfg_helper import configure_train_run

from .devices import candidate_devices


def output_path(directory, name):
    """Keep each trial's configured outputs inside its own work directory."""
    path = (directory / name).resolve()
    if directory.resolve() not in path.parents:
        raise ValueError(f"Output {name!r} must stay under {directory}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_recipe(config, directory, world_size, path):
    """Isolate outputs without changing the runner, loaders or evaluator."""
    directory.mkdir(parents=True, exist_ok=True)
    configure_train_run(
        config,
        directory,
        world_size,
        save_dir=output_path(directory, config["saver"]["save_dir"]),
        results_dir=output_path(directory, config["saver"]["results_dir"]),
    )
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _train(args, config, devices, size, log_path, timeout):
    # Torch can cache the device count at import time. Give each candidate its
    # own mask before Python starts, without changing the scheduler's environment.
    command = [
        sys.executable,
        "-m",
        "up",
        "train",
        "--config",
        str(config),
        "--ng",
        str(size),
        "--fork-method",
        args.fork_method,
        "--display",
        str(args.display),
        "--port",
        str(args.port),
        "--cfg_type",
        args.cfg_type,
    ]
    for flag in ("nocudnn", "no_running_config", "test_gpu"):
        if getattr(args, flag):
            command.append("--" + flag)
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(
                command,
                env={**os.environ, **devices},
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout or None,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Candidate timed out. See {log_path}") from exc
    if result.returncode:
        raise RuntimeError(f"Candidate exited with {result.returncode}. See {log_path}")


class Trials:
    def __init__(self, search, base, args):
        self.search = search
        self.outputs = search.outputs
        self.base = base
        self.args = args
        self.groups = candidate_devices(
            base["runtime"]["platform"],
            args.num_gpus_per_machine,
            min(search.workers, search.samples),
            search.gpus_per_candidate,
            search.device_groups,
        )

    def evaluate(self, directory, theta, group, trial_id, *, index=0):
        result = output_path(directory, self.outputs["reward"])
        if result.exists():
            saved = json.loads(result.read_text(encoding="utf-8"))
            if saved.get("trial_id") == trial_id and saved["theta"] == theta:
                return saved["ap"]

        devices, size = group
        config = self.search.recipe(self.base, theta, size, candidate=True)
        if self.search.trial_seed is not None:
            config["runtime"]["random_seed"] = self.search.trial_seed + index
        hook = next(h for h in config["hooks"] if h["type"] == "auto_save_metric")
        metrics = output_path(directory, hook["kwargs"]["metric_json"])
        hook["kwargs"]["metric_json"] = str(metrics)
        rejected = None
        if "rejection" in self.outputs:
            rejected = output_path(directory, self.outputs["rejection"])
            rejected.unlink(missing_ok=True)
        metrics.unlink(missing_ok=True)
        path = output_path(directory, self.outputs["candidate_config"])
        write_recipe(config, directory, size, path)
        log = output_path(directory, self.outputs["log"])
        _train(self.args, path, devices, size, log, self.search.timeout)

        if rejected is not None and rejected.is_file():
            if metrics.exists():
                raise RuntimeError(f"Conflicting candidate outcomes in {directory}")
            failure = json.loads(rejected.read_text(encoding="utf-8"))
            write_json(
                result,
                dict(
                    trial_id=trial_id,
                    theta=theta,
                    ap=0.0,
                    trained=False,
                    rejection=failure,
                ),
            )
            return 0.0
        records = json.loads(metrics.read_text(encoding="utf-8"))
        reward = float(records[-1]["metrics"][self.search.metric])
        # The evaluator keeps its full-precision metric. PPO may consume a rounded reward.
        if self.search.reward_decimals is not None:
            reward = round(reward, self.search.reward_decimals)
        write_json(result, {"trial_id": trial_id, "theta": theta, "ap": reward})
        return reward

    def __call__(self, folder, samples, *, trial_id, round_index=0):
        # One sequential queue per disjoint device group. Preserve sample order.
        rewards = [None] * len(samples)
        directories = [
            output_path(folder, self.outputs["candidate_dir"].format(candidate=i))
            for i in range(len(samples))
        ]
        if len(set(directories)) != len(samples):
            raise ValueError(
                "candidate_dir must give each candidate a unique directory"
            )

        def evaluate_group(slot):
            for i in range(slot, len(samples), len(self.groups)):
                rewards[i] = self.evaluate(
                    directories[i],
                    samples[i],
                    self.groups[slot],
                    trial_id,
                    index=round_index * len(samples) + i,
                )

        with ThreadPoolExecutor(len(self.groups)) as pool:
            list(pool.map(evaluate_group, range(len(self.groups))))
        return rewards
