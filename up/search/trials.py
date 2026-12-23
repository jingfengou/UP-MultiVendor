"""The search parent schedules trials. Each trial runs the regular UP train command."""

import json
import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from copy import copy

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


def _train(args, devices, log_path):
    # A new process keeps the visibility mask and UP runtime local to this trial.
    os.environ.update(devices)
    with log_path.open("w", encoding="utf-8") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        args.run(args)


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

    def evaluate(self, directory, theta, group, trial_id):
        result = output_path(directory, self.outputs["reward"])
        if result.exists():
            saved = json.loads(result.read_text(encoding="utf-8"))
            if saved.get("trial_id") == trial_id and saved["theta"] == theta:
                return saved["ap"]

        devices, size = group
        config = self.search.recipe(self.base, theta, size, candidate=True)
        hook = next(h for h in config["hooks"] if h["type"] == "auto_save_metric")
        metrics = output_path(directory, hook["kwargs"]["metric_json"])
        hook["kwargs"]["metric_json"] = str(metrics)
        metrics.unlink(missing_ok=True)
        path = output_path(directory, self.outputs["candidate_config"])
        write_recipe(config, directory, size, path)
        args = copy(self.args)
        args.config, args.model, args.opts = str(path), None, None
        args.num_gpus_per_machine = size
        log = output_path(directory, self.outputs["log"])
        proc = mp.get_context("spawn").Process(target=_train, args=(args, devices, log))
        proc.start()
        proc.join(self.search.timeout or None)
        if proc.is_alive():
            proc.terminate()
            proc.join()
            raise TimeoutError(f"Candidate timed out. See {log}")
        if proc.exitcode:
            raise RuntimeError(f"Candidate exited with {proc.exitcode}. See {log}")

        records = json.loads(metrics.read_text(encoding="utf-8"))
        reward = float(records[-1]["metrics"][self.search.metric])
        write_json(result, {"trial_id": trial_id, "theta": theta, "ap": reward})
        return reward

    def __call__(self, folder, samples, *, trial_id):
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
                )

        with ThreadPoolExecutor(len(self.groups)) as pool:
            list(pool.map(evaluate_group, range(len(self.groups))))
        return rewards
