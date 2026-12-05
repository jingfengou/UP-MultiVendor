"""Run a configured UP training recipe from Python."""

import os
from types import SimpleNamespace

from up.runtime import setup_runtime
from up.utils.env.dist_helper import finalize
from up.utils.env.launch import launch
from up.utils.general.registry_factory import RUNNER_REGISTRY
from up.utils.general.user_analysis_helper import send_info
from up.utils.general.yaml_loader import load_yaml


def run_phase(cfg, phase, *, training=True):
    runner_cfg = cfg.setdefault("runtime", {}).setdefault("runner", {})
    runner_type = runner_cfg.setdefault("type", "base")
    kwargs = runner_cfg.setdefault("kwargs", {})
    send_info(cfg, phase)
    kwargs["training"] = training
    try:
        runner = RUNNER_REGISTRY.get(runner_type)(cfg, **kwargs)
        {"train": runner.train, "eval": runner.evaluate}[phase]()
    finally:
        finalize()


def _train_worker(args):
    run_phase(args.config, "train")


def train(config, *, platform=None, devices=None):
    """Train on one machine. By default use the device count specified by the YAML."""
    cfg = load_yaml(config)
    runtime_cfg = cfg.setdefault("runtime", {})
    if platform is not None:
        runtime_cfg["platform"] = platform
    if devices is None:
        devices = runtime_cfg.get("expected_world_size", 1)
    if type(devices) is not int or devices < 1:
        raise ValueError("devices must be a positive integer")
    cfg["args"] = {"ddp": True, "config_path": os.fspath(config)}
    runtime = setup_runtime(cfg, purpose="training")
    args = SimpleNamespace(config=cfg, platform=runtime.platform, purpose="training")
    launch(_train_worker, devices, args=args, start_method="spawn")
