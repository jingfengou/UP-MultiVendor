from __future__ import division

# Standard Library
import argparse
import sys
from contextlib import ExitStack

# Import from third library
import torch.multiprocessing as mp

from up.runtime import setup_runtime
from up.search.builder import run_search
from up.utils.env.dist_helper import finalize, gpu_check, setup_distributed
from up.utils.env.launch import launch
from up.utils.general.cfg_helper import merge_opts_into_cfg
from up.utils.general.global_flag import DIST_BACKEND
from up.utils.general.registry_factory import RUNNER_REGISTRY, SUBCOMMAND_REGISTRY
from up.utils.general.user_analysis_helper import send_info

# Import from local
from .quickstart import add_recipe_arguments, load_recipe
from .subcommand import Subcommand

__all__ = ["Train"]


@SUBCOMMAND_REGISTRY.register("train")
class Train(Subcommand):
    def add_subparser(self, name, parser):
        sub_parser = parser.add_parser(
            name, description="subcommand for training", help="train a model"
        )

        sub_parser.add_argument(
            "-e",
            "--evaluate",
            dest="evaluate",
            action="store_true",
            help="evaluate model on validation set",
        )
        sub_parser.add_argument(
            "--fork-method",
            dest="fork_method",
            type=str,
            default="spawn",
            choices=["spawn", "fork"],
            help="method to fork subprocess, especially for dataloader",
        )
        sub_parser.add_argument(
            "--backend",
            dest="backend",
            type=str,
            default="dist",
            choices=["dist"],
            help="model backend",
        )
        sub_parser.add_argument(
            "--nocudnn",
            dest="nocudnn",
            action="store_true",
            help="Whether to use cudnn backend or not. Please disable cudnn when running on V100",
        )
        add_recipe_arguments(sub_parser, training=True)
        sub_parser.add_argument(
            "--display", dest="display", type=int, default=20, help="display intervel"
        )
        sub_parser.add_argument(
            "--ng",
            "--num_gpus_per_machine",
            dest="num_gpus_per_machine",
            type=int,
            default=1,
            help="num_gpus_per_machine",
        )
        sub_parser.add_argument(
            "--nm",
            "--num_machines",
            dest="num_machines",
            type=int,
            default=1,
            help="num_machines",
        )
        sub_parser.add_argument(
            "--launch",
            dest="launch",
            type=str,
            default="pytorch",
            help="launch backend",
        )
        sub_parser.add_argument(
            "--port", dest="port", type=int, default=13333, help="dist port"
        )
        sub_parser.add_argument(
            "--no_running_config",
            action="store_true",
            help="disable display running config",
        )
        sub_parser.add_argument("--phase", default="train", help="train phase")
        sub_parser.add_argument(
            "--cfg_type",
            dest="cfg_type",
            type=str,
            default="up",
            help="config type (up or pod)",
        )
        sub_parser.add_argument(
            "--opts",
            help="options to replace yaml config",
            default=None,
            nargs=argparse.REMAINDER,
        )
        sub_parser.add_argument(
            "--test_gpu",
            dest="test_gpu",
            action="store_true",
            help="test if gpus work properly before training",
        )

        sub_parser.set_defaults(run=_main)
        return sub_parser


def main(args):
    if args.test_gpu:
        gpu_check()
    cfg = args.training_config
    phase = "eval" if args.evaluate else args.phase
    runner_cfg = cfg.setdefault("runtime", {}).setdefault("runner", {})
    runner_type = runner_cfg.setdefault("type", "base")
    kwargs = runner_cfg.setdefault("kwargs", {})
    send_info(cfg, phase)
    kwargs["training"] = not args.evaluate
    with ExitStack() as cleanup:
        cleanup.callback(finalize)
        runner = RUNNER_REGISTRY.get(runner_type)(cfg, **kwargs)
        if hasattr(runner, "close"):
            cleanup.callback(runner.close)
        {"train": runner.train, "eval": runner.evaluate}[phase]()


def _main(args):
    DIST_BACKEND.backend = args.backend
    cfg = load_recipe(args)
    if "search" in cfg:
        final_config = run_search(cfg, args)
        if final_config is None:
            return
        # The exported recipe already includes the overrides used for search.
        args.model = None
        args.config = str(final_config)
        args.opts = None
        cfg = load_recipe(args)
    cfg["args"] = {
        "ddp": args.backend == "dist",
        "config_path": args.config,
        "nocudnn": args.nocudnn,
        "display": args.display,
        "no_running_config": args.no_running_config,
    }
    args.training_config = merge_opts_into_cfg(args.opts, cfg)
    runtime = setup_runtime(args.training_config)
    args.fork_method = runtime.required_start_method or args.fork_method
    if args.launch == "pytorch":
        launch(
            main,
            args.num_gpus_per_machine,
            args.num_machines,
            args=args,
            start_method=args.fork_method,
        )
    else:
        mp.set_start_method(args.fork_method, force=True)
        fork_method = mp.get_start_method(allow_none=True)
        assert fork_method == args.fork_method
        sys.stdout.flush()
        setup_distributed(args.port, args.launch, args.backend)
        main(args)
