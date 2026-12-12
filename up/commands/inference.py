import argparse
import sys

import torch.multiprocessing as mp

from up.runtime import setup_runtime
from up.utils.env.dist_helper import finalize, setup_distributed
from up.utils.env.launch import launch
from up.utils.general.cfg_helper import merge_opts_into_cfg
from up.utils.general.global_flag import DIST_BACKEND
from up.utils.general.log_helper import default_logger as logger
from up.utils.general.registry_factory import INFERENCER_REGISTRY, SUBCOMMAND_REGISTRY
from up.utils.general.user_analysis_helper import send_info

from .quickstart import add_recipe_arguments, load_recipe
from .subcommand import Subcommand

__all__ = ["Inference"]


@SUBCOMMAND_REGISTRY.register("inference")
class Inference(Subcommand):
    def add_subparser(self, name, parser):
        sub_parser = parser.add_parser(
            name, help="predict from an image or a directory of images"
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
        add_recipe_arguments(sub_parser)
        inputs = sub_parser.add_mutually_exclusive_group(required=True)
        inputs.add_argument(
            "-i", "--img_path", dest="image_path", help="image or directory"
        )
        inputs.add_argument(
            "--split", choices=["val"], help="read the model's validation list"
        )
        sub_parser.add_argument(
            "--limit", type=int, help="maximum number of input images"
        )
        sub_parser.add_argument(
            "-c", "--ckpt", dest="ckpt", required=True, help="path of model"
        )
        sub_parser.add_argument(
            "-v",
            "--vis_dir",
            dest="vis_dir",
            help="directory saving visualization results",
        )
        sub_parser.add_argument(
            "--batch-size",
            type=int,
            default=1,
            help="images per forward pass per device",
        )
        sub_parser.add_argument("--output", help="write one JSONL prediction per image")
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
        sub_parser.set_defaults(run=_main)
        return sub_parser


def main(args):
    cfg = args.inference_config
    cfg["args"] = {
        "image_path": args.image_path,
        "image_list": getattr(args, "image_list", None),
        "limit": args.limit,
        "ckpt": args.ckpt,
        "vis_dir": args.vis_dir,
        "batch_size": args.batch_size,
        "output": args.output,
    }
    send_info(cfg, func="inference")
    infer_cfg = cfg.setdefault("runtime", {}).setdefault("inferencer", {})
    infer_type = infer_cfg.setdefault("type", "base")
    options = infer_cfg.setdefault("kwargs", {})
    visualizer = options.setdefault("visualizer", {})
    visualizer.setdefault("type", "plt")
    visualizer.setdefault("kwargs", {})
    try:
        inferencer = INFERENCER_REGISTRY.get(infer_type)(cfg, **options)
        inferencer.predict()
    finally:
        finalize()


def _main(args):
    DIST_BACKEND.backend = args.backend
    # 独立推理和训练读取同一项 runtime.platform，设备选择不散落在模型中。
    args.inference_config = merge_opts_into_cfg(
        args.opts, load_recipe(args, inference=True)
    )
    runtime = setup_runtime(args.inference_config, purpose="inference")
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
        try:
            setup_distributed(args.port, args.launch, args.backend)
        except KeyError:
            logger.info("Setup distributed env failed.")
        main(args)
