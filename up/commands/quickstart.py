"""Resolve the packaged training recipes used by train and inference."""

import os
import shutil
import tempfile
from pathlib import Path

import yaml

from up.utils.general.cfg_helper import merge_opts_into_cfg
from up.utils.general.yaml_loader import load_yaml

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PACKAGE / "configs"
if not CONFIG_ROOT.is_dir():
    CONFIG_ROOT = PACKAGE.parent / "configs"
MODELS = yaml.safe_load((CONFIG_ROOT / "quickstart/models.yaml").read_text("utf-8"))
ROOT_FILE = Path(".up-data-root")


def data_root():
    configured = os.getenv("DATA_ROOT")
    if not configured and ROOT_FILE.is_file():
        configured = ROOT_FILE.read_text("utf-8").strip()
    return Path(configured or ".").expanduser().absolute()


def data_paths(root):
    datasets = Path(os.getenv("DATA_DIR", root / "datasets"))
    assets = root / "pretrained"
    defaults = {
        "UP_IMAGENET_ROOT": datasets / "imagenet",
        "COCO_ROOT": datasets / "coco",
        "TORCH_HOME": assets / "torch",
        "YOLO26_DETECT_SOURCE": assets / "yolo26-detect",
    }
    return {
        key: Path(os.getenv(key, path)).expanduser().absolute()
        for key, path in defaults.items()
    }


def add_recipe_arguments(parser):
    recipe = parser.add_mutually_exclusive_group(required=True)
    recipe.add_argument("--config", help="path to a task YAML")
    recipe.add_argument("--model", choices=MODELS, help="use a packaged task YAML")


def prepare_yolo_training(coco, pretrained, run):
    settings = run / "yolo-settings"
    fonts = settings / "Ultralytics"
    fonts.mkdir(parents=True)
    shutil.copyfile(pretrained / "Arial.ttf", fonts / "Arial.ttf")
    os.environ["YOLO_CONFIG_DIR"] = str(settings)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault(
        "OBJECTS365_WEIGHTS", str(pretrained / "yolo26s-objv1-150.pt")
    )

    # Ultralytics resolves relative data paths against its own settings directory.
    dataset = yaml.safe_load((coco / "coco.yaml").read_text("utf-8"))
    dataset["path"] = str(coco.absolute())
    target = run / "coco.yaml"
    target.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    os.environ["COCO_YOLO_YAML"] = str(target)


def prepare_run(args, inference):
    root = data_root()
    print(f"DATA_ROOT: {root}", flush=True)
    for key, path in data_paths(root).items():
        os.environ[key] = str(path)
    os.environ.setdefault(
        "DETR_SOURCE", str(PACKAGE / "tasks/det/plugins/detr/official")
    )

    runs = Path(os.environ.get("UP_ROOT", ".")).absolute() / "runs" / args.model
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=runs, prefix="infer-" if inference else "train-"))
    print(f"Run directory: {run}", flush=True)
    if not inference:
        os.environ["UP_FAIR_OUTPUT_ROOT"] = str(run)
        if args.model == "yolo26s":
            prepare_yolo_training(
                Path(os.environ["COCO_ROOT"]), root / "pretrained", run
            )
    return run


def configure_inference(args, cfg, model, run):
    if args.split:
        args.image_path = os.path.expandvars(model["val_root"])
        args.image_list = os.path.expandvars(model["val_list"])
        # Standard COCO archives contain a val2017 directory, not a YOLO list.
        if args.model == "detr-r50" and not Path(args.image_list).is_file():
            args.image_path = str(Path(args.image_path) / "val2017")
            args.image_list = None
    if not args.output and not args.vis_dir:
        args.output = str(run / "predictions.jsonl")
        args.vis_dir = str(run / "vis")
    inferencer = cfg["runtime"].setdefault("inferencer", {})
    inferencer.setdefault("kwargs", {})["work_dir"] = str(run)
    return model.get("inference_options", [])


def configure_training(args, cfg, model, run):
    runtime = cfg["runtime"]
    world_size = args.num_gpus_per_machine * args.num_machines
    runtime["expected_world_size"] = world_size
    runtime["runner"].setdefault("kwargs", {})["work_dir"] = str(run)
    cfg["saver"].update(
        save_dir=str(run / "checkpoints"), results_dir=str(run / "results")
    )
    if args.model == "yolo26s":
        batch = cfg["dataset"]["train"]["batch_size"] * world_size
        cfg["dataset"]["recipe"]["batch"] = batch
        cfg["net"][0]["kwargs"]["recipe"]["batch"] = batch
        cfg["trainer"]["lr_scheduler"]["kwargs"]["batch"] = batch
    return model.get("train_options", {}).get(runtime["platform"], [])


def load_recipe(args, *, inference=False):
    if not args.model:
        if inference and args.split:
            raise ValueError("--split val requires --model")
        return load_yaml(args.config, args.cfg_type, for_inference=inference)

    model = MODELS[args.model]
    args.config = str(CONFIG_ROOT / model["config"])
    run = prepare_run(args, inference)
    cfg = load_yaml(args.config, args.cfg_type, for_inference=inference)
    opts = args.opts or []
    overrides = dict(zip(opts[::2], opts[1::2], strict=True))
    platform = overrides.get("runtime.platform") or os.getenv("PLATFORM")
    if platform:
        cfg["runtime"]["platform"] = platform
    configure = configure_inference if inference else configure_training
    defaults = configure(args, cfg, model, run)
    return merge_opts_into_cfg(defaults, cfg) if defaults else cfg
