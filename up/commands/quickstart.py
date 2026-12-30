"""Resolve the packaged training recipes used by train and inference."""

import json
import os
import random
import shutil
import tempfile
from itertools import chain
from pathlib import Path

import yaml

from up.utils.general.cfg_helper import configure_train_run, merge_opts_into_cfg
from up.utils.general.yaml_loader import load_yaml

PACKAGE = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PACKAGE / "configs"
if not CONFIG_ROOT.is_dir():
    CONFIG_ROOT = PACKAGE.parent / "configs"
MODELS = yaml.safe_load((CONFIG_ROOT / "quickstart/models.yaml").read_text("utf-8"))
ROOT_FILE = Path(".up-data-root")
BACKBONE = "resnet50-0676ba61.pth"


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


def add_recipe_arguments(parser, *, training=False):
    recipe = parser.add_mutually_exclusive_group(required=True)
    recipe.add_argument("--config", help="path to a task YAML")
    names = [k for k, v in MODELS.items() if training or "val_root" in v]
    recipe.add_argument("--model", choices=names, help="use a packaged task YAML")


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


def prepare_pap_subset(annotations, run, subset):
    """Sample disjoint candidate sets without writing to the shared COCO tree."""
    data = json.loads(annotations.read_bytes())
    ids = sorted({a["image_id"] for a in data["annotations"] if not a.get("iscrowd")})
    n = subset["train"]
    if n + subset["val"] > len(ids):
        raise ValueError(
            f"Not enough annotated images for the PAP subset: {annotations}"
        )
    sample = random.Random(subset["seed"]).sample(ids, n + subset["val"])
    for split, selected in (("train", sample[:n]), ("val", sample[n:])):
        keep = set(selected)
        part = dict(data)
        part["images"] = [i for i in data["images"] if i["id"] in keep]
        part["annotations"] = [a for a in data["annotations"] if a["image_id"] in keep]
        (run / f"search_{split}2017.json").write_text(
            json.dumps(part), encoding="utf-8"
        )


def configure_pap(cfg, model, run):
    """Bind the packaged search and retraining recipes to the prepared COCO data."""
    coco = Path(os.environ["COCO_ROOT"])
    dataset = cfg["base"]["dataset"]
    # The standalone recipe uses paths relative to a local coco/ directory.
    for key in ("train", "test"):
        params = dataset[key]["dataset"]["kwargs"]
        reader = params["image_reader"]["kwargs"]
        params["meta_file"] = str(coco / Path(params["meta_file"]).relative_to("coco"))
        reader["image_dir"] = str(coco / Path(reader["image_dir"]).relative_to("coco"))
        if "evaluator" in params:
            params["evaluator"]["kwargs"]["gt_file"] = params["meta_file"]

    search = cfg["search"]["kwargs"]
    search.update(model["search_options"], work_dir=str(run))
    if "subset" in model:
        annotations = Path(dataset["train"]["dataset"]["kwargs"]["meta_file"])
        prepare_pap_subset(annotations, run, model["subset"])
        candidate = search["candidate"]
        candidate.update(model.get("candidate_options", {}))
        for key, path in candidate.items():
            if key.endswith((".meta_file", ".gt_file")):
                candidate[key] = str(run / Path(path).name)
            elif key.endswith(".image_dir"):
                candidate[key] = str(coco / Path(path).relative_to("coco"))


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
    if "search_options" in MODELS[args.model]:
        # The shared training YAML also contains a backbone path during inference.
        os.environ.setdefault(
            "RESNET50_PRETRAINED",
            str(Path(os.environ["TORCH_HOME"]) / "hub/checkpoints" / BACKBONE),
        )
    return run


def configure_inference(args, cfg, model, run):
    if args.split:
        args.image_path = os.path.expandvars(model["val_root"])
        args.image_list = os.path.expandvars(model["val_list"])
        # Standard COCO archives contain a val2017 directory, not a YOLO list.
        if args.model in ("detr-r50", "pap") and not Path(args.image_list).is_file():
            args.image_path = str(Path(args.image_path) / "val2017")
            args.image_list = None
    if not args.output and not args.vis_dir:
        args.output = str(run / "predictions.jsonl")
        args.vis_dir = str(run / "vis")
    inferencer = cfg["runtime"].setdefault("inferencer", {})
    inferencer.setdefault("kwargs", {})["work_dir"] = str(run)
    return model.get("inference_options", [])


def configure_training(args, cfg, model, run):
    world_size = args.num_gpus_per_machine * args.num_machines
    if "search" in cfg:
        # Each trial and the final retrain get separate saver paths in write_recipe.
        configure_pap(cfg, model, run)
    else:
        configure_train_run(cfg, run, world_size)
    if args.model == "yolo26s":
        batch = cfg["dataset"]["train"]["batch_size"] * world_size
        cfg["dataset"]["recipe"]["batch"] = batch
        cfg["net"][0]["kwargs"]["recipe"]["batch"] = batch
        cfg["trainer"]["lr_scheduler"]["kwargs"]["batch"] = batch
    platform = cfg.get("base", cfg)["runtime"]["platform"]
    options = model.get("train_options", {})
    defaults = {**options.get("default", {}), **options.get(platform, {})}
    return list(chain.from_iterable(defaults.items()))


def load_recipe(args, *, inference=False):
    if not args.model:
        if inference and args.split:
            raise ValueError("--split val requires --model")
        return load_yaml(args.config, args.cfg_type, for_inference=inference)

    model = MODELS[args.model]
    args.config = str(CONFIG_ROOT / model["config"])
    run = prepare_run(args, inference)
    cfg = load_yaml(args.config, args.cfg_type, for_inference=inference)
    if inference and "search" in cfg:
        # Use the fully resolved detector without constructing a search or a trainer.
        cfg = cfg["base"]
        cfg["saver"].pop("pretrain_model", None)
    opts = args.opts or []
    base = cfg.get("base", cfg)
    platform = os.getenv("PLATFORM")
    for key, value in zip(opts[::2], opts[1::2], strict=True):
        if key in ("runtime.platform", "base.runtime.platform"):
            platform = value
    if platform:
        base["runtime"]["platform"] = platform
    configure = configure_inference if inference else configure_training
    defaults = configure(args, cfg, model, run)
    if "search" in cfg:
        cfg["base"] = merge_opts_into_cfg(defaults, base)
        return cfg
    return merge_opts_into_cfg(defaults, cfg) if defaults else cfg
