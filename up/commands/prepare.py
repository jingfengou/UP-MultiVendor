"""Prepare quickstart data or shared CPU weights before starting workers."""

import copy
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

from up.utils.general.registry_factory import SUBCOMMAND_REGISTRY

from .quickstart import (
    CONFIG_ROOT,
    MODELS,
    PACKAGE,
    ROOT_FILE,
    add_recipe_arguments,
    data_paths,
    data_root,
)
from .subcommand import Subcommand

COCO = "https://s3.amazonaws.com/images.cocodataset.org"
BACKBONE = "resnet50-0676ba61.pth"
BACKBONE_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"
SPLITS = {"train2017": 118287, "val2017": 5000}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url, path, sha256=None):
    """Keep partial files for resuming; never publish a truncated download."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(url, stream=True, headers=headers, timeout=(15, 90)) as r:
            if r.status_code == 416:
                raise ValueError(
                    f"Invalid resume offset. Move {partial} aside and retry."
                )
            r.raise_for_status()
            if r.status_code == 206:
                span = r.headers["Content-Range"]
                if not span.startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected range: {span}")
                total = int(span.rsplit("/", 1)[1])
            else:
                offset = 0
                total = int(r.headers.get("Content-Length", 0))
            with (
                partial.open("ab" if offset else "wb") as out,
                tqdm(
                    desc=path.name,
                    initial=offset,
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                ) as bar,
            ):
                for chunk in r.iter_content(1024 * 1024):
                    out.write(chunk)
                    bar.update(len(chunk))
            if total and partial.stat().st_size != total:
                raise ValueError(f"Incomplete download: {partial}; rerun to resume")
    source = path if path.exists() else partial
    if sha256 and file_sha256(source) != sha256:
        raise ValueError(f"Incorrect SHA-256: {source}; inspect before retrying")
    if source == partial:
        partial.replace(path)


def unpack(root, url, folder, names):
    """Extract only expected COCO members, keeping any existing data intact."""
    archive = root / ".downloads" / url.rsplit("/", 1)[1]
    fetch(url, archive)
    with zipfile.ZipFile(archive) as z:
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            dest = folder / name
            if dest.is_file() and dest.stat().st_size:
                continue
            with z.open(f"{folder.name}/{name}") as src:
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                tmp.replace(dest)


def prepare_coco(root, coco, download):
    annotations = coco / "annotations"
    files = [f"instances_{split}.json" for split in SPLITS]
    if download and not all(
        (annotations / f).is_file() and (annotations / f).stat().st_size for f in files
    ):
        unpack(
            root, f"{COCO}/annotations/annotations_trainval2017.zip", annotations, files
        )
    for split, count in SPLITS.items():
        path = annotations / f"instances_{split}.json"
        with path.open(encoding="utf-8") as f:
            metadata = json.load(f)
        if not metadata.get("annotations") or not metadata.get("categories"):
            raise ValueError(f"Missing COCO annotations or categories in {path}")
        names = sorted({item["file_name"] for item in metadata["images"]})
        if (
            len(metadata["images"]) != count
            or len(names) != count
            or any(
                len(n) != 16 or not n[:12].isdigit() or not n.endswith(".jpg")
                for n in names
            )
        ):
            raise ValueError(f"Expected {count} distinct COCO image names in {path}")
        del metadata
        folder = coco / split
        missing = [
            n
            for n in names
            if not (folder / n).is_file() or not (folder / n).stat().st_size
        ]
        if missing:
            if not download:
                raise ValueError(
                    f"{len(missing)} images missing, e.g. {folder / missing[0]}"
                )
            unpack(root, f"{COCO}/zips/{split}.zip", folder, missing)
        print(f"{folder}: {count} images")


def require(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty: {path}")


def check_yolo(coco, assets, source):
    from up.tasks.det.plugins.yolo26.utils.source_helper import sha256, source_digest

    for name in ("coco.yaml", "train2017.txt", "val2017.txt"):
        require(coco / name)
    for split in SPLITS:
        for folder in ("images", "labels"):
            if not (coco / folder / split).is_dir():
                raise ValueError(f"Missing directory: {coco / folder / split}")
    require(assets / "Arial.ttf")
    weights = Path(os.getenv("OBJECTS365_WEIGHTS", assets / "yolo26s-objv1-150.pt"))
    config = CONFIG_ROOT / MODELS["yolo26s"]["config"]
    model = yaml.safe_load(config.read_text("utf-8"))["net"][0]["kwargs"]
    if sha256(weights) != model["pretrained_sha256"]:
        raise ValueError(f"Incorrect YOLO26s weights: {weights}")
    if source_digest(source) != model["package_sha256"]:
        raise ValueError(f"Incorrect Ultralytics source: {source}")


def save_initial_weights(config, output):
    """Save the model constructor's CPU state without starting a training run."""
    receipt = output.with_suffix(output.suffix + ".json")
    if output.exists() or receipt.exists():
        raise FileExistsError(
            "Use a new output path; existing initialization is preserved"
        )

    import torch

    from up.models.model_helper import ModelHelper
    from up.utils.env.gene_env import set_random_seed
    from up.utils.general.global_flag import ALIGNED_FLAG
    from up.utils.general.yaml_loader import load_yaml

    cfg = load_yaml(config)
    if "net" not in cfg:
        raise ValueError("Expected a training YAML with a top-level net")
    runtime = cfg.get("runtime", {})
    seed = runtime.get("random_seed", 131)
    rank_init = runtime.get("rank_init", False)
    set_random_seed(seed, rank_init, seed_device=False)
    ALIGNED_FLAG.aligned = runtime.get("aligned", False)
    ALIGNED_FLAG.offset = 0 if ALIGNED_FLAG.aligned else 1
    model = ModelHelper(copy.deepcopy(cfg["net"]))
    state = model.state_dict()
    if any(v.device.type != "cpu" for v in state.values() if torch.is_tensor(v)):
        raise RuntimeError("Initialization must remain on CPU")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save({"model": state}, stream)
    result = {
        "seed": seed,
        "rank_init": rank_init,
        "seed_function": "up.utils.env.gene_env.set_random_seed",
        "torch_initial_seed": torch.initial_seed(),
        "torch": str(torch.__version__),
        "initialization": "model_constructor",
        "model_config": cfg["net"],
        "bytes": output.stat().st_size,
        "sha256": file_sha256(output),
    }
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps({"output": str(output), "sha256": result["sha256"], "seed": seed}))


def prepare_backbone(paths, download):
    backbone = paths["TORCH_HOME"] / "hub/checkpoints" / BACKBONE
    if not download:
        require(backbone)
    fetch(f"https://download.pytorch.org/models/{BACKBONE}", backbone, BACKBONE_SHA256)


def prepare(args):
    if args.config:
        if not args.init_weights or args.root:
            raise ValueError("--config requires --init-weights and does not use --root")
        return save_initial_weights(args.config, args.init_weights)

    root = args.root.expanduser().resolve() if args.root else data_root().resolve()
    if os.getenv("DATA_ROOT") and data_root().resolve() != root:
        raise ValueError(
            "DATA_ROOT differs from --root. Unset DATA_ROOT or use the same path."
        )
    paths = data_paths(root)
    assets = root / "pretrained"
    if args.init_weights:
        # Resolve the training YAML without creating a run or reading the dataset.
        for key, path in paths.items():
            os.environ[key] = str(path)
        if args.model == "resnet50":
            os.environ.setdefault("UP_FAIR_OUTPUT_ROOT", str(args.init_weights.parent))
        elif args.model == "detr-r50":
            os.environ.setdefault(
                "DETR_SOURCE", str(PACKAGE / "tasks/det/plugins/detr/official")
            )
            prepare_backbone(paths, False)
        elif args.model == "yolo26s":
            os.environ.setdefault(
                "COCO_YOLO_YAML", str(paths["COCO_ROOT"] / "coco.yaml")
            )
            os.environ.setdefault(
                "OBJECTS365_WEIGHTS", str(assets / "yolo26s-objv1-150.pt")
            )
        return save_initial_weights(
            CONFIG_ROOT / MODELS[args.model]["config"], args.init_weights
        )

    if args.model == "resnet50":
        if args.download:
            raise ValueError(
                "ImageNet requires authorized access. See docs/platform/DATA.md."
            )
        imagenet = paths["UP_IMAGENET_ROOT"]
        for split in ("train", "val"):
            listing = imagenet / "meta" / f"{split}.txt"
            require(listing)
            with listing.open(encoding="utf-8") as stream:
                for row in stream:
                    name, label = row.strip().rsplit(maxsplit=1)
                    if not 0 <= int(label) < 1000:
                        raise ValueError(f"Invalid class in {listing}: {label}")
                    require(imagenet / split / name)
    else:
        coco = paths["COCO_ROOT"]
        if args.model == "yolo26s":
            if args.download:
                raise ValueError(
                    "YOLO26s requires converted labels and pinned assets. See docs/platform/DATA.md."
                )
            check_yolo(coco, assets, paths["YOLO26_DETECT_SOURCE"])
        else:
            prepare_coco(root, coco, args.download)
            prepare_backbone(paths, args.download)

    with tempfile.NamedTemporaryFile(
        mode="w", dir=".", encoding="utf-8", delete=False
    ) as f:
        f.write(f"{root}\n")
    Path(f.name).replace(ROOT_FILE)
    print(f"DATA_ROOT={root} ({ROOT_FILE.absolute()})")


@SUBCOMMAND_REGISTRY.register("prepare")
class Prepare(Subcommand):
    def add_subparser(self, name, parser):
        sub = parser.add_parser(name, help="prepare data or save initial CPU weights")
        add_recipe_arguments(sub)
        sub.add_argument(
            "--root", type=Path, help="directory containing datasets/ and pretrained/"
        )
        mode = sub.add_mutually_exclusive_group()
        mode.add_argument(
            "--download", action="store_true", help="fetch COCO 2017 and DETR backbone"
        )
        mode.add_argument(
            "--init-weights",
            "--output",
            type=Path,
            metavar="FILE",
            help="save initial CPU weights and FILE.json instead of preparing data (required with --config)",
        )
        sub.set_defaults(run=_main)
        return sub


def _main(args):
    try:
        prepare(args)
    except (
        OSError,
        ValueError,
        KeyError,
        zipfile.BadZipFile,
        requests.RequestException,
    ) as e:
        task = "Weight" if args.init_weights or args.config else "Data"
        raise SystemExit(f"{task} preparation failed: {e}") from e
