"""Prepare a disposable copy of the authors' PAP stack, never edit their checkout."""

import argparse
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = {
    "A100": ("cuda", "nccl"),
    "C500": ("cuda", "nccl"),
    "MLU590": ("mlu", "cncl"),
    "910B": ("npu", "hccl"),
}


def adapt(code, device):
    if device != "cuda":
        # Legacy detector heads allocate control points directly on CUDA.
        code = code.replace("torch.cuda.", f"torch.{device}.").replace(
            ".cuda()", f".{device}()"
        )
        for quote in ("'", '"'):
            code = code.replace(f"device={quote}cuda{quote}", f'device="{device}"')
    return code


def stage(source, work, side):
    if not (source / "search_configs/cfg_search_faster_rcnn.py").is_file():
        raise ValueError(
            "PAP_SOURCE must point to fundamentalvision/Parameterized-AP-Loss"
        )
    work.mkdir(parents=True, exist_ok=False)
    device, backend = TARGETS[side]
    (work / "target.py").write_text(
        f"SIDE = {side!r}\nBACKEND = {backend!r}\n", encoding="utf-8"
    )

    def emit(path, dest):
        code = adapt(path.read_text("utf-8"), device)
        compile(code, str(dest), "exec")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(code, encoding="utf-8")

    for folder in ("mmdet", "search_util", "tools", "configs", "search_configs"):
        for path in (source / folder).rglob("*.py"):
            emit(path, work / "src" / path.relative_to(source))
    for name in (
        "compat.py",
        "eval_probe.py",
        "live.py",
        "queue_ppo.py",
        "speed.py",
        "vendor_ops.py",
    ):
        emit(HERE / name, work / name)
    for name in ("LICENSE", "NOTICE"):
        if (source / name).is_file():
            shutil.copyfile(source / name, work / "src" / name)
    if side == "910B":
        shutil.copyfile(
            HERE.parents[1] / "up/platform/ascend_npu/block_nms.py",
            work / "block_nms.py",
        )
    print(f"Staged {side} in {work}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=TARGETS)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    stage(
        Path(os.environ["PAP_SOURCE"]).resolve(strict=True),
        args.work.resolve(),
        args.side,
    )
