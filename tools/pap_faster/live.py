"""PAP Faster R-CNN: fixed training or one four-GPU search worker."""

import json
import math
import os
import random
import sys
from datetime import timedelta
from pathlib import Path

import compat
import numpy as np
import torch
import torch.distributed as dist
import vendor_ops
from speed import check_grad, evaluate, report, sync
from torch.nn.parallel import DistributedDataParallel


def build(search, cfg, rank, seed, action=None):
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    model = search.build_detector(
        cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg
    ).cuda()
    opt = search.build_optimizer(model, cfg.optimizer)
    ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    heads = [model.rpn_head, model.roi_head.bbox_head]
    if action is not None:
        theta = torch.tensor(action, device="cuda")
        points = search.Parametrized_AP_Loss.convert_theta_coordinate(
            None, theta[:-2].view(1, 10, 8)
        )[0]
        for i, head in enumerate(heads):
            head.ctrl_points = points[5 * i : 5 * i + 5]
            head.reg_weight = 10 ** (2 * theta[i - 2].item() - 1)
    for head in heads:
        check_grad(head)
    return ddp, opt


def train_epoch(ddp, opt, loader, cfg, epoch, schedule=None):
    vendor_ops.install(cfg, search=schedule is not None)
    ddp.train()
    loader.sampler.set_epoch(epoch)
    started = sync()
    failures = 0
    lr_cfg = cfg.lr_config
    for i, batch in enumerate(loader):
        if schedule is not None:
            schedule.step(i, epoch)
        else:
            step = epoch * len(loader) + i
            factor = 0.1 ** sum(epoch >= x for x in lr_cfg.step)
            if step < lr_cfg.warmup_iters:
                factor *= (
                    lr_cfg.warmup_ratio
                    + (1 - lr_cfg.warmup_ratio) * step / lr_cfg.warmup_iters
                )
            for group in opt.param_groups:
                group["lr"] = cfg.optimizer.lr * factor
        opt.zero_grad(set_to_none=True)
        x = batch["img"].data[0].cuda()
        if i == 0:
            assert len(x) == 16
        out = ddp(
            img=x,
            img_metas=batch["img_metas"].data[0],
            gt_bboxes=[b.cuda() for b in batch["gt_bboxes"].data[0]],
            gt_labels=[b.cuda() for b in batch["gt_labels"].data[0]],
        )
        loss, logs = ddp.module._parse_losses(out)
        if not math.isfinite(logs["loss"]):
            if schedule is None:
                raise ValueError(f"nonfinite fixed loss: {epoch=} {i=}")
            report("candidate_failed", step=i, reason="nonfinite")
            return False
        if schedule is not None:
            failures += int(abs(loss.detach().item() - 1.0) < 1e-6)
            failed = torch.tensor(int(failures > 50), device="cuda")
            dist.all_reduce(failed)
            if failed.item():
                report("candidate_failed", step=i, reason="loss_one")
                return False
        loss.backward()
        opt.step()
        if vendor_ops.after_step is not None:
            vendor_ops.after_step(i + 1, len(loader))
        if i in (0, 9) or (i + 1) % 50 == 0 or i + 1 == len(loader):
            seconds = sync() - started
            report(
                "train",
                epoch=epoch + 1,
                step=i + 1,
                steps=len(loader),
                seconds=seconds,
                images_s=(i + 1) * 64 / seconds,
                loss=logs["loss"],
                lr=opt.param_groups[0]["lr"],
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
    return True


def fixed(search, cfg, loader, rank, folder):
    ddp, opt = build(search, cfg, rank, 42)
    start = 0
    latest = folder / "latest.pth"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        ddp.module.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["epoch"]
        del ck
    for epoch in range(start, cfg.total_epochs):
        train_epoch(ddp, opt, loader, cfg, epoch)
        if rank == 0:
            tmp = latest.with_suffix(".tmp")
            torch.save(
                dict(
                    model=ddp.module.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=epoch + 1,
                ),
                tmp,
            )
            tmp.replace(latest)
            if (epoch + 1) % 10 == 0:
                os.link(latest, folder / f"epoch-{epoch + 1:03}.pth")
            report("checkpoint", epoch=epoch + 1, path=str(latest))
        dist.barrier()
        ap = evaluate(search, cfg, ddp.module, "fixed", True, True)
        if rank == 0:
            (folder / f"ap-{epoch + 1:03}.json").write_text(
                json.dumps({"epoch": epoch + 1, "AP": ap})
            )


if __name__ == "__mp_main__":
    compat.imports()

if __name__ == "__main__":
    role, worker = sys.argv[1:]
    if role not in ("fixed", "search") or not worker:
        raise ValueError("Expected fixed or search followed by a worker name")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    vendor_ops.init_group(rank, timeout=timedelta(minutes=90))
    assert dist.get_world_size() == 4 and role in ("fixed", "search")
    search = compat.imports()
    cfg = compat.config(search, role, "faster")
    cfg.data.samples_per_gpu = 16
    cfg.test_cfg.rcnn.score_thr = 0.05
    folder = Path(os.environ["PAP_SHARE"]) / role
    folder.mkdir(exist_ok=True)
    dataset = search.build_dataset(cfg.data.train)
    loader = search.build_dataloader(
        dataset,
        16,
        cfg.data.workers_per_gpu,
        dist=True,
        seed=42,
        **vendor_ops.loader_options(True, cfg.data.workers_per_gpu),
    )
    report(
        "setup",
        worker=worker,
        role=role,
        model=cfg.model.type,
        train=len(dataset),
        val=cfg.data.val.ann_file,
        steps=len(loader),
        per_gpu=16,
        batch=64,
        accum=1,
        epochs=cfg.total_epochs,
        lr=cfg.optimizer.lr,
        lr_steps=cfg.lr_config.step,
        device=torch.cuda.get_device_name(rank),
        torch=torch.__version__,
        threshold=cfg.test_cfg.rcnn.score_thr,
    )
    if role == "fixed":
        fixed(search, cfg, loader, rank, folder)
    else:
        from queue_ppo import run

        run(search, cfg, loader, rank, folder, worker, build, train_epoch)
    report("finished", role=role)
    dist.destroy_process_group()
