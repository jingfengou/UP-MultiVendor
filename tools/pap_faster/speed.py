"""Four-rank COCO timings. Optionally keep detector weights for eval replay."""

import argparse
import gc
import json
import math
import os
import random
from contextlib import nullcontext
from time import perf_counter as clock

import compat
import numpy as np
import torch
import torch.distributed as dist
import vendor_ops
from torch.nn.parallel import DistributedDataParallel


def report(event, **fields):
    if dist.get_rank() == 0:
        print("MEASURE", json.dumps(dict(event=event, **fields)), flush=True)


def sync():
    torch.cuda.synchronize()
    dist.barrier()
    return clock()


def choose(search, cfg, heads):
    mu = torch.tensor(cfg.mu, device="cuda")
    sigma = torch.tensor(cfg.sigma, device="cuda")
    actions = search.TruncatedNormal(mu, sigma, 0.0, 1.0).sample(cfg.num_samples)
    dist.broadcast(actions, 0)
    n = len(heads)
    assert actions.shape == (8, 41 * n)
    points = search.Parametrized_AP_Loss.convert_theta_coordinate(
        None, actions[:1, :-n].view(1, 5 * n, 8)
    )[0]
    for i, head in enumerate(heads):
        head.ctrl_points = points[5 * i : 5 * (i + 1)]
        # Both published heads read reg_weight, not search.py's grad_scale.
        head.reg_weight = 10 ** (2 * actions[0, i - n].item() - 1)
    # Isolate compute cost only. Dummy advantages must not drive detector training.
    logits = mu.logit().requires_grad_()
    advantages = torch.linspace(-0.01, 0.01, len(actions), device="cuda")
    start = sync()
    search.argmax(logits, sigma, sigma * 39 / 40, actions, advantages, cfg, 0)
    elapsed = sync() - start
    assert torch.isfinite(logits).all() and (logits.sigmoid() - mu).abs().max() > 0
    report(
        "ppo_compute_only",
        seconds=elapsed,
        updates=cfg.update_per_sample,
        samples=len(actions),
        input="synthetic_advantages",
        action=actions[0].tolist(),
    )


def check_grad(head):
    import importlib

    GradScale = importlib.import_module(type(head).__module__).GradScale
    assert head.ctrl_points.shape == (5, 12)
    a, b = [torch.ones(1, device="cuda", requires_grad=True) for _ in range(2)]
    x, y = GradScale.apply(a, b, head.reg_weight)
    (x + y).sum().backward()
    assert a.grad.item() == 1 and math.isclose(
        b.grad.item(), head.reg_weight, rel_tol=1e-6
    )
    report(
        "grad",
        head=type(head).__name__,
        weight=head.reg_weight,
        cls=a.grad.item(),
        reg=b.grad.item(),
    )


@torch.no_grad()
def evaluate(search, cfg, net, mode, profile=False, prefix_nms=False):
    dataset = search.build_dataset(cfg.data.val, dict(test_mode=True))
    loader = search.build_dataloader(
        dataset, 1, 4, dist=True, shuffle=False, **vendor_ops.loader_options(False, 4)
    )
    vendor_ops.install(cfg, training=False)
    net.eval()
    results = []
    if profile:
        from eval_probe import EvalProbe

        probe = EvalProbe(net, prefix_nms)
        probe.install()
    start = sync()
    prev = start
    for i, batch in enumerate(loader):
        loaded = clock()
        x = batch["img"][0].cuda()
        assert x.ndim == 4 and len(x) == 1
        meta = batch["img_metas"][0].data[0]
        ready = clock()
        results.append(net(img=[x], img_metas=[meta], return_loss=False, rescale=True))
        end = clock()
        if profile:
            probe.record(loaded - prev, ready - loaded, end - ready)
        prev = clock()
        if (i + 1) % 500 == 0:
            report(
                "eval_progress", mode=mode, images=(i + 1) * 4, seconds=clock() - start
            )
    infer = sync()
    if profile:
        probe.finish(results)
    score_start = sync()
    ap = None
    parts = [None] * 4 if dist.get_rank() == 0 else None
    vendor_ops.gather(results, parts)
    if dist.get_rank() == 0:
        ordered = [item for group in zip(*parts) for item in group][: len(dataset)]
        assert len(ordered) == len(dataset) == 5000
        boxes = sum(len(d) for item in ordered for d in item)
        metrics = dataset.evaluate(ordered) if boxes else {}
        ap = metrics["bbox_mAP"] if boxes else 0.0
        report(
            "eval",
            mode=mode,
            images=len(ordered),
            boxes=boxes,
            AP=ap,
            infer_s=infer - start,
            total_s=infer - start + (clock() - score_start),
            threshold=cfg.test_cfg.get("rcnn", cfg.test_cfg).score_thr,
        )
    dist.barrier()
    return ap


def measure(args, search, mode, rank):
    random.seed(42 + rank)
    np.random.seed(42 + rank)
    torch.manual_seed(42 + rank)
    cfg = compat.config(search, mode, args.model)
    vendor_ops.install(cfg, search=mode == "search")
    assert cfg.data.samples_per_gpu == 8 and cfg.optimizer.lr == (
        0.024 if args.model == "faster" else 0.016
    )
    cfg.data.samples_per_gpu = args.per_gpu
    micro_batch = dist.get_world_size() * args.per_gpu
    accum = 64 // micro_batch
    assert micro_batch * accum == 64
    start = sync()
    net = search.build_detector(
        cfg.model, train_cfg=cfg.train_cfg, test_cfg=cfg.test_cfg
    ).cuda()
    opt = search.build_optimizer(net, cfg.optimizer)
    lr = search.utils.WarmUpScheduler(opt, cfg)
    ddp = DistributedDataParallel(net, device_ids=[rank], broadcast_buffers=False)
    report("init", mode=mode, model=cfg.model.type, seconds=sync() - start)
    if args.model == "faster":
        heads = [net.rpn_head, net.roi_head.bbox_head]
        weights = [heads[0].rpn_reg.weight, heads[1].fc_reg.weight]
        roi = net.roi_head.bbox_roi_extractor.roi_layers[0]
        x = torch.arange(64.0, device="cuda").view(1, 1, 8, 8).requires_grad_()
        y = roi(x, x.new_tensor([[0.0, 0.0, 0.0, 28.0, 28.0]]))
        torch.testing.assert_close(y, x[:, :, :7, :7])
        y.sum().backward()
        torch.testing.assert_close(x.grad.sum(), x.new_tensor(49.0))
        report(
            "roi_ok", aligned=roi.aligned, size=roi.out_size, sampling=roi.sample_num
        )
    else:
        heads = [net.bbox_head]
        weights = [net.bbox_head.retina_reg.weight]
    if mode == "search":
        choose(search, cfg, heads)
    for head in heads:
        check_grad(head)
    if args.replay:
        net.load_state_dict(
            torch.load(args.replay, map_location="cpu", weights_only=True)
        )
        report("replay", path=args.replay, prefix_nms=args.prefix_nms)
        evaluate(search, cfg, net, mode, args.profile_eval, args.prefix_nms)
        return
    dataset = search.build_dataset(cfg.data.train)
    loader = search.build_dataloader(
        dataset,
        args.per_gpu,
        cfg.data.workers_per_gpu,
        dist=True,
        seed=42,
        **vendor_ops.loader_options(True, cfg.data.workers_per_gpu),
    )
    steps = min(len(loader), args.steps or len(loader))
    assert steps > args.warmup and args.warmup % accum == 0
    assert steps == len(loader) or steps % accum == 0
    report(
        "setup",
        mode=mode,
        train_images=len(dataset),
        batches=len(loader),
        steps=steps,
        per_gpu=args.per_gpu,
        accum=accum,
        updates=math.ceil(len(loader) / accum),
        workers=cfg.data.workers_per_gpu,
    )
    ddp.train()
    torch.cuda.reset_peak_memory_stats()
    begin = sync()
    iterator = iter(loader)
    wait = 0.0
    first = [w.detach().clone() for w in weights]
    for i in range(steps):
        t = clock()
        data = next(iterator)
        wait += clock() - t
        if i == 0:
            assert data["img"].data[0].shape[0] == args.per_gpu
        if i % accum == 0:
            opt.zero_grad(set_to_none=True)
            lr.step(i // accum, 0)
        update = (i + 1) % accum == 0 or i == len(loader) - 1
        with nullcontext() if update else ddp.no_sync():
            out = ddp(
                img=data["img"].data[0].cuda(),
                img_metas=data["img_metas"].data[0],
                gt_bboxes=[b.cuda() for b in data["gt_bboxes"].data[0]],
                gt_labels=[b.cuda() for b in data["gt_labels"].data[0]],
            )
            loss, logs = net._parse_losses(out)
            if not math.isfinite(logs["loss"]):
                raise ValueError(f"non-finite loss at {i}")
            group_size = min(accum, len(loader) - (i // accum * accum))
            (loss if group_size == 1 else loss / group_size).backward()
        if update:
            opt.step()
            if vendor_ops.after_step is not None:
                vendor_ops.after_step(i + 1, steps)
        step = i + 1
        if step == args.warmup:
            for old, w in zip(first, weights):
                assert torch.isfinite(w).all() and (old != w).any()
            start = sync()
            wait = 0.0
            report(
                "warmup",
                mode=mode,
                seconds=start - begin,
                steps=step,
                loss=logs["loss"],
            )
        elif step > args.warmup and (step % 40 == 0 or step == steps):
            elapsed = sync() - start
            mem = torch.tensor(torch.cuda.max_memory_allocated(), device="cuda")
            dist.all_reduce(mem, op=dist.ReduceOp.MAX)
            dt = elapsed / (step - args.warmup)
            report(
                "train",
                mode=mode,
                steps=step,
                measured=step - args.warmup,
                seconds=elapsed,
                batch_s=dt,
                images_s=micro_batch / dt,
                epoch_s=dt * len(loader),
                wall_s=clock() - begin,
                optimizer_steps=math.ceil(step / accum),
                data_wait_rank0_s=wait,
                peak_GiB=mem.item() / 2**30,
                lr=opt.param_groups[0]["lr"],
                loss=logs["loss"],
            )
    del iterator, loader, dataset
    if args.snapshot and rank == 0:
        with open(args.snapshot, "xb") as target:
            torch.save(net.state_dict(), target)
        report("snapshot", path=args.snapshot)
    dist.barrier()
    if args.evaluate:
        evaluate(search, cfg, net, mode, args.profile_eval)


if __name__ == "__mp_main__":
    compat.imports()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["retina", "faster"], default="retina")
    parser.add_argument("--per-gpu", type=int, choices=[4, 8, 16], default=8)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--modes", nargs="+", choices=["search", "fixed"], default=["search", "fixed"]
    )
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--profile-eval", action="store_true")
    parser.add_argument("--prefix-nms", action="store_true")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--snapshot")
    weights.add_argument("--replay")
    args = parser.parse_args()
    if args.prefix_nms and not (args.replay and args.profile_eval):
        parser.error("--prefix-nms requires --replay and --profile-eval")
    if args.snapshot or args.replay or args.profile_eval:
        assert args.model == "faster" and args.modes == ["search"] and args.evaluate
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    vendor_ops.init_group(rank)
    assert dist.get_world_size() == 4
    search = compat.imports()
    report(
        "start",
        device=torch.cuda.get_device_name(rank),
        torch=torch.__version__,
        conv_tf32=torch.backends.cudnn.allow_tf32,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
    )
    for mode in args.modes:
        measure(args, search, mode, rank)
        gc.collect()
        torch.cuda.empty_cache()
    report("finished")
    dist.destroy_process_group()
