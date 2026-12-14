"""Time the original PAP validation path, without synchronizing each operator."""

import hashlib
import json
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist


class EvalProbe:
    def __init__(self, net, prefix_nms=False):
        self.net = net
        self.prefix_nms = prefix_nms
        if prefix_nms:
            assert net.test_cfg.rcnn.nms.iou_thr == 0.5
            assert net.test_cfg.rpn.nms_thr == 0.7
            self.limit = net.test_cfg.rcnn.max_per_img
            assert self.limit > 0
        self.rows = []
        self.events = []
        self.pending = {}
        self.restore = []

    def _roi_prefix(self, nms, dets, threshold):
        # Offsets for per-class NMS have already been computed on the full set.
        # Keep all ties in input order. Lower scores cannot suppress earlier hits.
        size = 1024
        scores = dets[:, 4]
        ordered = scores.sort(descending=True).values
        while size < len(dets):
            ids = (scores >= ordered[size - 1]).nonzero().flatten()
            keep = nms(dets[ids], threshold)
            if len(keep) >= self.limit or len(ids) == len(dets):
                self.pending["prefix_size"] = len(ids)
                return ids[keep[: self.limit]]
            size *= 4
        self.pending["prefix_size"] = len(dets)
        return nms(dets, threshold)[: self.limit]

    def install(self):
        from mmdet.ops.nms import nms_ext

        def watch(obj, attr, name):
            original = getattr(obj, attr)
            self.restore.append((obj, attr, original))

            def timed(*args, **kwargs):
                part = name
                if part == "nms":
                    part = "rpn_nms" if args[1] == 0.7 else "roi_nms"
                    self.pending[part + "_in"] = len(args[0])
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                before = perf_counter()
                if part == "roi_nms" and self.prefix_nms:
                    out = self._roi_prefix(original, *args, **kwargs)
                else:
                    out = original(*args, **kwargs)
                self.pending[part + "_host"] = (perf_counter() - before) * 1000
                end.record()
                self.events.append((self.pending, part, start, end))
                if name == "nms":
                    self.pending[part + "_out"] = len(out)
                return out

            setattr(obj, attr, timed)

        watch(self.net, "extract_feat", "features")
        watch(self.net.rpn_head, "simple_test_rpn", "rpn")
        watch(self.net.roi_head, "simple_test", "roi")
        watch(nms_ext, "nms", "nms")

    def record(self, wait, copy, forward):
        self.pending.update(wait=wait * 1000, copy=copy * 1000, forward=forward * 1000)
        self.rows.append(self.pending)
        self.pending = {}

    def finish(self, results):
        for obj, attr, fn in self.restore:
            setattr(obj, attr, fn)
        for row, name, start, end in self.events:
            row[name] = start.elapsed_time(end)
        # RPN and RoI totals each include their own NMS. Times in ms/image.
        summary = {}
        for key in sorted({k for row in self.rows for k in row}):
            values = np.array([row.get(key, 0) for row in self.rows])
            summary[key] = [
                round(float(x), 3)
                for x in (values.mean(), np.median(values), np.percentile(values, 95))
            ]
        # Include class boundaries and image order, not just aggregate AP.
        digest = hashlib.sha256()
        for image in results:
            for boxes in image:
                digest.update(len(boxes).to_bytes(4, "little"))
                digest.update(boxes.tobytes())
        summary["sha256"] = digest.hexdigest()
        bins = {}
        for row in self.rows:
            lower = row.get("roi_nms_in", 0) // 10000 * 10000
            bins.setdefault(lower, []).append(row.get("roi_nms", 0))
        summary["roi_nms_by_10k"] = {
            k: [len(v), round(float(np.mean(v)), 3)] for k, v in sorted(bins.items())
        }
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, summary)
        if dist.get_rank() == 0:
            print(
                "PROFILE",
                json.dumps({"columns": ["mean", "median", "p95"], "ranks": reports}),
                flush=True,
            )
