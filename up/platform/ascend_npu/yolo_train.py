"""Static Ascend execution of the original YOLO26 MuSGD transform."""

from collections import defaultdict

import torch

from up.utils.general.log_helper import default_logger as logger


class MuonGraph:
    """Capture only the independent matrix transforms, never LR or momentum."""

    def __init__(self, orthogonalize):
        self.orthogonalize = orthogonalize
        self.graph = None
        self.signature = None

    def _run(self, matrices):
        return [self.orthogonalize(matrix) for matrix in matrices]

    def _transform(self):
        from up.tasks.det.plugins.yolo26.utils.musgd import orthogonalize

        if self.orthogonalize is not orthogonalize:
            return self._run(self.inputs)
        import torch_npu

        # Stack only the YOLO26s shapes verified against individual BF16 GEMMs.
        # Transposing or stacking other shapes can change the reduction order.
        batchable = {
            (4, 32),
            (32, 64),
            (32, 288),
            (32, 1152),
            (32, 2304),
            (32, 4608),
            (64, 64),
            (128, 128),
            (256, 256),
            (512, 512),
            (256, 384),
            (64, 128),
            (128, 256),
            (128, 512),
            (80, 128),
        }
        if (
            torch_npu.__version__.split("+")[0] != "2.7.1.post2"
            or torch.npu.get_device_name(self.inputs[0].device) != "Ascend910B2C"
        ):
            batchable.clear()
        groups = defaultdict(list)
        values = []
        transposed = []
        for i, matrix in enumerate(self.inputs):
            x = matrix.bfloat16()
            x /= x.norm() + 1e-7
            flip = x.size(0) > x.size(1)
            values.append(x.T if flip else x)
            transposed.append(flip)
            if tuple(x.shape) in batchable:
                groups[tuple(x.shape)].append(i)
        batches = [indices for indices in groups.values() if len(indices) > 1]
        joined = {i for indices in batches for i in indices}
        singles = [i for i in range(len(values)) if i not in joined]
        work = [values[i] for i in singles]
        work.extend(torch.stack([values[i] for i in indices]) for indices in batches)
        for _ in range(5):
            gram = [x @ x.transpose(-1, -2) for x in work]
            left = torch._foreach_mul(gram, -4.7750)
            right = torch._foreach_mul(gram, 2.0315)
            products = [r @ g for r, g in zip(right, gram, strict=True)]
            polynomial = torch._foreach_add(left, products)
            projections = [p @ x for p, x in zip(polynomial, work, strict=True)]
            work = torch._foreach_add(torch._foreach_mul(work, 3.4445), projections)
        for i, value in zip(singles, work[: len(singles)], strict=True):
            values[i] = value
        for indices, batch in zip(batches, work[len(singles) :], strict=True):
            for i, value in zip(indices, batch.unbind(), strict=True):
                values[i] = value
        return [x.T if flip else x for x, flip in zip(values, transposed, strict=True)]

    def _capture(self, matrices):
        device = matrices[0].device
        self.inputs = [matrix.clone() for matrix in matrices]
        stream = torch.npu.Stream(device=device)
        stream.wait_stream(torch.npu.current_stream(device))
        with torch.npu.stream(stream):
            self._transform()
        torch.npu.current_stream(device).wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            self.outputs = self._transform()
        self.graph = graph

    def __call__(self, matrices):
        if not matrices or any(
            m.device.type != "npu"
            or m.device != matrices[0].device
            or m.dtype != torch.float32
            or m.ndim != 2
            for m in matrices
        ):
            return self._run(matrices)
        signature = [(m.shape, m.device, m.stride()) for m in matrices]
        if self.signature is None:
            self.signature = signature
            try:
                self._capture(matrices)
            except RuntimeError as error:
                logger.warning("Muon NPU capture failed, running eagerly: %s", error)
        if self.graph is None or self.signature != signature:
            return self._run(matrices)
        torch._foreach_copy_(self.inputs, matrices)
        self.graph.replay()
        # MuSGD consumes every result before the next group reuses this workspace.
        return self.outputs

    def prepare_inputs(self, optimizer, group):
        """Group the two Nesterov lerps without changing the BF16 polynomial."""
        if (
            self.graph is None
            or not group["nesterov"]
            or not group["params"]
            or not isinstance(group["momentum"], (int, float))
            or not hasattr(torch, "_foreach_lerp_")
            or not hasattr(torch, "_foreach_lerp")
            or torch.are_deterministic_algorithms_enabled()
        ):
            return None
        import torch_npu

        params = group["params"]
        device = params[0].device
        if (
            device.type != "npu"
            or torch.npu.get_device_name(device) != "Ascend910B2C"
            or torch_npu.__version__.split("+")[0] != "2.7.1.post2"
        ):
            return None
        grads = [p.grad for p in params]
        buffers = [optimizer.state.get(p, {}).get("momentum_buffer") for p in params]
        if any(
            t is None
            or t.device != device
            or t.dtype != torch.float32
            or t.ndim not in (2, 4)
            or t.shape != p.shape
            or not t.is_contiguous()
            for p, g, b in zip(params, grads, buffers, strict=True)
            for t in (g, b)
        ):
            return None
        # Mutate momentum only after all fallback decisions. These are the
        # original two lerps, in order, with the current step's momentum.
        momentum = group["momentum"]
        torch._foreach_lerp_(buffers, grads, 1 - momentum)
        updates = torch._foreach_lerp(grads, buffers, momentum)
        return [x.view(len(x), -1) if x.ndim == 4 else x for x in updates]

    @staticmethod
    def _apply_muon(optimizer, group, transformed):
        # All the 1x1 and square filters of YOLO26s have a unit aspect factor.
        # Keep BF16 results until the original FP32 weight addition, and never
        # move the SGD weight decay ahead of this update.
        params = group["params"]
        if (
            not group["use_muon"]
            or len(params) < 16
            or torch.are_deterministic_algorithms_enabled()
            or torch.npu.get_device_name(params[0].device) != "Ascend910B2C"
            or any(
                p.grad.ndim not in (2, 4)
                or p.grad.size(-2) > p.grad.size(-1)
                or v.dtype != torch.bfloat16
                or v.device != p.device
                or v.numel() != p.numel()
                or not p.is_contiguous()
                for p, v in zip(params, transformed, strict=True)
            )
        ):
            return False
        batches = defaultdict(list)
        for i, (p, u) in enumerate(zip(params, transformed, strict=True)):
            batches[optimizer._lr(group, i)].append((p, u))
        for lr, batch in batches.items():
            weights, values = map(list, zip(*batch, strict=True))
            buf = torch.cat([v.reshape(-1) for v in values]).float()
            pieces = buf.split([w.numel() for w in weights])
            updates = [u.view_as(w) for u, w in zip(pieces, weights, strict=True)]
            torch._foreach_add_(weights, updates, alpha=-(lr * optimizer.muon))
        return True

    @staticmethod
    def step_group(optimizer, group, transformed):
        """Batch only the SGD arithmetic, preserving per-parameter LR and Muon order."""
        params = group["params"]
        if group["use_muon"] and (
            transformed is None or len(params) != len(transformed)
        ):
            return False
        key = "momentum_buffer_SGD" if group["use_muon"] else "momentum_buffer"
        if not params or any(
            p.grad is None
            or p.device.type != "npu"
            or p.dtype != torch.float32
            or p.device != params[0].device
            or p.grad.is_sparse
            or key not in optimizer.state[p]
            for p in params
        ):
            return False
        applied = MuonGraph._apply_muon(optimizer, group, transformed)
        batches = defaultdict(list)
        for i, p in enumerate(params):
            lr = optimizer._lr(group, i)
            if group["use_muon"]:
                if not applied:
                    grad = p.grad
                    update = transformed[i].mul_(
                        max(1, grad.size(-2) / grad.size(-1)) ** 0.5
                    )
                    p.add_(update.reshape_as(p), alpha=-(lr * optimizer.muon))
                lr *= optimizer.sgd
            batches[lr].append((p, p.grad, optimizer.state[p][key]))
        momentum = group["momentum"]
        for lr, batch in batches.items():
            weights, grads, buffers = map(list, zip(*batch, strict=True))
            if group["weight_decay"]:
                grads = torch._foreach_add(grads, weights, alpha=group["weight_decay"])
            torch._foreach_mul_(buffers, momentum)
            torch._foreach_add_(buffers, grads)
            updates = (
                torch._foreach_add(grads, buffers, alpha=momentum)
                if group["nesterov"]
                else buffers
            )
            torch._foreach_add_(weights, updates, alpha=-lr)
        return True


def try_ema(targets, sources, decay):
    if not targets or any(
        t.device.type != "npu" or t.dtype != torch.float32 for t in (*targets, *sources)
    ):
        return False
    # Keep two separate multiplications and one addition as in the reference.
    torch._foreach_mul_(targets, decay)
    torch._foreach_add_(targets, torch._foreach_mul(sources, 1 - decay))
    return True
