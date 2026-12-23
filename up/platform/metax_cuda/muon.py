"""Replay independent Muon Newton-Schulz iterations on C500."""

from importlib.util import find_spec

import torch

from up.utils.general.log_helper import default_logger as logger


def _orthogonalize_many(xs):
    # Preserve the original per-matrix BF16 products and independent norms.
    transpose = [x.size(0) > x.size(1) for x in xs]
    matrices = [x.bfloat16() for x in xs]
    for x in matrices:
        x /= x.norm() + 1e-7
    matrices = [x.T if t else x for x, t in zip(matrices, transpose, strict=True)]
    for _ in range(5):
        gram = [x @ x.T for x in matrices]
        left = torch._foreach_mul(gram, -4.7750)
        right = torch._foreach_mul(gram, 2.0315)
        second = [u @ v for u, v in zip(right, gram, strict=True)]
        polynomial = torch._foreach_add(left, second)
        scaled = torch._foreach_mul(matrices, 3.4445)
        product = [u @ v for u, v in zip(polynomial, matrices, strict=True)]
        matrices = torch._foreach_add(scaled, product)
    return [x.T if t else x for x, t in zip(matrices, transpose, strict=True)]


class _MuonWorkspace:
    """Keep independent BF16 matrix products and reuse their fixed shapes."""

    def __init__(self, inputs, polynomial):
        self.polynomial = polynomial
        self.transpose = [x.size(0) > x.size(1) for x in inputs]
        self.buffers = [torch.empty_like(x, dtype=torch.bfloat16) for x in inputs]
        self.x = [
            x.T if t else x for x, t in zip(self.buffers, self.transpose, strict=True)
        ]
        self.gram = [x.new_empty((len(x), len(x))) for x in self.x]
        self.right = [torch.empty_like(a) for a in self.gram]
        self.second = [torch.empty_like(a) for a in self.gram]
        self.product = [x.new_empty(x.size()) for x in self.x]

    def __call__(self, inputs):
        for buf, src in zip(self.buffers, inputs, strict=True):
            buf.copy_(src)
            buf /= buf.norm() + 1e-7
        for _ in range(5):
            for x, g in zip(self.x, self.gram, strict=True):
                torch.mm(x, x.T, out=g)
            self.polynomial(self.right, self.gram, 2.0315, False)
            for a, b, y in zip(self.right, self.gram, self.second, strict=True):
                torch.mm(a, b, out=y)
            self.polynomial(self.gram, self.second, -4.7750, True)
            for a, b, y in zip(self.gram, self.x, self.product, strict=True):
                torch.mm(a, b, out=y)
            self.polynomial(self.x, self.product, 3.4445, True)
        return self.buffers


def _workspace(inputs):
    if (
        find_spec(__package__ + "._fusion") is not None
        and all(m.is_contiguous() and 0 < m.numel() < 2**31 for m in inputs)
        and not torch.is_grad_enabled()
    ):
        from . import _fusion

        if hasattr(_fusion, "muon_poly_"):
            return _MuonWorkspace(inputs, _fusion.muon_poly_)
    return _orthogonalize_many


class MuonGraph:
    """Keep each BF16 matrix product separate to match the eager update."""

    def __init__(self, orthogonalize):
        self.orthogonalize = orthogonalize
        self.graph = None
        self.attempted = False

    def __call__(self, matrices):
        if (
            not matrices
            or not matrices[0].is_cuda
            or any(x.dim() != 2 or x.dtype != torch.float32 for x in matrices)
            or torch.cuda.is_current_stream_capturing()
        ):
            return [self.orthogonalize(m) for m in matrices]
        signature = [(m.device, m.shape, m.stride(), m.dtype) for m in matrices]
        if not self.attempted:
            self.attempted = True
            try:
                self._capture(matrices)
                self.signature = signature
            except RuntimeError as error:
                logger.warning("MetaX Muon graph capture failed: %s", error)
        if self.graph is None or self.signature != signature:
            return [self.orthogonalize(m) for m in matrices]
        if matrices is not self.inputs:
            for static, current in zip(self.inputs, matrices, strict=True):
                static.copy_(current)
        self.graph.replay()
        return self.outputs

    def prepare_inputs(self, optimizer, group):
        if (
            self.graph is None
            or not isinstance(self.transform, _MuonWorkspace)
            or not group["nesterov"]
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        from . import _fusion

        params = group["params"]
        gradients = [p.grad for p in params]
        buffers = [optimizer.state.get(p, {}).get("momentum_buffer") for p in params]
        if (
            any(g is None for g in gradients)
            or any(b is None for b in buffers)
            or not hasattr(_fusion, "try_muon_input")
        ):
            return None
        if _fusion.try_muon_input(self.inputs, gradients, buffers, group["momentum"]):
            return self.inputs
        return None

    @staticmethod
    def step_group(optimizer, group, transformed):
        """Finish the Nesterov update once all optimizer state is initialized."""
        if not group["nesterov"] or find_spec(__package__ + "._fusion") is None:
            return False
        if group["use_muon"] and (
            transformed is None or len(transformed) != len(group["params"])
        ):
            return False
        from . import _fusion

        params = group["params"]
        key = "momentum_buffer_SGD" if group["use_muon"] else "momentum_buffer"
        if any(p.grad is None or key not in optimizer.state[p] for p in params):
            return False
        return _fusion.try_sgd(
            params,
            [p.grad for p in params],
            [optimizer.state[p][key] for p in params],
            transformed or [],
            [optimizer._lr(group, i) for i in range(len(params))],
            optimizer.muon,
            optimizer.sgd,
            group["momentum"],
            group["weight_decay"],
        )

    def _capture(self, matrices):
        inputs = [m.clone() for m in matrices]
        device = matrices[0].device
        transform = _workspace(inputs)
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            transform(inputs)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # The DataLoader pinning thread must remain free to allocate host memory.
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            outputs = transform(inputs)
        self.transform = transform
        self.inputs, self.outputs, self.graph = inputs, outputs, graph
