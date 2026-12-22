"""Replay independent Muon Newton-Schulz iterations on C500."""

import torch

from up.utils.general.log_helper import default_logger as logger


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
        for static, current in zip(self.inputs, matrices, strict=True):
            static.copy_(current)
        self.graph.replay()
        return self.outputs

    def _capture(self, matrices):
        inputs = [m.clone() for m in matrices]
        device = matrices[0].device
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for matrix in inputs:
                self.orthogonalize(matrix)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # The DataLoader pinning thread must remain free to allocate host memory.
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            outputs = [self.orthogonalize(m) for m in inputs]
        self.inputs, self.outputs, self.graph = inputs, outputs, graph
