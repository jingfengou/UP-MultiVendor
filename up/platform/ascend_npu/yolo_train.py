"""Static Ascend execution of the original YOLO26 MuSGD transform."""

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

    def _capture(self, matrices):
        device = matrices[0].device
        self.inputs = [matrix.clone() for matrix in matrices]
        stream = torch.npu.Stream(device=device)
        stream.wait_stream(torch.npu.current_stream(device))
        with torch.npu.stream(stream):
            self._run(self.inputs)
        torch.npu.current_stream(device).wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            self.outputs = self._run(self.inputs)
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


def try_ema(targets, sources, decay):
    if not targets or any(
        t.device.type != "npu" or t.dtype != torch.float32 for t in (*targets, *sources)
    ):
        return False
    # Keep two separate multiplications and one addition as in the reference.
    torch._foreach_mul_(targets, decay)
    torch._foreach_add_(targets, torch._foreach_mul(sources, 1 - decay))
    return True
