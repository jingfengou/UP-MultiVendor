"""CUDA Graph replay for standalone YOLO26 detection on MetaX."""

import torch

from up.tasks.det.plugins.yolo26.models.model import YOLO26ForUP
from up.utils.general.log_helper import default_logger as logger


class GraphPrediction:
    def __init__(self, network, head):
        self.network = network
        self.head = head
        self.predict = network.predict
        self.capture_attempted = False
        self.graph = None

    def __call__(self, image):
        if (
            self.network.training
            or torch.is_grad_enabled()
            or not image.is_cuda
            or torch.cuda.is_current_stream_capturing()
        ):
            return self.predict(image)
        if not self.capture_attempted:
            self.capture_attempted = True
            try:
                self.capture(image)
            except RuntimeError as error:
                logger.warning("MetaX YOLO26 CUDA Graph capture failed: %s", error)
        if self.graph is None or self.signature(image) != self.signature(self.input):
            return self.predict(image)
        self.input.copy_(image)
        self.graph.replay()
        return self.output.clone()

    @staticmethod
    def signature(image):
        return image.shape, image.stride(), image.dtype, image.device

    def capture(self, image):
        self.input = image.clone(memory_format=torch.preserve_format)
        stream = torch.cuda.Stream(device=image.device)
        current = torch.cuda.current_stream(image.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.predict(self.input)
        current.wait_stream(stream)
        # Keep the captured shape's anchors alive when an eager batch changes them.
        self.anchors = self.head.anchors, self.head.strides
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.output = self.predict(self.input)
        self.graph = graph


def optimize_yolo26(module):
    if not isinstance(module, YOLO26ForUP) or module.task != "detect":
        return
    network = module.network
    head = network.model[-1]
    head.export = True
    network.predict = GraphPrediction(network, head)
