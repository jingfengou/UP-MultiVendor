"""沐曦 MACA PyTorch 运行时。"""

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """MACA PyTorch 提供 CUDA 兼容的设备接口。"""

    @property
    def use_fused_inference(self):
        return self.purpose == "inference" and "C500" in self.module.get_device_name(
            self.device
        )

    def optimize_fused_inference(self, module):
        from .resnet import optimize_resnet

        optimize_resnet(module)

        from .yolo26 import optimize_yolo26

        optimize_yolo26(module)
