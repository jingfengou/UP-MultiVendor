"""沐曦 MACA PyTorch 运行时。"""

from importlib.util import find_spec

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """MACA PyTorch 提供 CUDA 兼容的设备接口。"""

    @property
    def is_c500(self):
        return "C500" in self.module.get_device_name(self.device)

    @property
    def use_fused_inference(self):
        return self.purpose == "inference" and self.is_c500

    @property
    def overlap_yolo_cache(self):
        return self.is_c500

    @property
    def use_sparse_yolo_targets(self):
        return self.is_c500

    @property
    def yolo_kernels(self):
        if self.is_c500 and find_spec(__package__ + "._fusion") is not None:
            from . import _fusion

            return _fusion
        return None

    def build_muon_transform(self, orthogonalize):
        if self.is_c500:
            from .muon import MuonGraph

            return MuonGraph(orthogonalize)
        return None

    def optimize_model(self, model):
        if (
            self.use_fused_inference
            and not model.training
            and any(
                hasattr(head, "predictor") or hasattr(head, "test_predictor")
                for head in model.modules()
            )
        ):
            from .detection import optimize_detection

            optimize_detection(model, self.native_ops)

        if self.is_c500 and find_spec(__package__ + "._fusion") is not None:
            from .detr import optimize_detr
            from .yolo26 import optimize_yolo_model

            optimize_detr(model)
            optimize_yolo_model(model, self.purpose == "training")
            if self.purpose == "training":
                from .resnet_train import optimize_resnet_training

                optimize_resnet_training(model)

    def optimize_train_loader(self, loader):
        if self.is_c500 and self.purpose == "training":
            from .classification import overlap_reads

            overlap_reads(getattr(loader, "loader", loader))

    def build_prediction_writer(self, engine):
        if self.use_fused_inference and find_spec(__package__ + "._fusion") is not None:
            from .records import build_writer

            return build_writer(engine)
        return None

    def build_detr_batch(self, transform, *, training=False):
        if self.is_c500 and find_spec(__package__ + "._fusion") is not None:
            from .detr import build_detr_batch

            return build_detr_batch(transform, self.device, training=training)
        return None

    def optimize_fused_inference(self, module, *, options=None):
        from .resnet import optimize_resnet

        optimize_resnet(module)

        from .yolo26 import optimize_yolo26

        optimize_yolo26(
            module, pointwise_gemm=(options or {}).get("pointwise_gemm", False)
        )
