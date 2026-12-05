"""Cambricon MLU runtime entry selected by runtime.platform=cambricon_mlu."""

import warnings

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """Use torch_mlu for device management and CNCL for collectives."""

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        """Apply the supported CNNL and MLU matmul policies."""
        options = dict(options or {})
        supported = {"benchmark", "deterministic", "allow_tf32"}
        if legacy_nocudnn or set(options) - supported:
            raise NotImplementedError("Unsupported MLU runtime.dnn option")
        if any(type(value) is not bool for value in options.values()):
            raise ValueError("MLU runtime DNN options must be boolean")
        if not options:
            return

        if options.get("benchmark"):
            warnings.warn(
                "CNNL selects convolution algorithms internally; "
                "runtime.dnn.benchmark=True has no effect on MLU590.",
                RuntimeWarning,
                stacklevel=2,
            )

        import torch

        if "deterministic" in options:
            torch.backends.cnnl.deterministic = options["deterministic"]
        if "allow_tf32" in options:
            enabled = options["allow_tf32"]
            torch.backends.cnnl.allow_tf32 = enabled
            torch.backends.mlu.matmul.allow_tf32 = enabled
