"""Register Faster R-CNN components without importing search tools or vendor SDKs."""

from .heads import BboxFC, BboxFCPre, NaiveRPN  # noqa: F401
from .postprocess import BboxPost, RPNPost  # noqa: F401
