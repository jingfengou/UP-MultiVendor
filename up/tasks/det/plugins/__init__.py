from functools import partial
from pkgutil import resolve_name

from up.utils.general.registry_factory import (
    BATCH_SAMPLER_REGISTRY,
    HOOK_REGISTRY,
    INFERENCER_REGISTRY,
    MODULE_PROCESS_REGISTRY,
    SEARCH_REGISTRY,
    WARM_LR_REGISTRY,
)

from .detr import *  # noqa
from .faster_rcnn import *  # noqa
from .yolo11 import *  # noqa
from .yolo26 import *  # noqa
from .yolox import *  # noqa


def _build_pap(component, *args, **kwargs):
    """Keep plain detector training independent of the optional PAP plugin."""
    return resolve_name(f"{__name__}.pap.{component}")(*args, **kwargs)


HOOK_REGISTRY.register(
    "pap_candidate_guard", partial(_build_pap, "candidates:CandidateGuard")
)
BATCH_SAMPLER_REGISTRY.register(
    "pap_candidate", partial(_build_pap, "candidates:CandidateBatchSampler")
)
WARM_LR_REGISTRY.register(
    "pap_candidate", partial(_build_pap, "candidates:CandidateWarmup")
)
SEARCH_REGISTRY.register("pap_ppo", partial(_build_pap, "search:PAPSearch"))
INFERENCER_REGISTRY.register("pap", partial(_build_pap, "inference:PAPInference"))
MODULE_PROCESS_REGISTRY.register(
    "pap_rpn_post", partial(_build_pap, "postprocess:PAPRPNPost")
)
MODULE_PROCESS_REGISTRY.register(
    "pap_bbox_post", partial(_build_pap, "postprocess:PAPBboxPost")
)
