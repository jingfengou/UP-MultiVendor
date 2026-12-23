from up.utils.general.registry_factory import SEARCH_REGISTRY

from .detr import *  # noqa
from .faster_rcnn import *  # noqa
from .yolo11 import *  # noqa
from .yolo26 import *  # noqa
from .yolox import *  # noqa

# Resolve the optional plugin only for a search recipe.
SEARCH_REGISTRY.register("pap_ppo", __name__ + ".pap.search:PAPSearch")
