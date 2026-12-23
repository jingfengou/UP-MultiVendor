"""Resolve a search recipe in the parent process before launching any ranks."""

import os

from up.utils.general.cfg_helper import merge_opts_into_cfg
from up.utils.general.registry_factory import SEARCH_REGISTRY

build_search = SEARCH_REGISTRY.build


def run_search(config, args):
    if args.evaluate or args.phase != "train":
        raise ValueError("Evaluate the exported training YAML, not a search recipe")
    if (
        args.launch != "pytorch"
        or args.num_machines != 1
        or int(os.environ.get("WORLD_SIZE", 1)) > 1
    ):
        raise ValueError("Start search once with python -m up train --ng N on one host")
    # Keep regular UP overrides (e.g. runtime.platform) on the included model.
    base_opts, search_opts = [], []
    opts = args.opts or []
    for key, value in zip(opts[::2], opts[1::2], strict=True):
        if key.startswith("search."):
            search_opts.extend((key.removeprefix("search."), value))
        else:
            base_opts.extend((key.removeprefix("base."), value))
    base = merge_opts_into_cfg(base_opts, config["base"])
    if "search" in base:
        raise ValueError("A candidate recipe cannot start a second search")
    search = build_search(merge_opts_into_cfg(search_opts, config["search"]))
    return search.run(base, args)
