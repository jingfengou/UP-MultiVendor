"""Resolve a search recipe in the parent process before launching any ranks."""

import os
from pkgutil import resolve_name

from up.utils.general.cfg_helper import merge_opts_into_cfg
from up.utils.general.registry_factory import SEARCH_REGISTRY


def build_search(config):
    if not isinstance(config, dict) or "type" not in config:
        raise ValueError("A search recipe requires search.type")
    factory = SEARCH_REGISTRY.get(config["type"])
    if isinstance(factory, str):
        factory = resolve_name(factory)
    return factory(**config.get("kwargs", {}))


def run_search(config, args):
    if args.evaluate or args.phase != "train":
        raise ValueError("Evaluate the exported training YAML, not a search recipe")
    if (
        args.launch != "pytorch"
        or args.num_machines != 1
        or int(os.environ.get("WORLD_SIZE", 1)) > 1
    ):
        raise ValueError("Start search once with python -m up train --ng N on one host")
    if args.num_gpus_per_machine < 1:
        raise ValueError("Search requires --ng >= 1")
    if set(config) != {"base", "search"} or not isinstance(config["base"], dict):
        raise ValueError("A search recipe requires a base mapping and a search section")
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
        raise ValueError("The base recipe cannot start another search")
    search = build_search(merge_opts_into_cfg(search_opts, config["search"]))
    return search.run(base, num_gpus=args.num_gpus_per_machine, port=args.port)
