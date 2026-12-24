"""Partition a single host's visible devices among candidate subprocesses."""

import os

from up.runtime.backend import visibility_env


def candidate_devices(platform, num_gpus, workers, gpus_per_candidate, groups=None):
    if min(num_gpus, workers, gpus_per_candidate) < 1:
        raise ValueError("Device and worker counts must be positive")
    name = visibility_env(platform)
    if not name:
        if workers == 1 and not groups and gpus_per_candidate <= num_gpus:
            return [({}, gpus_per_candidate)]
        raise ValueError(f"Register a device visibility variable for {platform}")

    mask = os.environ.get(name)
    visible = (
        [device.strip() for device in mask.split(",")]
        if mask is not None
        else [str(index) for index in range(num_gpus)]
    )
    if len(visible) < num_gpus or not all(visible) or "-1" in visible:
        raise ValueError(f"{name} does not expose the requested {num_gpus} devices")
    visible = visible[:num_gpus]
    if groups:
        key, _, value = groups.partition("=")
        if key != name:
            raise ValueError(f"device_groups must use {name} for {platform}")
        chunks = [[s.strip() for s in row.split(",")] for row in value.split(";")]
        selected = [device for chunk in chunks for device in chunk]
        if not set(selected).issubset(visible):
            raise ValueError("device_groups must be within the --ng visible device set")
    else:
        count = min(workers, num_gpus // gpus_per_candidate)
        if not count:
            raise ValueError("gpus_per_candidate exceeds --ng")
        chunks = [
            visible[i * gpus_per_candidate : (i + 1) * gpus_per_candidate]
            for i in range(count)
        ]
    devices = [device for chunk in chunks for device in chunk]
    if len(set(devices)) != len(devices):
        raise ValueError("Candidate device groups must be disjoint")
    return [({name: ",".join(chunk)}, len(chunk)) for chunk in chunks[:workers]]
