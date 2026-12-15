"""Run one four-card C500 candidate per process group in a staged PAP copy."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

TRANSFER_ERRORS = (
    "submitWriteMemory failed",
    "submitReadMemory failed",
    "failed to pin a resource",
    "Failed to lock memory to pool",
)


def run_candidate(queue):
    # Keep rewards invisible to PPO until all ranks exit and MACA logs are drained.
    with tempfile.TemporaryDirectory(dir=queue) as tmp:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            "live.py",
            "search",
            "leader",
        ]
        env = dict(os.environ, PAP_PENDING_REWARDS=tmp, PYTHONUNBUFFERED="1")
        failed = False
        with subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                failed |= any(marker in line for marker in TRANSFER_ERRORS)
        if failed or proc.returncode:
            raise RuntimeError("C500 transfer or worker failure; no reward published")
        rewards = list(Path(tmp).glob("round-*/reward-*.json"))
        if not rewards and (queue / "sample_theta.npy").exists():
            return
        if len(rewards) != 1:
            raise RuntimeError("Expected one completed PAP candidate")
        reward = rewards[0]
        # Same filesystem, atomic publication without replacing prior results.
        os.link(reward, queue / reward.parent.name / reward.name)


if __name__ == "__main__":
    import fcntl

    queue = Path(os.environ["PAP_SHARE"]).resolve() / "search"
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / "leader.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (queue / "sample_theta.npy").exists():
            run_candidate(queue)
