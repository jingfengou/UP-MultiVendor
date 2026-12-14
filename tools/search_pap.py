"""Search PAP with independent one-epoch UP jobs, without touching COCO val2017."""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from up.utils.general.registry_factory import SEARCH_POLICY_REGISTRY


def decode(action):
    # Each coordinate is a fraction of the distance remaining to (1, 1).
    points = action[:-1].reshape(5, 4, 2).double()
    start = points.new_zeros(5, 1, 2)
    inner = 1 - (1 - points).cumprod(dim=1)
    curves = torch.cat((start, inner, start + 1), dim=1).flatten(1).float()
    return {
        "ctrl_points": curves.tolist(),
        "reg_weight": 10 ** (2 * action[-1].item() - 1),
    }


def split_train(coco, destination, seed, holdout=5000, pilot=False):
    with (coco / "annotations/instances_train2017.json").open() as f:
        source = json.load(f)
    ids = sorted(image["id"] for image in source["images"])
    if not 0 < holdout < len(ids):
        raise ValueError("Need non-empty train and reward splits")
    rng = random.Random(seed)
    held_out = rng.sample(ids, holdout)
    train = sorted(set(ids).difference(held_out))
    if pilot:
        # A pilot cannot train on any of the full search's reward images.
        train = rng.sample(train, 1024)
        held_out = held_out[:512]
    splits = {"train": train, "val": held_out}
    (destination / "annotations").mkdir(parents=True)
    for phase, image_ids in splits.items():
        selected = set(image_ids)
        (destination / f"{phase}2017").symlink_to(
            coco / "train2017", target_is_directory=True
        )
        subset = dict(source)
        for key, field in (("images", "id"), ("annotations", "image_id")):
            subset[key] = [row for row in source[key] if row[field] in selected]
        with (destination / f"annotations/instances_{phase}2017.json").open("w") as f:
            json.dump(subset, f)
    return splits


def save_record(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def trial(config, action, split, log_path):
    with TemporaryDirectory(dir=log_path.parent) as tmp:
        work = Path(tmp)
        if config["dataset"]["builder_type"] == "pap_retina_coco":
            config["net"][-1]["kwargs"]["strategy"] = decode(action)
            config["dataset"].update(coco_path=str(split), search=True)
            config["trainer"]["lr_scheduler"]["kwargs"].update(
                search=True, milestones=[]
            )
            config["hooks"] = []
        else:
            kwargs = config["net"][0]["kwargs"]
            kwargs["num_feature_levels"] = 1
            kwargs["loss"] = {"type": "parameterized_ap", "kwargs": decode(action)}
            config["dataset"]["args"]["coco_path"] = str(split)
            config["hooks"] = [{"type": "detr_accumulate"}]
        config["saver"].update(
            save_dir=str(work / "ckpt"), results_dir=str(work / "results")
        )
        config["trainer"].update(run_epochs=1, save_start=2)
        path = work / "proxy.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        with log_path.open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "up",
                    "train",
                    "--config",
                    str(path),
                    "--ng",
                    str(config["runtime"]["expected_world_size"]),
                    "--launch",
                    "pytorch",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "COCO_ROOT": str(split)},
            )
        # BaseRunner emits the evaluator's JSON after 'begin evaluate'.
        _, marker, text = log_path.read_text().rpartition("begin evaluate")
        if not marker:
            raise RuntimeError(f"No COCO evaluation in {log_path}")
        start = text.rfind('"bbox.AP":')
        if start < 0:
            raise RuntimeError(f"No bbox.AP in {log_path}")
        metrics, _ = json.JSONDecoder().raw_decode(text[text.rindex("{", 0, start) :])
        return metrics["bbox.AP"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["detr", "retinanet"], default="detr")
    parser.add_argument(
        "--stop-after-round", type=int, help="Absolute number of completed PPO rounds"
    )
    parser.add_argument("--ng", type=int, choices=[1, 2, 4, 8], default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run the first two schedule steps with 2 candidates and 1024/512 train/reward images",
    )
    parser.add_argument(
        "--max-new-trials",
        type=int,
        help="Pause after this many new candidates; reuse the output directory to resume",
    )
    args = parser.parse_args()
    if args.max_new_trials is not None and args.max_new_trials < 1:
        parser.error("--max-new-trials must be positive")
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    retina = args.model == "retinanet"
    cfg_path = (
        "retina/retinanet_r50_pap.yaml" if retina else "detr/deformable_detr_r50.yaml"
    )
    config = yaml.safe_load((Path("configs/det") / cfg_path).read_text())
    if retina:
        config["dataset"]["seed"] = args.seed
    config["runtime"].update(expected_world_size=args.ng, random_seed=args.seed)
    config["dataset"]["train"]["accumulate"] = 8 // args.ng
    policy = SEARCH_POLICY_REGISTRY.build(
        {
            "type": "truncated_ppo2",
            "kwargs": {
                "mean": [0.2, 0.2, 0.25, 0.25, 0.3333, 0.3333, 0.5, 0.5] * 5 + [0.5],
                "samples": 2 if args.pilot else 8,
            },
        }
    )
    torch.manual_seed(args.seed)
    coco = Path(os.environ["COCO_ROOT"]).resolve()
    recipe = {"seed": args.seed, "ng": args.ng, "coco": str(coco)}
    if retina:
        recipe.update(model=args.model, version=1, apply_reg_weight=True)
    if args.pilot:
        recipe.update(pilot=True, rounds=2, samples=2, train=1024, reward=512)
    manifest = root / "search.json"
    if manifest.exists() and json.loads(manifest.read_text()) != recipe:
        raise ValueError("Output directory belongs to a different experiment")
    save_record(manifest, recipe)
    best = -1
    completed = 0
    with TemporaryDirectory(dir=root) as tmp:
        split = Path(tmp) / "proxy"
        splits = split_train(coco, split, args.seed, pilot=args.pilot)
        split_path = root / "split.json"
        if split_path.exists() and json.loads(split_path.read_text()) != splits:
            raise ValueError("COCO split changed while replaying search")
        save_record(split_path, splits)
        rounds = 2 if args.pilot else policy.rounds
        if args.stop_after_round is not None:
            if not 1 <= args.stop_after_round <= rounds:
                raise ValueError("Invalid stop round")
            rounds = args.stop_after_round
        for i in range(rounds):
            before = policy.logits.detach().sigmoid()
            sigma = policy.sigma
            actions = policy.sample()
            rewards = []
            for j, action in enumerate(actions):
                path = root / f"trial-{i:02d}-{j}.json"
                if path.exists():
                    record = json.loads(path.read_text())
                    if record["action"] != action.tolist():
                        raise ValueError("Action mismatch while replaying search")
                    score = record["ap"]
                else:
                    if completed == args.max_new_trials:
                        print(
                            f"Paused before {path.stem}; rerun with the same output to resume",
                            flush=True,
                        )
                        return
                    print(f"Starting {path.stem}", flush=True)
                    score = trial(config, action, split, path.with_suffix(".log"))
                    if not 0 <= score <= 1:
                        raise ValueError(f"Invalid COCO AP: {score}")
                    save_record(path, {"action": action.tolist(), "ap": score})
                    completed += 1
                print(f"{path.stem} bbox.AP={score:.10g}", flush=True)
                rewards.append(score)
                if score > best:
                    best = score
                    save_record(root / "best.json", decode(action))
            policy.update(actions, rewards, i)
            after = policy.logits.detach().sigmoid()
            change = (after - before).abs().max().item()
            report = dict(
                rewards=rewards,
                mean_before=before.tolist(),
                mean_after=after.tolist(),
                sigma_before=sigma,
                sigma_after=policy.sigma,
                max_mean_change=change,
            )
            save_record(root / f"round-{i:02d}.json", report)
            save_record(root / "policy.json", decode(after))
            print(f"Round {i} max_mean_change={change:.8g}", flush=True)
            if (args.pilot or (retina and i == 0)) and (
                len(set(rewards)) == 1 or change == 0
            ):
                raise RuntimeError("No reward contrast or no policy update")


if __name__ == "__main__":
    main()
