"""Candidate evaluation and resumable PAP PPO search in the UP detection plugin."""

import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from up.search.devices import candidate_devices
from up.search.ppo import TruncatedNormalPolicy

from .codec import decode_theta, default_policy_parameters, encode_parameters

RECIPE = Path(__file__).with_name("recipe.yaml")
AUTHOR_POLICY = Path(__file__).with_name("author_parameters.json")


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    temporary.replace(path)


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("net"), list):
        raise TypeError("UP task config must contain a top-level net list")
    return config


def _find_module(config, name):
    for module in config["net"]:
        if module.get("name") == name:
            return module
    raise ValueError(f"UP config is missing module {name!r}")


def _set_annotation(config, split, annotation, image_root):
    dataset = config["dataset"][split]["dataset"]["kwargs"]
    if annotation:
        dataset["meta_file"] = str(Path(annotation).expanduser().resolve())
        evaluator = dataset.get("evaluator")
        if evaluator is not None:
            evaluator.setdefault("kwargs", {})["gt_file"] = dataset["meta_file"]
    if image_root:
        dataset["image_reader"]["kwargs"]["image_dir"] = str(
            Path(image_root).expanduser().resolve()
        )


def _configured_path(path):
    return Path(path).expanduser().resolve()


def search_data_paths(
    config,
    *,
    train_annotations=None,
    val_annotations=None,
    train_image_root=None,
    val_image_root=None,
):
    """Use the paper's train2017 search split for both train and validation."""
    train_kwargs = config["dataset"]["train"]["dataset"]["kwargs"]
    annotation_dir = _configured_path(train_kwargs["meta_file"]).parent
    default_train = annotation_dir / "search_train2017.json"
    default_val = annotation_dir / "search_val2017.json"
    if train_image_root:
        train_images = Path(train_image_root).expanduser().resolve()
    else:
        train_images = _configured_path(
            train_kwargs["image_reader"]["kwargs"]["image_dir"]
        )
    val_images = (
        Path(val_image_root).expanduser().resolve() if val_image_root else train_images
    )
    return {
        "train_annotations": str(
            Path(train_annotations).expanduser().resolve()
            if train_annotations
            else default_train
        ),
        "val_annotations": str(
            Path(val_annotations).expanduser().resolve()
            if val_annotations
            else default_val
        ),
        "train_image_root": str(train_images),
        "val_image_root": str(val_images),
    }


def enable_pap(config, theta, global_batch_size=64):
    """Convert the canonical Faster R-CNN baseline to the paper's PAP recipe."""
    config = json.loads(json.dumps(config))
    if global_batch_size < 1:
        raise ValueError("PAP global batch size must be positive")
    parameters = decode_theta(theta)

    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    config["runtime"]["aligned"] = True
    for split in ("train", "test"):
        dataset = config["dataset"][split]["dataset"]["kwargs"]
        dataset["image_reader"]["kwargs"]["to_float32"] = True
        dataset["transformer"] = recipe[split]
    config["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"] = 8
    config["trainer"].update(max_epoch=100, test_freq=1, save_freq=1)

    # ModelHelper resolves fully qualified types only when the PAP recipe is used.
    rpn_post = _find_module(config, "rpn_post_process")
    rpn_post["type"] = "up.tasks.det.plugins.pap.postprocess.PAPRPNPost"
    rpn_cfg = rpn_post["kwargs"]["cfg"]
    rpn_cfg["reg_weight"] = parameters["reg_weights"]["rpn"]
    rpn_cfg["reg_input"] = "giou"
    rpn_cfg["bbox_normalize"] = {
        "means": [0.0, 0.0, 0.0, 0.0],
        "stds": [0.1, 0.1, 0.2, 0.2],
    }
    rpn_cfg["pap_loss"] = {
        "type": "parameterized_ap",
        "kwargs": {
            "ctrl_points": parameters["rpn_ctrl_points"],
            "num_topk": 100000,
            "positive_chunk_size": 128,
        },
    }
    rpn_cfg["roi_supervisor"]["kwargs"]["return_pos_inds"] = True

    bbox_pre = _find_module(config, "bbox_head_pre_process")
    bbox_supervisor = bbox_pre["kwargs"]["cfg"]["bbox_supervisor"]
    bbox_supervisor["kwargs"]["sampler"] = {"type": "keep_all"}

    bbox_head = _find_module(config, "bbox_head")
    bbox_head["kwargs"]["cfg"]["class_activation"] = "sigmoid"
    bbox_post = _find_module(config, "bbox_head_post_process")
    bbox_post["type"] = "up.tasks.det.plugins.pap.postprocess.PAPBboxPost"
    bbox_cfg = bbox_post["kwargs"]["cfg"]
    bbox_cfg["cls_loss"] = {"type": "sigmoid_cross_entropy"}
    bbox_cfg["reg_weight"] = parameters["reg_weights"]["roi"]
    bbox_cfg["bbox_predictor"]["kwargs"]["bbox_score_thresh"] = 0.05
    bbox_cfg["reg_input"] = "giou"
    bbox_cfg["pap_loss"] = {
        "type": "parameterized_ap",
        "kwargs": {
            "ctrl_points": parameters["roi_ctrl_points"],
            "num_topk": 100000,
            "positive_chunk_size": 128,
        },
    }
    config["trainer"]["optimizer"]["kwargs"]["lr"] = 0.024 * global_batch_size / 64
    scheduler = config["trainer"]["lr_scheduler"]
    scheduler["warmup_register_type"] = "no_scale_lr"
    scheduler["warmup_iter"] = 500
    scheduler["warmup_ratio"] = 0.001
    scheduler["warmup_type"] = "linear"
    scheduler["type"] = "MultiStepLR"
    scheduler["kwargs"]["milestones"] = [75, 95]
    scheduler["kwargs"]["gamma"] = 0.1
    return config


def apply_search_recipe(
    config,
    theta,
    *,
    gpus,
    epochs=1,
    train_annotations=None,
    val_annotations=None,
    train_image_root=None,
    val_image_root=None,
    pretrained=None,
    run_dir=None,
):
    """Build one isolated candidate using the authors' one-epoch search recipe."""
    config = enable_pap(config, theta, global_batch_size=8 * int(gpus))
    config["trainer"]["lr_scheduler"]["kwargs"]["milestones"] = []
    _find_module(config, "bbox_head_post_process")["kwargs"]["cfg"]["bbox_predictor"][
        "kwargs"
    ]["bbox_score_thresh"] = 0.5
    return apply_run_overrides(
        config,
        epochs=epochs,
        train_annotations=train_annotations,
        val_annotations=val_annotations,
        train_image_root=train_image_root,
        val_image_root=val_image_root,
        pretrained=pretrained,
        run_dir=run_dir,
    )


def apply_run_overrides(
    config,
    *,
    epochs=None,
    train_annotations=None,
    val_annotations=None,
    train_image_root=None,
    val_image_root=None,
    pretrained=None,
    run_dir=None,
):
    if train_annotations or train_image_root:
        _set_annotation(config, "train", train_annotations, train_image_root)
    if val_annotations or val_image_root:
        _set_annotation(config, "test", val_annotations, val_image_root)
    if pretrained:
        config["saver"].pop("resume_model", None)
        config["saver"]["pretrain_model"] = str(Path(pretrained).expanduser().resolve())
    if epochs is not None:
        if epochs < 1:
            raise ValueError("Training epochs must be positive")
        config["trainer"]["max_epoch"] = epochs
    if run_dir:
        run_dir = Path(run_dir).resolve()
        config["saver"]["save_dir"] = str(run_dir / "checkpoints")
        config["saver"]["results_dir"] = str(run_dir / "results")
        config["saver"]["auto_resume"] = False
        config.setdefault("runtime", {}).setdefault("runner", {}).setdefault(
            "kwargs", {}
        )["work_dir"] = str(run_dir)
    return config


def materialize_policy_config(
    base_config,
    theta,
    *,
    global_batch_size=64,
    pretrained=None,
    run_dir=None,
    epochs=None,
    train_annotations=None,
    val_annotations=None,
    train_image_root=None,
    val_image_root=None,
):
    config = enable_pap(base_config, theta, global_batch_size=global_batch_size)
    return apply_run_overrides(
        config,
        epochs=epochs,
        train_annotations=train_annotations,
        val_annotations=val_annotations,
        train_image_root=train_image_root,
        val_image_root=val_image_root,
        pretrained=pretrained,
        run_dir=run_dir,
    )


def save_config(path, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)


def parse_ap(log_text):
    """Use the last evaluation, preferring UP's full-precision metric JSON."""
    decoder = json.JSONDecoder()
    start = log_text.rfind("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(log_text, start)
        except json.JSONDecodeError:
            value = {}
        for key in ("bbox.AP", "AP"):
            if isinstance(value.get(key), (int, float)):
                return float(value[key])
        start = log_text.rfind("{", 0, start)

    lines = log_text.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index]
        marker = line.rfind("copypaste:")
        if marker < 0 or not line[marker:].strip().startswith("copypaste: AP,"):
            continue
        for value_line in lines[index + 1 :]:
            value_marker = value_line.rfind("copypaste:")
            if value_marker < 0:
                continue
            values = value_line[value_marker + len("copypaste:") :].strip().split(",")
            try:
                return float(values[0])
            except (ValueError, IndexError):
                break
    raise ValueError("Could not extract bbox AP from the UP training log")


def _input_identity(path):
    if not path:
        return None
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"PAP search input does not exist: {resolved}")
    identity = {"path": str(resolved), "is_file": resolved.is_file()}
    if resolved.is_file():
        stat = resolved.stat()
        identity.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return identity


def build_search_signature(args, config_digest, pretrained, search_inputs, devices):
    return {
        "base_config_sha256": config_digest,
        "pretrained": _input_identity(pretrained),
        "search_inputs": {
            name: _input_identity(path) for name, path in search_inputs.items()
        },
        "rounds": int(args.rounds),
        "samples": int(args.samples),
        "epochs": int(args.epochs),
        "policy_lr": float(args.policy_lr),
        "clip_eps": float(args.clip_eps),
        "update_steps": int(args.update_steps),
        "seed": int(args.seed),
        "workers": int(args.workers),
        "device_env": next(iter(devices[0][0]), None),
        "candidate_world_sizes": [size for _, size in devices],
    }


def _candidate_result_matches(path, signature):
    if not path.is_file():
        return None
    result = read_json(path)
    if result.get("evaluation_signature") != signature:
        raise ValueError(
            f"Saved PAP candidate was evaluated with different settings: {path}"
        )
    return result


def run_candidate(
    *,
    base_config,
    theta,
    output_dir,
    base_config_sha256,
    epochs,
    pretrained,
    train_annotations,
    val_annotations,
    train_image_root,
    val_image_root,
    worker_env,
    gpu_count,
    port,
    timeout,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pap_config = apply_search_recipe(
        base_config,
        theta,
        gpus=gpu_count,
        epochs=epochs,
        train_annotations=train_annotations,
        val_annotations=val_annotations,
        train_image_root=train_image_root,
        val_image_root=val_image_root,
        pretrained=pretrained,
        run_dir=output_dir,
    )
    pap_config["runtime"]["expected_world_size"] = gpu_count
    config_path = output_dir / "candidate.yaml"
    signature = {
        "base_config_sha256": base_config_sha256,
        "candidate_config_sha256": hashlib.sha256(
            yaml.safe_dump(pap_config, sort_keys=False, allow_unicode=True).encode(
                "utf-8"
            )
        ).hexdigest(),
        "theta": [float(value) for value in theta],
        "epochs": int(epochs),
        "world_size": int(gpu_count),
        "pretrained": _input_identity(pretrained),
        "train_annotations": _input_identity(train_annotations),
        "val_annotations": _input_identity(val_annotations),
        "train_image_root": _input_identity(train_image_root),
        "val_image_root": _input_identity(val_image_root),
    }
    result_path = output_dir / "reward.json"
    cached = _candidate_result_matches(result_path, signature)
    if cached is not None:
        return cached

    save_config(config_path, pap_config)
    environment = os.environ.copy()
    environment.update(worker_env)
    command = [
        sys.executable,
        "-m",
        "up",
        "train",
        "--config",
        str(config_path),
        "--ng",
        str(gpu_count),
        "--port",
        str(port),
        "--no_running_config",
    ]
    log_path = output_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log_stream:
        process = subprocess.run(
            command,
            env=environment,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            timeout=timeout or None,
            check=False,
        )
    if process.returncode:
        raise RuntimeError(
            f"UP candidate training failed with exit code {process.returncode}; "
            f"see {log_path}"
        )
    reward = parse_ap(log_path.read_text(encoding="utf-8", errors="replace"))
    result = {
        "ap": reward,
        "theta": [float(value) for value in theta],
        "base_config_sha256": base_config_sha256,
        "evaluation_signature": signature,
        "command": command,
    }
    write_json(result_path, result)
    return result


def _policy_payload(theta, *, reward=None, round_index=None, candidate_index=None):
    payload = {"theta": [float(value) for value in theta]}
    payload.update(decode_theta(payload["theta"]))
    if reward is not None:
        payload["ap"] = float(reward)
    if round_index is not None:
        payload["round"] = int(round_index)
    if candidate_index is not None:
        payload["candidate"] = int(candidate_index)
    return payload


def _save_checkpoint(
    path, policy, next_round, history, best, pending, search_signature=None
):
    state = {
        "policy": policy.state_dict(),
        "next_round": int(next_round),
        "history": history,
        "best": best,
        "pending": pending,
        "search_signature": search_signature,
        "torch_rng_state": torch.get_rng_state(),
    }
    temporary = Path(path).with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _load_checkpoint(path, policy):
    state = torch.load(path, map_location="cpu")
    policy.load_state_dict(state["policy"])
    torch.set_rng_state(state["torch_rng_state"])
    return state


def _validate_search_signature(state, expected):
    if state.get("search_signature") != expected:
        raise ValueError("PAP search checkpoint settings differ from the requested run")


@dataclass
class PAPSearch:
    """PAP search settings from search.kwargs. Candidate epochs exclude retraining."""

    work_dir: str
    rounds: int = 40
    samples: int = 8
    epochs: int = 1
    workers: int = 8
    gpus_per_candidate: int = 1
    device_groups: str | None = None
    timeout: int = 0
    seed: int = 0
    policy_lr: float = 0.01
    clip_eps: float = 0.1
    update_steps: int = 100
    train_annotations: str | None = None
    val_annotations: str | None = None
    train_image_root: str | None = None
    val_image_root: str | None = None
    resume: str | None = None
    policy: str | None = None
    retrain: bool = True
    final_epochs: int = 100
    final_batch_size_per_gpu: int = 8

    def run(self, base_config, *, num_gpus, port):
        if not isinstance(base_config.get("net"), list) or "search" in base_config:
            raise ValueError("PAP needs a plain Faster R-CNN base recipe")
        if self.policy and self.resume:
            raise ValueError("Choose either a fixed policy or a search checkpoint")
        if (
            type(self.final_batch_size_per_gpu) is not int
            or self.final_batch_size_per_gpu < 1
        ):
            raise ValueError("final_batch_size_per_gpu must be a positive integer")
        if self.final_epochs < 1 or not isinstance(self.retrain, bool):
            raise ValueError(
                "final_epochs must be positive and retrain must be boolean"
            )
        work_dir = Path(self.work_dir).expanduser().resolve()
        pretrained = base_config["saver"].get("pretrain_model")
        if self.policy:
            theta = load_policy(self.policy)
        else:
            if self.rounds < 1 or self.samples < 2 or self.epochs < 1:
                raise ValueError(
                    "rounds and epochs must be positive, samples must be >= 2"
                )
            if not (
                self.policy_lr > 0 and 0 < self.clip_eps < 1 and self.update_steps >= 1
            ):
                raise ValueError("Invalid PPO update settings")
            if self.timeout < 0 or not 0 < port <= 65536 - self.samples:
                raise ValueError("Invalid candidate timeout or port range")
            devices = candidate_devices(
                base_config["runtime"]["platform"],
                num_gpus,
                min(self.workers, self.samples),
                self.gpus_per_candidate,
                self.device_groups,
            )
            theta = search(self, base_config, work_dir, pretrained, devices, port)
        final = materialize_policy_config(
            base_config,
            theta,
            global_batch_size=self.final_batch_size_per_gpu * num_gpus,
            pretrained=pretrained,
            run_dir=work_dir / "final_policy_retrain",
            epochs=self.final_epochs,
        )
        final["dataset"]["train"]["batch_sampler"]["kwargs"]["batch_size"] = (
            self.final_batch_size_per_gpu
        )
        final["runtime"]["expected_world_size"] = num_gpus
        path = work_dir / "final_policy.yaml"
        save_config(path, final)
        print(f"final-policy training config: {path}", flush=True)
        return path if self.retrain else None


def load_policy(policy):
    payload = read_json(AUTHOR_POLICY if policy == "author" else policy)
    if "theta" in payload:
        return payload["theta"]
    if "policy_center_theta" in payload:
        return payload["policy_center_theta"]
    return encode_parameters(payload)


def search(args, base_config, work_dir, pretrained, devices, port):
    # Hash the expanded model and its overrides, including !include contents.
    config_digest = hashlib.sha256(
        json.dumps(base_config, sort_keys=True).encode("utf-8") + RECIPE.read_bytes()
    ).hexdigest()
    if not pretrained:
        raise ValueError("Set saver.pretrain_model to an ImageNet ResNet-50 checkpoint")
    if not Path(pretrained).expanduser().is_file():
        raise FileNotFoundError(f"ResNet-50 checkpoint does not exist: {pretrained}")
    search_inputs = search_data_paths(
        base_config,
        train_annotations=args.train_annotations,
        val_annotations=args.val_annotations,
        train_image_root=args.train_image_root,
        val_image_root=args.val_image_root,
    )
    for name, path in search_inputs.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"PAP search {name} does not exist: {path}")
    work_dir.mkdir(parents=True, exist_ok=True)
    signature = build_search_signature(
        args, config_digest, pretrained, search_inputs, devices
    )
    policy = TruncatedNormalPolicy(default_policy_parameters())
    torch.manual_seed(args.seed)
    checkpoint_path = work_dir / "search_state.pt"
    history, best, next_round, pending = [], None, 0, None
    if args.resume:
        state = _load_checkpoint(Path(args.resume), policy)
        _validate_search_signature(state, signature)
        history = state["history"]
        best = state["best"]
        next_round = state["next_round"]
        pending = state["pending"]
        if next_round > args.rounds:
            raise ValueError("Resume checkpoint is already beyond the requested rounds")

    for round_index in range(next_round, args.rounds):
        if pending is None:
            samples = policy.sample(args.samples)
            pending = {
                "round": round_index,
                "theta": samples.tolist(),
                "old_sigma": policy.sigma.tolist(),
            }
            _save_checkpoint(
                checkpoint_path,
                policy,
                round_index,
                history,
                best,
                pending,
                signature,
            )
        elif pending["round"] != round_index:
            raise ValueError("PPO checkpoint contains a mismatched pending round")
        samples = pending["theta"]

        results = [None] * len(samples)
        worker_count = len(devices)

        def evaluate_group(group_index, samples, worker_count, round_index, results):
            for index in range(group_index, len(samples), worker_count):
                candidate_dir = (
                    work_dir / f"round-{round_index:03d}" / f"candidate-{index:02d}"
                )
                results[index] = run_candidate(
                    base_config=base_config,
                    theta=samples[index],
                    output_dir=candidate_dir,
                    base_config_sha256=config_digest,
                    epochs=args.epochs,
                    pretrained=pretrained,
                    train_annotations=search_inputs["train_annotations"],
                    val_annotations=search_inputs["val_annotations"],
                    train_image_root=search_inputs["train_image_root"],
                    val_image_root=search_inputs["val_image_root"],
                    worker_env=devices[group_index][0],
                    gpu_count=devices[group_index][1],
                    port=port + index,
                    timeout=args.timeout,
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [
                pool.submit(
                    evaluate_group, index, samples, worker_count, round_index, results
                )
                for index in range(worker_count)
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        rewards = [float(result["ap"]) for result in results]
        old_sigma = torch.tensor(pending["old_sigma"], dtype=torch.float32)
        annealed = (
            old_sigma * (args.rounds - round_index - 1) / (args.rounds - round_index)
        )
        if not torch.any(annealed):
            annealed = old_sigma
        update = policy.update(
            torch.tensor(samples, dtype=torch.float32),
            rewards,
            annealed,
            lr=args.policy_lr,
            clip_eps=args.clip_eps,
            steps=args.update_steps,
        )
        current_best = max(range(len(rewards)), key=rewards.__getitem__)
        sample_record = _policy_payload(
            samples[current_best],
            reward=rewards[current_best],
            round_index=round_index,
            candidate_index=current_best,
        )
        if best is None or sample_record["ap"] > best["ap"]:
            best = sample_record
        round_record = {
            "round": round_index,
            "samples": [
                _policy_payload(
                    theta, reward=reward, round_index=round_index, candidate_index=index
                )
                for index, (theta, reward) in enumerate(zip(samples, rewards))
            ],
            "mean_ap": sum(rewards) / len(rewards),
            "policy_mean_after_update": policy.mean.detach().tolist(),
            "sigma_after_update": policy.sigma.tolist(),
            "ppo": update,
        }
        history.append(round_record)
        write_json(work_dir / f"round-{round_index:03d}.json", round_record)
        pending = None
        next_round = round_index + 1
        _save_checkpoint(
            checkpoint_path,
            policy,
            next_round,
            history,
            best,
            pending,
            signature,
        )
        print(
            f"round {round_index + 1}/{args.rounds}: "
            f"mean AP={round_record['mean_ap']:.5f}, best AP={best['ap']:.5f}",
            flush=True,
        )

    final = _policy_payload(policy.mean.detach().tolist())
    final["kind"] = "final_policy_center"
    final["completed_rounds"] = next_round
    write_json(work_dir / "final_policy.json", final)
    if best is not None:
        best["kind"] = "highest_reward_sample"
        write_json(work_dir / "best_reward_sample.json", best)
    write_json(work_dir / "history.json", history)
    print(f"final policy: {work_dir / 'final_policy.json'}")
    print(f"highest-reward sample: {work_dir / 'best_reward_sample.json'}")
    return final["theta"]
