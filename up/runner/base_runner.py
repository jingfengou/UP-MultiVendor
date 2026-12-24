import copy
import json
import os
import subprocess
import time
from collections import defaultdict
from contextlib import ExitStack

import torch.optim
from torch.nn.parallel import DistributedDataParallel as DDP

from up.data.metrics.base_evaluator import Metric
from up.runtime import get_runtime
from up.runtime.state import evaluation_mode
from up.utils.env.analysis_utils import get_memory_info
from up.utils.env.dist_helper import barrier, env, gather_pk
from up.utils.env.gene_env import (
    get_env_info,
    print_network,
    set_random_seed,
    to_device,
)
from up.utils.general.cfg_helper import (
    format_cfg,
    merge_opts_into_cfg,
    validate_model_coordinates,
)
from up.utils.general.global_flag import (
    ALIGNED_FLAG,
    DIST_BACKEND,
    FP16_FLAG,
    ITER_BASE_FLAG,
)
from up.utils.general.hook_helper import build_hooks
from up.utils.general.log_helper import default_logger as logger
from up.utils.general.registry_factory import (
    DATA_BUILDER_REGISTY,
    EMA_REGISTRY,
    LR_SCHEDULER_REGISTY,
    MODEL_HELPER_REGISTRY,
    OPTIMIZER_REGISTRY,
    RUNNER_REGISTRY,
    SAVER_REGISTRY,
)
from up.utils.model.normalize import is_bn

__all__ = ["BaseRunner"]


@RUNNER_REGISTRY.register("base")
class BaseRunner(object):
    def __init__(self, config, work_dir="./", training=True):
        self.args = config.get("args", {})
        self.backend = self.args.get("backend", "dist")
        self.work_dir = work_dir
        self._progress = None
        self._eta = None
        self._tik = time.time()
        self.training = training
        self._temporaries = defaultdict(float)
        self.config = self.upgrade_config(config)
        validate_model_coordinates(self.config)
        self.runtime = get_runtime()
        self.set_default_cfg()
        # Official-model adapters use the same loop, with explicit update timing.
        # Existing UP recipes leave this empty and retain their original order.
        self.execution = self.config.get("trainer", {}).get("execution", {})
        if self.execution.get("scheduler_interval", "batch") not in (
            "batch",
            "epoch_start",
            "epoch_end",
        ):
            raise ValueError(
                "trainer.execution.scheduler_interval must be batch, epoch_start or epoch_end"
            )
        self._completed_batches = 0
        self.optimizer_updates = 0
        self._last_update_batch = -1
        self._batch_in_progress = False
        self.iter_base = self.config["runtime"]["iter_base"]
        self.device = self.runtime.device
        self.aligned = self.config["runtime"]["aligned"]
        self.fp16 = False
        node_info, node_list = get_memory_info(get_total=True)
        if env.rank in node_list:
            print("node memory info before build", node_info)
        self._cleanup = ExitStack()
        try:
            self.build()
        except BaseException:
            self.close()
            raise
        node_info, node_list = get_memory_info(get_total=True)
        if env.rank in node_list:
            print("node memory info after build", node_info)

    def register_cleanup(self, callback):
        self._cleanup.callback(callback)

    def close(self):
        self._cleanup.close()

    def prepare_fp16(self):
        enabled = self.config["runtime"].get("fp16", False)
        if enabled and self.execution.get("amp_check", False):
            checks = [
                module.check_amp
                for module in self.model.modules()
                if callable(getattr(module, "check_amp", None))
            ]
            if len(checks) != 1:
                raise ValueError("amp_check requires exactly one model AMP check")
            amp_error = None
            checked = 0
            if env.is_master():
                try:
                    checked = int(checks[0]())
                except Exception as error:
                    amp_error = error
                    checked = -1
            flag = torch.tensor(checked, device=self.device, dtype=torch.int32)
            if env.distributed:
                torch.distributed.broadcast(flag, src=0)
            if flag.item() < 0:
                raise RuntimeError("Model AMP check failed on rank 0") from amp_error
            enabled = bool(flag.item())
        if enabled:
            if self.backend == "dist":
                # 损失缩放规则保持 PyTorch AMP 语义，选择与当前设备匹配的实现。
                self.scaler = self.runtime.amp.GradScaler(enabled=True)
            self.fp16 = True
            FP16_FLAG.fp16 = True
        self.runtime.configure_amp(self.fp16)

    def save_running_cfg(self):
        self.saver.save_model_arch(self.model)
        self.saver.save_running_config(self.config)

    def set_default_cfg(self):
        self.config["runtime"] = self.config.setdefault("runtime", {})
        self.config["runtime"]["rank_init"] = self.config["runtime"].setdefault(
            "rank_init", False
        )
        self.config["runtime"]["random_seed"] = self.config["runtime"].setdefault(
            "random_seed", 131
        )
        self.config["runtime"]["aligned"] = self.config["runtime"].setdefault(
            "aligned", False
        )
        self.config["runtime"]["iter_base"] = self.config["runtime"].setdefault(
            "iter_base", False
        )
        self.config["runtime"]["device"] = self.config["runtime"].setdefault(
            "device", self.runtime.device_type
        )
        self.config["runtime"]["async_norm"] = self.config["runtime"].setdefault(
            "async_norm", False
        )
        self.config["runtime"]["special_bn_init"] = self.config["runtime"].setdefault(
            "special_bn_init", False
        )
        model_helper_cfg = self.config["runtime"].get("model_helper", {})
        # print("model_helper:  ",model_helper_cfg)
        model_helper_cfg["type"] = model_helper_cfg.get("type", "base")
        model_helper_cfg["kwargs"] = model_helper_cfg.get("kwargs", {})
        self.config["runtime"]["model_helper"] = model_helper_cfg

    def build(self):
        self.build_env()
        self.get_git_version()
        if self.execution.get("model_first", False):
            self.build_model()
            self.prepare_fp16()
            self.wrap_dist_model()
            self.build_dataloaders()
        else:
            self.build_dataloaders()
            self.prepare_fp16()
            self.build_model()
        self.build_trainer()
        self.build_saver()
        self.build_hooks()
        if self.execution and not self.execution.get("model_first", False):
            # Match official DDP initialization before EMA snapshots rank-zero weights.
            self.wrap_dist_model()
        self.build_ema()
        self.resume_model()
        self.prepare_dist_model()
        get_env_info()
        self.save_running_cfg()
        if not self.args.get("no_running_config", False):
            logger.info("Running with config:\n{}".format(format_cfg(self.config)))

    def update_optimizer_cfg(self, cfg_optimizer):
        if not self.fp16:
            return cfg_optimizer
        if self.backend == "dist":
            return cfg_optimizer
        else:
            raise NotImplementedError

    def build_optimizer(self, cfg_optimizer):
        register_type = cfg_optimizer.pop("register_type", "base")
        cfg_optimizer = self.update_optimizer_cfg(cfg_optimizer)
        optimizer_ins = OPTIMIZER_REGISTRY[register_type](cfg_optimizer, self.model)
        return optimizer_ins.build_optimizer()

    def build_lr_scheduler(self, cfg_lr_scheduler):
        batch_size = self.train_batch_size
        train_epoch_size = self.train_epoch_size
        if self.iter_base:
            train_epoch_size = 1
            logger.info("using iter_base, data_size are set to 1")
        register_type = cfg_lr_scheduler.pop("lr_register_type", "base")
        # The original base builder expresses StepLR milestones in epochs.
        # Its data_size conversion is one when the loop already steps per epoch.
        if register_type == "base" and self.execution.get("scheduler_interval") in (
            "epoch_start",
            "epoch_end",
        ):
            train_epoch_size = 1
        lr_scheduler_ins = LR_SCHEDULER_REGISTY[register_type](
            cfg_lr_scheduler,
            self.optimizer,
            train_epoch_size,
            env.world_size * batch_size,
        )

        return lr_scheduler_ins.build_scheduler()

    def _check_data_pool(self, pool, cfg_data):
        check_pool = []
        for p in pool:
            if p.split(":")[-1] in cfg_data:
                check_pool.append(p)
        return check_pool

    def set_dataset_timer(self, cfg_data):
        cfg_dataset_timer = cfg_data.get("dataset_timer", None)
        batch_size = 1
        if len(cfg_data.get("data_pool", ["train:train", "test:test"])) == 0:
            return
        if cfg_data["train"].get("batch_sampler", None):
            batch_size = cfg_data["train"]["batch_sampler"]["kwargs"]["batch_size"]
        elif cfg_data["test"].get("batch_sampler", None):
            batch_size = cfg_data["test"]["batch_sampler"]["kwargs"]["batch_size"]
        elif cfg_data.get("batch_sampler", None):
            batch_size = cfg_data["batch_sampler"]["kwargs"]["batch_size"]

        os.environ["BATCH_SIZE"] = str(batch_size)
        os.environ["DISPLAY_FREQ"] = str(self.config["args"].get("display", 1))
        if cfg_dataset_timer:
            os.environ["DATASET_TIMER_ENABLED"] = str(
                1 if cfg_dataset_timer["enabled"] is True else 0
            )
            os.environ["DATASET_TIMER_THRESHOLD"] = str(
                cfg_dataset_timer["threshold_seconds"]
            )

    def build_dataloaders(self, reload_cfg=None):
        def build(builder_type, cfg_data, pool, reload_cfg):
            loaders = {}
            for idx, data_source in enumerate(pool):
                data_builder = DATA_BUILDER_REGISTY[builder_type[idx]](
                    cfg_data, data_source, reload_cfg
                )
                source = data_source.split(":")[-1]
                loader = data_builder.build_dataloader()
                if hasattr(loader, "close"):
                    self.register_cleanup(loader.close)
                if self.execution.get("model_first", False) and hasattr(
                    loader.dataset, "bind_model"
                ):
                    loader.dataset.bind_model(self.model_components())
                logger.info(f"build {data_source} done")
                loaders[source] = loader
            return loaders

        cfg_data = self.config["dataset"]
        self.set_dataset_timer(cfg_data)
        self.config["dataset"]["builder_type"] = cfg_data.setdefault(
            "builder_type", "base"
        )
        self.config["dataset"]["data_pool"] = cfg_data.setdefault(
            "data_pool", ["train:train", "test:test"]
        )
        builder_type = cfg_data.get("builder_type", "base")
        pool = cfg_data.get("data_pool", ["train:train", "test:test"])
        pool = self._check_data_pool(pool, cfg_data)
        self.train_pool = [source for source in pool if source.startswith("train")]
        # train_pool_idxs = [idx for idx in range(len(pool)) if pool[idx].startswith('train')]
        self.test_pool = [source for source in pool if source.startswith("test")]
        if not isinstance(builder_type, list):
            builder_type = [builder_type] * len(pool)
        if not self.training:
            pool = self.test_pool
            test_pool_idxs = [
                idx for idx in range(len(pool)) if pool[idx].startswith("test")
            ]
            builder_type = [builder_type[idx] for idx in test_pool_idxs]
        self.data_loaders = build(builder_type, cfg_data, pool, reload_cfg)
        if "train" in self.data_loaders:
            self.runtime.optimize_train_loader(self.data_loaders["train"])
            self.set_train_epoch_size()
            self.set_train_batch_size()

    def _remove_hooks(self, cfg_hooks):
        need_remove_hooks = [
            "auto_save_best",
            "reload",
            "auto_checkpoint",
            "auto_save_best_multitask",
        ]
        remove_set = set()
        new_cfg_hooks = []
        for idx, hook in enumerate(cfg_hooks):
            for temp in need_remove_hooks:
                if temp in hook["type"]:
                    remove_set.add(idx)
        for idx, hook in enumerate(cfg_hooks):
            if idx not in remove_set:
                new_cfg_hooks.append(hook)
        return new_cfg_hooks

    def build_global_flags(self):
        ALIGNED_FLAG.aligned = self.aligned
        ALIGNED_FLAG.offset = 0 if self.aligned else 1
        ITER_BASE_FLAG.flag = self.iter_base
        self.backend = DIST_BACKEND.backend

    def build_env(self):
        expected = self.config["runtime"].get("expected_world_size")
        if expected is not None and env.world_size != expected:
            raise ValueError(
                "This recipe requires {} processes; launched {}".format(
                    expected, env.world_size
                )
            )
        self.build_global_flags()
        rank_init = self.config["runtime"]["rank_init"]
        random_seed = self.config["runtime"]["random_seed"]
        seed_policy = self.config["runtime"].get("seed_policy", "up")
        if seed_policy == "up":
            if random_seed is not None:
                set_random_seed(random_seed, rank_init)
        else:
            # Seed policy is a recipe component, not a model branch in the loop.
            from importlib import import_module

            module_name, function_name = seed_policy.rsplit(".", 1)
            initializer = getattr(import_module(module_name), function_name)
            initializer(self.config, env.rank if env.distributed else -1)
        self.runtime.configure_dnn(
            self.config["runtime"].get("dnn"),
            legacy_nocudnn=self.args.get("nocudnn", False),
        )
        if self.config["runtime"].get("audit_recipe", False):
            from up.utils.general.recipe_audit import rng_snapshot

            self._initial_rng = rng_snapshot(self.runtime)
        logger.info(f"world size:{env.world_size}")

    def resume_model(self, ckpt=None):
        if ckpt is None:
            ckpt = self.saver.load_pretrain_or_resume()
        load_target = self.model.module if isinstance(self.model, DDP) else self.model
        if self.execution and ckpt["model"]:
            load_target.load_state_dict(ckpt["model"], strict=True)
        else:
            load_target.load(ckpt["model"])
        if self.training:
            if self.fp16:
                if self.backend == "dist":
                    self.resume_fp16(ckpt)
            if "optimizer" in ckpt:
                start_epoch = ckpt["epoch"]
                self.optimizer.load_state_dict(ckpt["optimizer"])
                self.lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
                logger.info(
                    f"resume from epoch:{start_epoch} iteration:{self.cur_iter}"
                )
                if self.execution:
                    state = ckpt["execution"]
                    self._completed_batches = state["completed_batches"]
                    self.optimizer_updates = state["optimizer_updates"]
                    self._last_update_batch = state["last_update_batch"]
        if self.execution and "component_state" in ckpt:
            for name, module in self.model_components().named_modules():
                if name in ckpt["component_state"] and hasattr(
                    module, "load_training_state"
                ):
                    module.load_training_state(ckpt["component_state"][name])
        if "ema" in ckpt and self.ema is not None:
            if ckpt["ema"]:
                logger.info("load ckpt ema to model ema")
                self.ema.load_state_dict(ckpt["ema"])

    def build_saver(self):
        cfg_saver = self.config["saver"]
        if cfg_saver.get("require_empty", False) and self.training:
            directory = os.path.join(self.work_dir, cfg_saver["save_dir"])
            resuming = cfg_saver.get("resume_model") or cfg_saver.get(
                "auto_resume", False
            )
            # Check once before rank zero writes its YAML. Otherwise a later
            # rank can mistake this same new run for an existing checkpoint.
            occupied = (
                bool(
                    not resuming and os.path.isdir(directory) and os.listdir(directory)
                )
                if env.is_master()
                else False
            )
            if env.distributed:
                decision = [occupied]
                torch.distributed.broadcast_object_list(decision, src=0)
                occupied = decision[0]
            if occupied:
                raise FileExistsError("Choose a new checkpoint directory: " + directory)
        if "kwargs" not in cfg_saver:
            _cfg_saver = {"type": "base", "kwargs": {}}
            if "type" in cfg_saver:
                _cfg_saver["type"] = cfg_saver.pop("type")
            _cfg_saver["kwargs"]["save_cfg"] = cfg_saver
            _cfg_saver["kwargs"]["yml_path"] = self.args.get("config_path", None)
            _cfg_saver["kwargs"]["work_dir"] = self.work_dir
            saver = SAVER_REGISTRY.build(_cfg_saver)
            self.results_dir = cfg_saver.get("results_dir", "results_dir")
        else:
            cfg_saver["kwargs"]["yml_path"] = self.args.get("config_path", None)
            cfg_saver["kwargs"]["work_dir"] = self.work_dir
            saver = SAVER_REGISTRY.build(cfg_saver)
            self.results_dir = cfg_saver["kwargs"]["save_cfg"].get(
                "results_dir", "results_dir"
            )
        self.saver = saver

    def get_git_version(self):
        root = os.environ.get("ROOT", os.path.dirname(__file__))
        try:
            version = subprocess.check_output(
                ["git", "describe", "--tags", "--always"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return
        logger.info("current git version %s", version.strip())

    def upgrade_config(self, config):
        opts = config.get("args", {}).get("opts", [])
        config = merge_opts_into_cfg(opts, config)
        return config

    def build_ema(self):
        if self.config.get("ema", None) is None or not self.config["ema"]["enable"]:
            self.ema = None
            return
        ema_config = copy.deepcopy(self.config["ema"])
        ema_type = ema_config.get("ema_type", "linear")
        ema_config["kwargs"]["model"] = self.build_fake_model()
        self.ema = EMA_REGISTRY.get(ema_type)(**ema_config["kwargs"])

    def model_components(self):
        return self.model.module if isinstance(self.model, DDP) else self.model

    def build_hooks(self):
        cfg_hooks = self.config.get("hooks", [])
        if not self.training:
            cfg_hooks = self._remove_hooks(cfg_hooks)
        self._hooks = build_hooks(self, cfg_hooks, add_log_if_not_exists=True)
        logger.info("build hooks done")

    def build_trainer(self):
        if not self.training:
            return
        cfg_trainer = self.config["trainer"]
        self.optimizer = self.build_optimizer(cfg_trainer["optimizer"])
        self.lr_scheduler = self.build_lr_scheduler(cfg_trainer["lr_scheduler"])
        _freq_base = 1
        _start_base = 1
        if self.iter_base:
            _freq_base = 5000
        self.test_freq = cfg_trainer.get("test_freq", _freq_base)
        logger.info(f"test_freq: {self.test_freq}")
        self.test_start = cfg_trainer.get("test_start", _start_base)
        logger.info(f"test_start: {self.test_start}")
        self.save_freq = cfg_trainer.get("save_freq", _freq_base)
        logger.info(f"save_freq: {self.save_freq}")
        self.save_start = cfg_trainer.get("save_start", _start_base)
        self.only_save_latest = cfg_trainer.get(
            "only_save_latest", self.config["saver"].get("only_save_latest", False)
        )
        if not self.iter_base:
            _save_latest_freq = cfg_trainer.get(
                "save_latest_freq", self.config["saver"].get("save_latest_freq", 1)
            )
            save_latest_freq = int(_save_latest_freq) * self.train_epoch_size
        else:
            _save_latest_freq = cfg_trainer.get(
                "save_latest_freq",
                self.config["saver"].get("save_latest_freq", self.train_epoch_size),
            )
            save_latest_freq = int(_save_latest_freq)
        self.save_latest_freq = cfg_trainer.get("save_latest_freq", save_latest_freq)
        logger.info(f"only save latest: {self.only_save_latest}")
        logger.info(f"save latest freq: {self.save_latest_freq}")
        logger.info(f"save_start: {self.save_start}")
        max_epoch = cfg_trainer.get("max_epoch", 0)
        self.max_iter = cfg_trainer.get(
            "max_iter", int(max_epoch * self.train_epoch_size)
        )
        logger.info(f"max_iter: {self.max_iter}")
        self.is_eval = cfg_trainer.get("is_eval", True)
        logger.info(f"is_eval: {self.is_eval}")

    def prepare_dist_model(self):
        if not self.execution:
            self.wrap_dist_model()

        if self.training:
            self.start_iter = (
                self.cur_iter if self.execution else self.lr_scheduler.last_iter
            )
            for source in self.train_pool:
                dataset_name = source.split(":")[-1]
                loader = self.data_loaders[dataset_name]
                if hasattr(loader, "set_start_iter"):
                    loader.set_start_iter(self.start_iter)
                else:
                    loader.batch_sampler.set_start_iter(self.start_iter)

    def wrap_dist_model(self):
        if env.distributed:
            if self.backend == "dist":
                # 单进程直接执行模型，多进程的梯度同步交给 PyTorch DDP。
                logger.info("using ddp")
                ddp_options = {"broadcast_buffers": False}
                ddp_options.update(self.config["runtime"].get("ddp", {}))
                self.model = DDP(self.model, device_ids=[env.local_rank], **ddp_options)

    def save(self, auto_save=None, lns=None, metric_val=None):
        save_dict = self.get_dump_dict()
        if auto_save is not None:
            save_dict["auto_save"] = auto_save
        if lns is not None:
            save_dict["lns"] = lns
        if metric_val is not None:
            save_dict["metric_val"] = metric_val
        if env.is_master():
            self.saver.save(**save_dict)

    def save_epoch_ckpt(self, iter_idx):
        cur_iter = iter_idx + 1
        epoch_size = self.save_latest_freq
        assert not self.iter_base
        if cur_iter % epoch_size == 0 and iter_idx > self.start_iter:
            self.save(auto_save="latest", lns=False)

    def train(self):
        self._hooks("before_train")
        self.model.to(self.device).train()
        if self.execution:
            self.optimizer.zero_grad()
        end_iter = self.max_iter
        run_epochs = self.config["trainer"].get("run_epochs")
        if run_epochs is not None:
            if type(run_epochs) is not int or run_epochs < 1:
                raise ValueError("trainer.run_epochs must be a positive integer")
            end_iter = self.start_iter + run_epochs * self.train_epoch_size
            if end_iter > self.max_iter:
                raise ValueError(
                    "trainer.run_epochs exceeds the remaining training schedule"
                )
        for iter_idx in range(self.start_iter, end_iter):
            self._batch_in_progress = True
            if self.execution and iter_idx % self.train_epoch_size == 0:
                loader = self.data_loaders["train"]
                if hasattr(loader, "set_epoch"):
                    loader.set_epoch(iter_idx // self.train_epoch_size)
                self._hooks("before_epoch", iter_idx // self.train_epoch_size)
                if self.execution.get("scheduler_interval") == "epoch_start":
                    self.lr_scheduler.step()
            if self.execution and hasattr(self.lr_scheduler, "before_batch"):
                self.lr_scheduler.before_batch(iter_idx)
            self._hooks("before_train_step", iter_idx)
            batch = self.get_batch("train")
            loss = self.forward_train(batch)
            self.backward(loss)
            accumulate = getattr(self.lr_scheduler, "accumulate", 1)
            do_update = (
                not self.execution or iter_idx - self._last_update_batch >= accumulate
            )
            if do_update:
                self.update()
                self._last_update_batch = iter_idx
            if self.ema is not None and do_update:
                self.ema.step(self.model, curr_step=iter_idx)
            if self.execution:
                if (iter_idx + 1) % self.train_epoch_size == 0:
                    if self.execution.get("scheduler_interval") == "epoch_end":
                        self.lr_scheduler.step()
                    self._hooks("after_epoch", (iter_idx + 1) // self.train_epoch_size)
            self._hooks("after_train_step", iter_idx)
            # Keep cur_iter on the current batch through validation/save hooks.
            # The checkpoint writes the next batch explicitly below.
            if self.is_test(iter_idx):
                # A short run can finish on its first batch. It still needs
                # the final evaluation and checkpoint.
                if (
                    iter_idx == self.start_iter
                    and not self.execution
                    and iter_idx + 1 < end_iter
                ):
                    continue
                if self.config["runtime"]["async_norm"]:
                    from up.utils.env.dist_helper import all_reduce_norm

                    logger.info("all reduce norm")
                    all_reduce_norm(self.model)
                    sync_ema_norm = self.config["runtime"].get("ema_async_norm", True)
                    if self.ema is not None and sync_ema_norm:
                        all_reduce_norm(self.ema.model)
                self.evaluate()
            if self.only_save_latest:
                self.save_epoch_ckpt(iter_idx)
            else:
                if self.is_save(iter_idx):
                    self.save()
            if (
                not self.execution
                or self.execution.get("scheduler_interval", "batch") == "batch"
            ):
                self.lr_scheduler.step()
            if self.execution:
                self._completed_batches = iter_idx + 1
            self._batch_in_progress = False
            if self.execution and getattr(self, "stop_training", False):
                break
        self._hooks("after_train")

    @torch.no_grad()
    def predict_batches(self, consume):
        """Send each validation batch output on this rank to consume(output)."""
        self.model.to(self.device)
        ema_model = self.ema.model if self.ema is not None else None
        with evaluation_mode(self.model, ema_model):
            self._evaluating_batches = True
            try:
                for _ in range(self.data_loaders["test"].get_epoch_size()):
                    consume(self.forward_eval(self.get_batch("test")))
            finally:
                self._evaluating_batches = False

    def _inference(self):
        test_loader = self.data_loaders["test"]
        all_results_list = []
        test_resume = (hasattr(test_loader.dataset, "test_resume")) and (
            test_loader.dataset.test_resume is True
        )
        if test_resume:
            assert self.memory_friendly_infer, (
                "If you want to resume your test results files, \
                you must always inference it with memory_friendly_infer=True"
            )
        dump = test_loader.dataset.dump
        if self.memory_friendly_infer:
            with self._prepare_writer(resume=test_resume) as writer:
                self.predict_batches(
                    lambda output: self._results2disk(dump(output), writer)
                )
        elif getattr(test_loader.dataset, "metrics_in_place", False):
            self.predict_batches(dump)
        else:
            self.predict_batches(lambda output: all_results_list.append(dump(output)))
        barrier()
        if getattr(test_loader.dataset, "metrics_in_place", False):
            return None
        all_device_results_list = None
        if not self.memory_friendly_infer:
            all_device_results_list = []
            group = self.config["saver"].get("gather_group", 1)
            if group > 1:
                results_size = len(all_results_list)
                begin_index = 0
                for group_idx in range(group):
                    num_result = len(range(group_idx, results_size, group))
                    group_result = all_results_list[
                        begin_index : begin_index + num_result
                    ]
                    begin_index += num_result
                    group_device_results_list = gather_pk(group_result)
                    if env.is_master():
                        all_device_results_list.extend(group_device_results_list)
                    else:
                        group_device_results_list = None
            else:
                all_device_results_list = gather_pk(all_results_list)
        return all_device_results_list

    def merge_results(self):
        prefix = os.path.join(self.results_dir, "results.txt.rank")
        world_size = env.world_size
        merged_file = os.path.join(self.results_dir, "results.txt")
        logger.info(f"concat all results into:{merged_file}")
        merged_fd = open(merged_file, "w")
        for rank in range(world_size):
            res_file = prefix + str(rank)
            assert os.path.exists(res_file), f"No such file or directory: {res_file}"
            # A rank may legitimately predict no boxes; its result file is empty.
            line_count = 0
            with open(res_file, "r") as fin:
                for line_count, line in enumerate(fin, 1):
                    merged_fd.write(line)
            logger.info(f"merging {res_file} {line_count} results")
        merged_fd.close()
        with open(os.path.join(self.results_dir, "inference_process.log"), "w") as f:
            f.write("[Done] writing all results to {} done. \n".format(merged_file))
        return merged_file

    def _prepare_writer(self, resume=False):
        os.makedirs(self.results_dir, exist_ok=True)
        res_file = os.path.join(self.results_dir, f"results.txt.rank{env.rank}")
        if not resume or not os.path.exists(res_file):
            writer = open(res_file, "w")
        else:
            writer = open(res_file, "a")
        return writer

    def _results2disk(self, dump_results, writer):
        for results in dump_results:
            writer.write(json.dumps(results, ensure_ascii=False) + "\n")
        writer.flush()

    @torch.no_grad()
    def inference(self):
        self.memory_friendly_infer = self.config["saver"].get("memory_friendly", False)
        all_device_results_list = self._inference()
        res_file = None
        if env.is_master():
            if self.memory_friendly_infer:
                res_file = self.merge_results()
            elif all_device_results_list is not None:
                if not self.config["saver"].get("save_result", False):
                    return res_file, all_device_results_list
                os.makedirs(self.results_dir, exist_ok=True)
                res_file = os.path.join(self.results_dir, "results.txt")
                logger.info(f"saving inference results into {res_file}")
                with open(res_file, "w", encoding="utf-8") as writer:
                    for device_list in all_device_results_list:
                        for results in device_list:
                            for item in results:
                                print(json.dumps(item), file=writer)
                with open(
                    os.path.join(self.results_dir, "inference_process.log"), "w"
                ) as f:
                    f.write(
                        "[Done] writing all results to {} done. \n".format(res_file)
                    )
        return res_file, all_device_results_list

    @torch.no_grad()
    def evaluate(self):
        ema_model = self.ema.model if getattr(self, "ema", None) is not None else None
        with evaluation_mode(self.model, ema_model):
            return self._evaluate()

    def _evaluate(self):
        dataset = self.data_loaders["test"].dataset
        active_model = self.ema.model if self.ema is not None else self.model
        try:
            if hasattr(dataset, "begin_evaluation"):
                dataset.begin_evaluation(
                    active_model,
                    self.device,
                    self.fp16
                    if self.training
                    else self.execution.get("eval_half", False),
                    self.results_dir,
                )
            if getattr(dataset, "metrics_in_place", False) and hasattr(
                dataset, "update_metrics"
            ):
                self.predict_batches(dataset.update_metrics)
                barrier()
                res_file, all_device_results_list = None, None
            else:
                res_file, all_device_results_list = self.inference()
            if hasattr(dataset, "finish_evaluation"):
                dataset.finish_evaluation()
        finally:
            if hasattr(dataset, "restore_evaluation_dtype"):
                dataset.restore_evaluation_dtype()
        if env.is_master():
            logger.info("begin evaluate")
            metrics = dataset.evaluate(res_file, all_device_results_list)
            try:
                logger.info(json.dumps(metrics, indent=2))
            except (TypeError, ValueError):
                logger.warning("metrics type is incompatible for display")
        else:
            metrics = Metric({})
        barrier()
        self._hooks("after_eval", metrics)
        self.set_cur_eval_iter()
        return metrics

    def batch2device(self, batch):
        # 使用进程绑定的实际设备迁移整批数据，不再硬编码 cuda。
        model_dtype = torch.float32
        result = to_device(batch, device=self.device, dtype=model_dtype)
        if self.execution.get("nested_tensor", False):
            result["samples"] = batch["samples"].to(self.device)
        return result

    def get_batch(self, batch_type="train"):
        if batch_type == "train":
            cur_iter = self.cur_iter
        else:
            cur_iter = self.local_eval_iter(step=1)
        self._hooks("before_data", cur_iter)
        assert batch_type in self.data_loaders
        if not hasattr(self, "data_iterators"):
            self.data_iterators = {}
            # Release partially consumed iterators while the worker runtime is
            # still alive, including generators suspended after their last yield.
            self.register_cleanup(self.data_iterators.clear)
        if batch_type not in self.data_iterators:
            iterator = self.data_iterators[batch_type] = iter(
                self.data_loaders[batch_type]
            )
        else:
            iterator = self.data_iterators[batch_type]
        try:
            batch = next(iterator)
        except StopIteration as e:  # noqa
            iterator = self.data_iterators[batch_type] = iter(
                self.data_loaders[batch_type]
            )
            batch = next(iterator)
        batch = dict(batch)
        batch = self.batch2device(batch)
        return batch

    def is_test(self, iter_idx):
        if not self.is_eval:
            return False
        cur_iter = iter_idx + 1
        if cur_iter == self.max_iter:
            return True
        epoch_size = self.train_epoch_size
        if self.iter_base:
            epoch_size = 1
        if cur_iter >= self.test_start * epoch_size:
            if (cur_iter % (self.test_freq * epoch_size)) == 0:
                return True
        return False

    def is_save(self, iter_idx):
        cur_iter = iter_idx + 1
        if cur_iter == self.max_iter:
            return True
        epoch_size = self.train_epoch_size
        if self.iter_base:
            epoch_size = 1
        save_start = epoch_size * self.save_start
        save_fren = epoch_size * self.save_freq
        if cur_iter >= save_start and cur_iter % save_fren == 0:
            return True
        return False

    def forward_train(self, batch):
        assert self.model.training
        self._hooks("before_forward", self.cur_iter, batch)
        loss, output = self.forward(batch, return_output=True)
        self._hooks("after_forward", self.cur_iter, output)
        return loss

    def forward_eval(self, batch):
        self._hooks("before_eval_forward", self.local_eval_iter(), batch)
        assert not self.model.training
        output = self.forward_model(batch)
        self._hooks("after_eval_forward", self.local_eval_iter(), output)
        return output

    @property
    def local_iter(self):
        # index begin from 1
        return self.cur_iter % self.train_epoch_size + 1

    def cur_epoch(self):
        # epoch from 1
        epoch = (self.cur_iter // self.train_epoch_size) + 1
        return epoch

    @property
    def cur_iter(self):
        if self.execution:
            return self._completed_batches
        if hasattr(self, "lr_scheduler"):
            return self.lr_scheduler.last_iter

    def cur_eval_iter(self, step=None):
        if not hasattr(self, "_eval_iter"):
            self._eval_iter = 0
        if step is not None:
            self._eval_iter += step
        return self._eval_iter

    def set_cur_eval_iter(self):
        self._eval_iter = 0

    def local_eval_iter(self, step=None):
        return self.cur_eval_iter(step)

    def set_train_epoch_size(self):
        self.train_epoch_size = self.data_loaders["train"].get_epoch_size()

    def set_train_batch_size(self):
        loader = self.data_loaders["train"]
        self.train_batch_size = getattr(loader, "batch_size", None)
        if self.train_batch_size is None:
            self.train_batch_size = loader.batch_sampler.batch_size

    def special_bn_init(self):
        for m in self.model.modules():
            if is_bn(m):
                m.eps = 1e-3
                m.momentum = 0.03

    def build_model(self):
        if self.config["runtime"].get("audit_recipe", False):
            from up.utils.general.recipe_audit import rng_snapshot

            # UP builds loaders first; reference-model adapters build the model
            # first. Capture here so the audit records the real initialization point.
            self._before_model_rng = rng_snapshot(self.runtime)
        model_helper_type = self.config["runtime"]["model_helper"]["type"]
        model_helper_kwargs = self.config["runtime"]["model_helper"]["kwargs"]
        model_helper_ins = MODEL_HELPER_REGISTRY[model_helper_type]
        self.model = model_helper_ins(self.config["net"], **model_helper_kwargs)
        self.model = self.model.to(self.device)
        self.runtime.optimize_model(self.model)
        if self.config["runtime"].get("channels_last", False):
            self.model.to(memory_format=torch.channels_last)
        if self.config["runtime"]["special_bn_init"]:
            self.special_bn_init()
        logger.info(print_network(self.model))

    @torch.no_grad()
    def to_onnx(self, save_prefix="model", input_size=None, input_channel=3):
        # Retain the original Python entry as well as the to_onnx CLI.
        from up.utils.general.registry_factory import TOONNX_REGISTRY

        model = self.ema.model if self.ema is not None else self.model
        model = model.module if isinstance(model, DDP) else model
        exporter = TOONNX_REGISTRY[self.config.get("toonnx_type", "base")]
        return exporter(
            self.config, save_prefix, input_size, model, input_channel
        ).process()

    def build_fake_model(self):
        """
        pt_sync_bn can't be deepcopy, replace with solo bn for ema
        """
        net_cfg = self.config["net"]
        normalize = {"type": "solo_bn"}
        flag = False
        for n in net_cfg:
            if "normalize" in n["kwargs"]:
                if "sync_bn" in n["kwargs"]["normalize"]["type"]:
                    flag = True
                    n["kwargs"]["normalize"] = normalize
        if flag:
            logger.info(
                "pt_sync_bn can't be deepcopy, replace with solo bn for ema, \
                load model state to fake model state"
            )
            model_helper_type = self.config["runtime"]["model_helper"]["type"]
            model_helper_kwargs = self.config["runtime"]["model_helper"]["kwargs"]
            model_helper_ins = MODEL_HELPER_REGISTRY[model_helper_type]
            model = model_helper_ins(net_cfg, **model_helper_kwargs)
            model = model.to(self.device)
            if self.config["runtime"]["special_bn_init"]:
                for m in model.modules():
                    if is_bn(m):
                        m.eps = 1e-3
                        m.momentum = 0.03
            model.load(self.model.state_dict())
        else:
            model = self.model
        return model

    @property
    def progress(self):
        # The after_update hook runs before the step counter advances.
        completed = self.cur_iter + int(self._batch_in_progress)
        progress = completed / self.get_total_iter() * 100
        progress = min(max(0, progress), 100)
        if self._progress is not None:
            self._progress.set(progress)
        if self._eta is not None:
            t_avg = (time.time() - self._tik) / max(1.0, completed - self.start_iter)
            eta = (self.get_total_iter() - completed) * t_avg
            self._eta.set(eta)
            if self.cur_iter == self.start_iter:
                self._tik = time.time()
        return progress

    def get_model(self):
        return self.model

    def get_optimizer(self):
        return self.optimizer

    def resume_fp16(self, ckpt):
        if "scaler" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler"])

    def get_fp16_dump_dict(self):
        return {"scaler": self.scaler.state_dict()}

    def get_dump_dict(self):
        model_dict = (
            self.model_components().state_dict()
            if self.execution
            else self.model.state_dict()
        )
        dump_dict = {
            "epoch": self.cur_epoch(),
            "iter": self.cur_iter,
            "optimizer": self.optimizer.state_dict(),
            "model": model_dict,
            "lr_scheduler": self.lr_scheduler.state_dict(),
        }
        if self.fp16 and self.backend == "dist":
            dump_dict.update(self.get_fp16_dump_dict())
        if self.ema is not None:
            dump_dict["ema"] = self.ema.state_dict()
        if self.execution:
            completed = self._completed_batches + int(self._batch_in_progress)
            if self._last_update_batch != completed - 1:
                raise RuntimeError(
                    "Save accumulated training only at an optimizer boundary"
                )
            dump_dict["execution"] = {
                "completed_batches": completed,
                "optimizer_updates": self.optimizer_updates,
                "last_update_batch": self._last_update_batch,
            }
            dump_dict["iter"] = completed
            dump_dict["component_state"] = {
                name: module.training_state()
                for name, module in self.model_components().named_modules()
                if hasattr(module, "training_state")
            }
        return dump_dict

    def forward_model(self, batch):
        if self.ema is not None and not self.model.training:
            return self.ema.model(batch)
        if (
            self.execution.get("unwrap_evaluation", False)
            and getattr(self, "_evaluating_batches", False)
            and isinstance(self.model, DDP)
        ):
            # Official validators use the unwrapped network. Unequal validation
            # shard lengths must not enter DDP's per-forward buffer broadcast.
            return self.model.module(batch)
        return self.model(batch)

    def forward(self, batch, return_output=False):
        if self.backend == "dist" and self.fp16:
            with self.runtime.amp.autocast(enabled=True):
                output = self.forward_model(batch)
        else:
            output = self.forward_model(batch)
        self._temporaries["last_output"] = output
        loss_key = self.execution.get("loss_key")
        if loss_key is not None:
            # Components are logging values, not extra copies of the total loss.
            loss = output[loss_key]
        else:
            losses = [val for name, val in output.items() if name.find("loss") >= 0]
            loss = sum(losses)
        if self.execution.get("scale_loss_by_world_size", False):
            loss = loss * env.world_size
        if return_output:
            return loss, output
        else:
            return loss

    def backward(self, loss):
        if not self.execution:
            self.model.zero_grad()
        elif self.execution.get("zero_grad_before_backward", False):
            # Some reference loops clear after forward, before every backward.
            self.optimizer.zero_grad()
        if self.backend == "dist":
            if self.fp16:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
        else:
            raise NotImplementedError
        self._hooks("after_backward", self.cur_iter, loss)
        return loss

    def update(self):
        max_norm = self.execution.get("clip_max_norm")
        if max_norm is not None:
            if self.fp16:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
        if self.backend == "dist" and self.fp16:
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            updated = self.scaler.get_scale() >= scale
        else:
            self.optimizer.step()
            updated = True
        if self.execution:
            self.optimizer_updates += int(updated)
            if not self.execution.get("zero_grad_before_backward", False):
                self.optimizer.zero_grad()
        self._hooks("after_update", self.cur_iter)

    def get_total_iter(self):
        return self.max_iter
