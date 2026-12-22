"""UP commands for PPO policy search and PAP training configuration."""

from up.utils.general.registry_factory import SUBCOMMAND_REGISTRY

from .subcommand import Subcommand


@SUBCOMMAND_REGISTRY.register("pap")
class Pap(Subcommand):
    def add_subparser(self, name, parser):
        command = parser.add_parser(name, help="search or apply a PAP training policy")
        commands = command.add_subparsers(dest="action", required=True)

        search_parser = commands.add_parser("search", help="run resumable PPO search")
        search_parser.add_argument("--config", required=True)
        search_parser.add_argument("--work-dir", required=True)
        search_parser.add_argument("--pretrained")
        search_parser.add_argument("--train-annotations")
        search_parser.add_argument("--val-annotations")
        search_parser.add_argument("--train-image-root")
        search_parser.add_argument("--val-image-root")
        search_parser.add_argument("--rounds", type=int, default=40)
        search_parser.add_argument("--samples", type=int, default=8)
        search_parser.add_argument("--epochs", type=int, default=1)
        search_parser.add_argument("--workers", type=int, default=1)
        search_parser.add_argument("--gpus-per-candidate", type=int, default=1)
        search_parser.add_argument("--device-groups")
        search_parser.add_argument("--port", type=int, default=23330)
        search_parser.add_argument("--timeout", type=int, default=0)
        search_parser.add_argument("--seed", type=int, default=0)
        search_parser.add_argument("--policy-lr", type=float, default=0.01)
        search_parser.add_argument("--clip-eps", type=float, default=0.1)
        search_parser.add_argument("--update-steps", type=int, default=100)
        search_parser.add_argument("--final-global-batch-size", type=int, default=64)
        search_parser.add_argument("--resume")
        search_parser.set_defaults(run=run_search)

        apply_parser = commands.add_parser("apply", help="write a PAP training config")
        apply_parser.add_argument("--config", required=True)
        apply_parser.add_argument(
            "--policy", required=True, help="policy JSON path or author"
        )
        apply_parser.add_argument("--output-config", required=True)
        apply_parser.add_argument("--run-dir")
        apply_parser.add_argument("--pretrained")
        apply_parser.add_argument("--train-annotations")
        apply_parser.add_argument("--val-annotations")
        apply_parser.add_argument("--train-image-root")
        apply_parser.add_argument("--val-image-root")
        apply_parser.add_argument("--epochs", type=int)
        apply_parser.add_argument("--global-batch-size", type=int, default=64)
        apply_parser.set_defaults(run=run_apply)
        return command


def run_search(args):
    from up.tasks.det.plugins.pap.search.engine import search

    if args.rounds < 1 or args.samples < 2 or args.workers < 1:
        raise SystemExit(
            "rounds/workers must be positive and samples must be at least 2"
        )
    if args.gpus_per_candidate < 1 or args.final_global_batch_size < 1:
        raise SystemExit("GPU count and final global batch size must be positive")
    search(args)


def run_apply(args):
    from up.tasks.det.plugins.pap.search.engine import apply_policy

    if args.global_batch_size < 1:
        raise SystemExit("--global-batch-size must be positive")
    apply_policy(args)
