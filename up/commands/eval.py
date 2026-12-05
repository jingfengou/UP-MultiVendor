import json

from up.utils.general.registry_factory import EVALUATOR_REGISTRY, SUBCOMMAND_REGISTRY

from .subcommand import Subcommand


@SUBCOMMAND_REGISTRY.register("eval")
class Eval(Subcommand):
    def add_subparser(self, name, parser):
        parser = parser.add_parser(name, help="score saved predictions on the CPU")
        evaluators = parser.add_subparsers(dest="evaluator", required=True)
        for name, evaluator in EVALUATOR_REGISTRY.items():
            score = getattr(evaluator, "score_predictions", None)
            if callable(score):
                aliases = (
                    ["coco"]
                    if name == "COCO" and "coco" not in EVALUATOR_REGISTRY
                    else []
                )
                command = evaluators.add_parser(name, aliases=aliases)
                command.add_argument(
                    "--predictions", required=True, help="prediction file"
                )
                command.add_argument(
                    "--annotations",
                    required=True,
                    help="ground truth for this evaluator",
                )
                command.set_defaults(run=_main, score=score)
        return parser


def _main(args):
    print(json.dumps(args.score(args.predictions, args.annotations), indent=2))
