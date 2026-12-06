import argparse
import json
from pathlib import Path

from .configs import EXPERIMENTS
from .data import OUTPUT, prepare
from .results import replay_epoch_budget, summarize


def add_options(parser, *, archive=False, output=True, device=False):
    if archive:
        parser.add_argument("--archive", type=Path, required=True, help="Path to the original dataset ZIP")
    if output:
        parser.add_argument("--output", type=Path, default=OUTPUT, help=f"PyTorch output directory (default: {OUTPUT})")
    if device:
        parser.add_argument("--device", help="cpu, mps, cuda or cuda:N (default: auto-detect)")


def main():
    parser = argparse.ArgumentParser(description="PyTorch whole-image traffic sign experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    add_options(commands.add_parser("prepare", help="Build and inspect the data split"), archive=True)
    smoke_parser = commands.add_parser("smoke", help="Run a small train/eval check for both models")
    add_options(smoke_parser, archive=True, device=True)
    smoke_parser.add_argument("--check-ablations", action="store_true")
    smoke_parser.add_argument("--pretrained", action="store_true", help="Also load the ImageNet weights")
    train_parser = commands.add_parser("run", help="Train a named experiment")
    train_parser.add_argument("name", choices=sorted(EXPERIMENTS), metavar="EXPERIMENT")
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--no-progress", action="store_true")
    train_parser.add_argument("--adaptive-budget", action="store_true",
                              help="Check validation improvement at 20 and 40 epochs, with a 60-epoch limit")
    add_options(train_parser, archive=True, device=True)
    commands.add_parser("list", help="List available experiment names")
    add_options(commands.add_parser("summarize", help="Write comparison.csv"))
    replay_parser = commands.add_parser("replay", help="Replay the epoch budget for completed 40-epoch runs")
    add_options(replay_parser)
    replay_parser.add_argument("--patience", type=int, default=6)
    test_parser = commands.add_parser("test", help="Evaluate a saved run on the held-out test set")
    test_parser.add_argument("run_dir", type=Path)
    add_options(test_parser, archive=True, device=True)
    predict_parser = commands.add_parser("predict", help="Predict the class of an entire image")
    predict_parser.add_argument("run_dir", type=Path)
    predict_parser.add_argument("image", type=Path)
    add_options(predict_parser, output=False, device=True)

    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive, args.output)
    elif args.command == "list":
        print("\n".join(sorted(EXPERIMENTS)))
    elif args.command == "summarize":
        summarize(args.output)
    elif args.command == "replay":
        replay_epoch_budget(args.output, args.patience)
    else:
        from .training import evaluate_test, predict_image, run, smoke

        if args.command == "smoke":
            smoke(args.archive, args.output, args.device, check_ablations=args.check_ablations,
                  pretrained=args.pretrained)
        elif args.command == "run":
            run(args.name, args.archive, args.output, args.device, seed=args.seed,
                progress=not args.no_progress, adaptive_budget=args.adaptive_budget)
        elif args.command == "test":
            print(json.dumps(evaluate_test(args.run_dir, args.archive, args.output, args.device)))
        elif args.command == "predict":
            print(json.dumps(predict_image(args.run_dir, args.image, args.device)))


if __name__ == "__main__":
    main()
