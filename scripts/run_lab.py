"""Command-line entry point for Benchmark and optimization runs."""
import argparse
import json
from pathlib import Path

from lab.benchmarks import BenchmarkProvider
from lab.experiments import ExperimentService
from lab.models import ModelProvider, inspect
from lab.optimization import PTQ_TYPES, TRAIN_METHODS, OptimizationService
from lab.storage import Store


def main() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    validate = actions.add_parser("verify-text")
    validate.add_argument("models", type=Path, nargs="+")
    evaluate = actions.add_parser("benchmark")
    evaluate.add_argument("task", choices=BenchmarkProvider().catalog.keys() - {"ifeval-zh"})
    evaluate.add_argument("split")
    evaluate.add_argument("models", type=Path, nargs="+")
    evaluate.add_argument("--fewshot", type=int, default=0)
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.add_argument("--offline", action="store_true")
    evaluate.add_argument("--resume")
    distill = actions.add_parser("distill")
    distill.add_argument("dataset", type=Path)
    distill.add_argument("revision")
    distill.add_argument("teachers", type=Path, nargs="+")
    train = actions.add_parser("train")
    train.add_argument("method", choices=TRAIN_METHODS)
    train.add_argument("settings", type=Path)
    train.add_argument("revision")
    fuse = actions.add_parser("fuse")
    fuse.add_argument("model", type=Path)
    fuse.add_argument("adapters", type=Path)
    fuse.add_argument("--dequantize", action="store_true")
    convert = actions.add_parser("convert")
    convert.add_argument("model", type=Path)
    convert.add_argument("checkout", type=Path)
    quantize = actions.add_parser("quantize")
    quantize.add_argument("source", type=Path)
    quantize.add_argument("quant", choices=PTQ_TYPES[1:])
    quantize.add_argument("--calibration", type=Path)
    quantize.add_argument("--revision")
    args = parser.parse_args()
    store = Store()
    optimizer = OptimizationService(store)
    if args.action == "benchmark":
        if args.resume and len(args.models) != 1:
            parser.error("--resume requires one model")
        service = ExperimentService(store)
        notes = {model.path: model.notes for model in ModelProvider(store).models()}
        runs = [service.benchmark(inspect(path, notes.get(str(path.resolve()))), args.task, args.split,
                                  args.fewshot, args.limit, args.offline, args.resume)
                for path in args.models]
    elif args.action == "verify-text":
        provider = ModelProvider(store)
        service = ExperimentService(store)
        runs = []
        for path in args.models:
            _, errors = provider.scan(path, explicit=True)
            if errors:
                parser.error(errors[0])
            model = next(asset for asset in provider.models() if asset.path == str(path.resolve()))
            runs.append(service.verify_text(model))
    elif args.action == "distill":
        runs = [optimizer.distill([inspect(path) for path in args.teachers], args.dataset, args.revision)]
    elif args.action == "train":
        runs = [optimizer.train(args.method, args.settings, args.revision)]
    elif args.action == "fuse":
        runs = [optimizer.fuse(args.model, args.adapters, args.dequantize)]
    elif args.action == "convert":
        runs = [optimizer.convert(args.model, args.checkout)]
    else:
        runs = [optimizer.quantize(args.source, args.quant, args.calibration, args.revision)]
    print(json.dumps(runs, ensure_ascii=False, indent=2))
    if any(run["state"] != "complete" for run in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
