"""Fetch pinned public evaluation datasets."""
import argparse

from lab.benchmarks import BenchmarkProvider


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", choices=("ceval", "cmmlu", "mgsm", "lcsts", "cluener", "duie"), nargs="+")
    args = parser.parse_args()
    for task in args.tasks:
        BenchmarkProvider().fetch(task)


if __name__ == "__main__":
    main()
