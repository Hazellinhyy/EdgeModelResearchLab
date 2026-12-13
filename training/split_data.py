#!/usr/bin/env python3

"""Split reviewed user data at input-group granularity."""
import argparse
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--valid-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (0 < args.valid_ratio < 1 and 0 < args.test_ratio < 1
            and args.valid_ratio + args.test_ratio < 1):
        parser.error("验证及测试比例应大于 0，且总和小于 1")
    raw = Path(__file__).resolve().parents[1] / "data/raw"
    if args.input.resolve().is_relative_to(raw):
        parser.error("请使用自有数据。公开评测文件不可参与训练切分")
    groups = defaultdict(list)
    with args.input.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("review_status") == "UNREVIEWED":
                raise ValueError("候选数据须先人工审核")
            prompt = row.get("prompt") or row.get("input") or row.get("text") or row.get("messages")
            if not prompt:
                raise ValueError("样本缺少输入字段")
            if isinstance(prompt, list) and prompt[-1].get("role") == "assistant":
                prompt = prompt[:-1]
            groups[json.dumps(prompt, ensure_ascii=False, sort_keys=True)].append(row)
    keys = list(groups)
    if len(keys) < 3:
        parser.error("至少需要 3 个不同输入")
    random.Random(args.seed).shuffle(keys)
    valid = max(1, int(len(keys) * args.valid_ratio))
    test = max(1, int(len(keys) * args.test_ratio))
    splits = {"valid": keys[:valid], "test": keys[valid:valid + test], "train": keys[valid + test:]}
    if not splits["train"]:
        parser.error("切分比例导致训练集为空")
    target = args.output_dir.resolve()
    if target.exists():
        parser.error(f"输出目录已存在：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".split-", dir=target.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        for name, selected in splits.items():
            rows = [row for key in selected for row in groups[key]]
            (staging / f"{name}.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
            )
            print(f"{name}: {len(rows)}")
        staging.rename(target)


if __name__ == "__main__":
    main()
