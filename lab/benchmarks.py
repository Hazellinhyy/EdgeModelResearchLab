"""Versioned Chinese benchmark adapters. Network access is confined to fetch()."""
import csv
import hashlib
import io
import itertools
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import requests
import yaml
from huggingface_hub import hf_hub_download, snapshot_download

from lab.models import fingerprint, sha256
from lab.paths import ROOT, datasets_dir

OPTIONS = "ABCD"
PROTOCOL = "zh-gguf-v2"
HEADER = "以下是关于{subject}的中文单项选择题。每题只输出一个选项字母。\n\n"
PROMPTS = {
    "mgsm": "请解答以下数学题。将最终数字写在最后一行，格式为「答案：数字」。\n",
    "lcsts": "请为以下中文文本写一句简短的中文摘要，只输出摘要。\n",
    "cluener": (
        "抽取命名实体，输出 JSON 数组，每项是 [类型, 实体原文, 起始字符索引, 结束字符索引]。"
        "索引从0开始且包括结尾。类型：address, book, company, game, government, "
        "movie, name, organization, position, scene。无实体返回 []。\n"
    ),
    "duie": (
        "抽取文本中的关系，输出 JSON 数组，每项包含 subject、subject_type、predicate、"
        "object、object_type。object 和 object_type 均为对象，主客体角色以 @value 表示。"
        "使用提供的关系模式；无关系返回 []。\n"
    ),
}


@dataclass(frozen=True)
class Example:
    key: str
    subject: str
    prompt: str
    expected: Any
    categories: tuple[str, ...] = ()


class BenchmarkProvider:
    def __init__(self, root: Path | None = None):
        self.root = root or datasets_dir()
        self.catalog = yaml.safe_load((ROOT / "config/datasets.yaml").read_text())

    def fetch(self, task: str) -> None:
        spec = self.catalog[task]
        target = self.root / task / spec["revision"]
        target.mkdir(parents=True, exist_ok=True)
        if task == "ceval":
            snapshot_download(spec["repo"], repo_type="dataset", revision=spec["revision"],
                              local_dir=target, allow_patterns="*/*.parquet")
        elif task == "cmmlu":
            url = f'{spec["source"]}/archive/{spec["revision"]}.tar.gz'
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
                for member in archive.getmembers():
                    parts = Path(member.name).parts
                    if (member.isfile() and len(parts) == 4 and parts[1] == "data"
                            and parts[2] in ("dev", "test") and parts[3].endswith(".csv")):
                        dest = target / parts[2] / parts[3]
                        dest.parent.mkdir(exist_ok=True)
                        dest.write_bytes(archive.extractfile(member).read())
        elif task in ("mgsm", "lcsts"):
            hf_hub_download(spec["repo"], spec.get("file", "mgsm_zh.tsv"), repo_type="dataset",
                            revision=spec["revision"], local_dir=target)
        elif "archive" in spec:
            response = requests.get(spec["archive"], timeout=120)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != spec["revision"]:
                raise ValueError("官方数据压缩包 SHA256 与锁定版本不匹配")
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                for member, filename in spec["members"].items():
                    (target / filename).write_bytes(archive.read(member))
        else:
            raise ValueError("没有已验证的下载来源")

    def availability(self, task: str, split: str, fewshot: int = 0) -> tuple[bool, str]:
        spec = self.catalog[task]
        if split not in spec["splits"]:
            return False, "暂无已验证的中文数据和评分器"
        if task == "lcsts" and find_spec("rouge_score") is None:
            return False, "请先安装 benchmark 评分依赖组"
        folder = self.root / task / spec["revision"]
        try:
            if task in ("ceval", "cmmlu"):
                files, _ = self._multiple_choice(task, folder, spec, split, fewshot)
            else:
                files, _ = self._generation(task, folder, split)
        except FileNotFoundError:
            return False, "数据未下载或分片不完整"
        missing = [path.name for path in files if not path.is_file() or path.stat().st_size == 0]
        return (False, "缺少 " + "、".join(missing[:4])) if missing else (True, "可运行")

    def dataset(self, task: str, split: str, fewshot: int, limit: int = 0) -> tuple[dict, list[Example]]:
        spec = self.catalog[task]
        if split not in spec["splits"]:
            raise ValueError(f"{spec['name']} 不支持此评测集")
        if not 0 <= fewshot <= 5 or (fewshot and task not in ("ceval", "cmmlu")) or limit < 0:
            raise ValueError("Few-shot 仅适用于多选任务，范围为 0–5，样本上限不得为负")
        revision, source = spec["revision"], spec["source"]
        folder = self.root / task / revision
        if task in ("ceval", "cmmlu"):
            files, examples = self._multiple_choice(task, folder, spec, split, fewshot)
        else:
            files, examples = self._generation(task, folder, split)
        digest = {str(path.relative_to(folder)): sha256(path) for path in files}
        rows = list(itertools.islice(examples, limit or None))
        if not rows:
            raise ValueError("评测集为空")
        expected_count = spec.get("counts", {}).get(split, spec.get("rows"))
        if expected_count and len(rows) != min(expected_count, limit or expected_count):
            raise ValueError(f"数据样本数与锁定版本不匹配：{len(rows)}")
        if any(row.expected is None for row in rows):
            raise ValueError("此数据版本没有完整答案，请确认选择了带标签的评测集")
        config = {
            "task": task, "split": split, "fewshot": fewshot, "limit": limit,
            "dataset_revision": revision, "source": source, "files": digest,
            "protocol_version": PROTOCOL, "prompt_template": HEADER if task in ("ceval", "cmmlu") else PROMPTS[task],
            "dataset_digest": fingerprint(digest),
        }
        return config, rows

    def _multiple_choice(self, task: str, folder: Path, spec: dict, split: str,
                         fewshot: int) -> tuple[list[Path], Iterator[Example]]:
        parquet = task == "ceval"
        paths = (sorted(folder.glob(f"*/{split}-*.parquet")) if parquet
                 else sorted((folder / split).glob("*.csv")))
        if len(paths) != spec["subjects"]:
            raise FileNotFoundError(f"数据集缺失或不完整：{folder} / {split}")
        dev = [p.parent / "dev-00000-of-00001.parquet" if parquet
               else folder / "dev" / p.name for p in paths]
        mapping = json.loads((ROOT / "config/cmmlu_categories.json").read_text()) if not parquet else {}

        def rows(path: Path) -> Iterator[dict]:
            if parquet:
                from pyarrow.parquet import ParquetFile

                for batch in ParquetFile(path).iter_batches(batch_size=128):
                    yield from batch.to_pylist()
            else:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    yield from csv.DictReader(stream)

        def question(row: dict) -> str:
            stem = row["question" if parquet else "Question"]
            return stem + "\n" + "\n".join(f"{letter}. {row[letter]}" for letter in OPTIONS) + "\n答案："

        def answer(row: dict) -> str | None:
            value = row.get("answer") or row.get("Answer")
            return value if value in tuple(OPTIONS) else None

        def examples() -> Iterator[Example]:
            for path, dev_path in zip(paths, dev, strict=True):
                subject = path.parent.name if parquet else path.stem
                title = mapping.get("name_en2zh", {}).get(subject, subject)
                prefix = HEADER.format(subject=title)
                if fewshot:
                    demos = list(rows(dev_path))[:fewshot]
                    if len(demos) != fewshot or any(answer(row) is None for row in demos):
                        raise ValueError(f"{subject} 的开发集示例数量或标签无效")
                    prefix += "".join(f"{question(row)}{answer(row)}\n\n" for row in demos)
                tags = set(mapping.get("subcategories", {}).get(subject, []))
                groups = tuple(group for group, members in mapping.get("categories", {}).items()
                               if tags.intersection(members))
                for index, row in enumerate(rows(path)):
                    yield Example(f"{subject}:{index}", subject, prefix + question(row), answer(row), groups)

        return paths + (dev if fewshot else []), examples()

    def _generation(self, task: str, folder: Path, split: str) -> tuple[list[Path], Iterator[Example]]:
        if task == "mgsm":
            path = folder / "mgsm_zh.tsv"

            def mgsm() -> Iterator[Example]:
                with path.open(encoding="utf-8", newline="") as stream:
                    for index, (question, answer) in enumerate(csv.reader(stream, delimiter="\t")):
                        yield Example(str(index), "zh", PROMPTS[task] + question, answer)

            return [path], mgsm()
        path = folder / ("test.json" if task == "lcsts" else f"{split}.jsonl")
        schema = folder / "schema.jsonl"

        def examples() -> Iterator[Example]:
            extra = schema.read_text(encoding="utf-8").strip() + "\n" if task == "duie" else ""
            with path.open(encoding="utf-8") as stream:
                for index, line in enumerate(stream):
                    row = json.loads(line)
                    if task == "lcsts":
                        reference = row["output"].strip() or None
                        prefix = "在本任务中，您将获得一段文本，您的任务是生成该文本的摘要。"
                        text = row["input"].removeprefix(prefix)
                        yield Example(str(index), split, PROMPTS[task] + text, reference)
                        continue
                    elif task == "cluener":
                        reference = [[kind, word, *span] for kind, words in row["label"].items()
                                     for word, spans in words.items() for span in spans]
                    else:
                        reference = row["spo_list"]
                    yield Example(str(index), split, PROMPTS[task] + extra + row["text"], reference)

        return [path, *([schema] if task == "duie" else [])], examples()


def normalized_number(text: str) -> Decimal | None:
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    match = re.fullmatch(r"(?:答案[：:]\s*|####\s*)?([+-]?\d[\d,]*(?:\.\d+)?)\s*[。.]?", tail)
    if match:
        try:
            return Decimal(match[1].replace(",", ""))
        except InvalidOperation:
            pass
    return None


class Characters:
    def tokenize(self, text: str) -> list[str]:
        return [char for char in text if not char.isspace()]


def extraction_set(task: str, rows: Any) -> set[str]:
    if not isinstance(rows, list):
        raise TypeError("抽取结果须为 JSON 数组")
    items = set()
    for row in rows:
        if task == "cluener":
            if (not isinstance(row, list) or len(row) != 4
                    or not all(isinstance(x, str) for x in row[:2])
                    or not all(type(x) is int for x in row[2:])):
                raise ValueError("无效的实体")
            items.add(json.dumps(row, ensure_ascii=False))
        else:
            keys = ("subject", "subject_type", "predicate", "object", "object_type")
            if not isinstance(row, dict) or not all(key in row for key in keys):
                raise ValueError("无效的关系")
            items.add(json.dumps({key: row[key] for key in keys}, sort_keys=True, ensure_ascii=False))
    return items


def score(task: str, expected: Any, output: str) -> dict:
    if task in ("ceval", "cmmlu"):
        return {"accuracy": int(output.strip() == expected)}
    if task == "mgsm":
        reference = normalized_number(expected)
        if reference is None:
            raise ValueError("MGSM 标签无法解析")
        correct = int(normalized_number(output) == reference)
        return {"accuracy": correct, "exact_match": correct}
    if task == "lcsts":
        from rouge_score.rouge_scorer import RougeScorer

        rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=Characters())
        return {name: result.fmeasure for name, result in rouge.score(expected, output).items()} | {
            "summary_length": len(Characters().tokenize(output))
        }
    reference = extraction_set(task, expected)
    try:
        predicted = extraction_set(task, json.loads(output))
    except (ValueError, TypeError):
        return {"tp": 0, "fp": 1, "fn": len(reference), "exact_match": 0, "invalid_json": 1}
    return {"tp": len(reference & predicted), "fp": len(predicted - reference),
            "fn": len(reference - predicted), "exact_match": int(predicted == reference), "invalid_json": 0}


def summarize(samples: Iterator[dict]) -> dict:
    totals: dict[str, float] = defaultdict(float)
    subjects: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    count = tokens = 0
    latency = generation_ms = 0.0
    for row in samples:
        count += 1
        tokens += row["tokens"]
        latency += row["seconds"]
        generation_ms += row["generation_ms"] or 0
        for key, value in row["score"].items():
            totals[key] += value
        if "accuracy" in row["score"]:
            for bucket, name in [(subjects, row["subject"]), *((groups, c) for c in row["categories"])]:
                bucket[name][0] += row["score"]["accuracy"]
                bucket[name][1] += 1
    if not count:
        raise ValueError("无有效样本")
    metrics = {key: value / count for key, value in totals.items() if key not in ("tp", "fp", "fn")}
    if "tp" in totals:
        tp, fp, fn = (totals[key] for key in ("tp", "fp", "fn"))
        metrics.update(precision=tp / (tp + fp) if tp + fp else 0,
                       recall=tp / (tp + fn) if tp + fn else 0,
                       f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0)
    return {
        "count": count, "metrics": metrics, "seconds_per_sample": latency / count,
        "tokens_per_second": tokens / latency if latency else None,
        "decode_tokens_per_second": (tokens * 1000 / generation_ms if generation_ms > count else None),
        "subject_accuracy": {key: hits / n for key, (hits, n) in subjects.items()},
        "category_accuracy": {key: hits / n for key, (hits, n) in groups.items()},
    }
