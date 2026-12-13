"""Experiment orchestration, comparable results and audit exports."""
import csv
import html
import io
import json
import logging
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict
from functools import partial
from pathlib import Path

from lab.benchmarks import BenchmarkProvider, score, summarize
from lab.inference import CONTEXT, GENERATION, InferenceProvider, executable
from lab.models import Model, ModelProvider, file_stamp, fingerprint, sha256
from lab.storage import Store

logger = logging.getLogger(__name__)
SCORE_FIELDS = ("accuracy", "exact_match", "f1", "rouge1", "rouge2", "rougeL")
ORIGINS = ("本地 GGUF", "本地微调", "量化后")


class ExperimentService:
    def __init__(self, store: Store, benchmarks: BenchmarkProvider | None = None):
        self.store = store
        self.benchmarks = benchmarks or BenchmarkProvider()

    def verify_text(self, model: Model) -> dict:
        """Probe both completion formats using the same adapter as Benchmark."""
        if not model.text_supported:
            raise ValueError("仅可验证结构已识别的完整 GGUF 语言模型")
        binary = executable("llama-server")
        path = Path(model.path)
        config = {"engine_sha256": sha256(Path(binary)), "adapter": "llama.cpp /completion",
                  "offline_sandbox": "macos-loopback-v2"}
        with self.store.exclusive():
            if sha256(path) != model.sha256:
                raise ValueError("模型 SHA256 已变化，请重新扫描")
            run_id = self.store.create("text_validation", fingerprint(config), asdict(model), config)
            start = time.monotonic()
            try:
                engine = InferenceProvider(path, self.store.root / run_id / "llama.log",
                                           offline=True, binary=binary)
                with engine:
                    choice = engine.infer("一加一等于？ A. 2 B. 3 C. 4 D. 5\n答案：", 1, choices=True)
                    text = engine.infer("用中文简短介绍北京。\n回答：", 32)
                    if choice.text.strip() not in {"A", "B", "C", "D"} or not text.text.strip():
                        raise ValueError("适配器未产生有效的 ABCD 或自由文本响应")
                self.store.finish(run_id, time.monotonic() - start, {
                    "load_verified": True, "unload_verified": engine.process.proc.poll() is not None,
                    "peak_rss_bytes": engine.process.peak_rss,
                    "choices": asdict(choice), "free_text": asdict(text),
                })
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                self.store.finish(run_id, time.monotonic() - start, error=str(exc))
        return self.store.runs(run_id)[0]

    def batch(self, models: list[Model], tasks: list[tuple[str, str, int]], limit: int,
              offline: bool, resume: str | None = None,
              progress: Callable[[str, int, int], None] | None = None,
              *, generation: dict | None = None) -> Iterator[tuple[str, dict | None, str | None]]:
        if resume and (len(models) != 1 or len(tasks) != 1):
            raise ValueError("恢复实验时请选择一个模型和一个评测项目")
        for model in models:
            for task, split, fewshot in tasks:
                label = f"{model.name} · {task}"
                try:
                    sample_progress = partial(progress, label) if progress else None
                    yield label, self.benchmark(model, task, split, fewshot, limit, offline, resume,
                                                progress=sample_progress, generation=generation), None
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    yield label, None, str(exc)

    def benchmark(self, model: Model, task: str, split: str, fewshot: int = 0,
                  limit: int = 0, offline: bool = False, resume: str | None = None,
                  *, progress: Callable[[int, int], None] | None = None,
                  generation: dict | None = None) -> dict:
        if not model.text_supported:
            raise ValueError("仅允许经过识别的完整 GGUF 语言模型参加文本 Benchmark")
        packages = ModelProvider(self.store).packages()
        if not any(p.kind == "text" and p.ready and p.manifest.get("model") == model.sha256 for p in packages):
            raise ValueError("模型未通过当前适配器验证，或已作为图像生成组件登记")
        generation = dict(generation or {})
        max_tokens = generation.pop("max_tokens", 512)
        if (set(generation) - {"temperature", "top_p", "seed"} or not 1 <= max_tokens <= 2048
                or not 0 <= generation.get("temperature", 0) <= 2
                or not 0 < generation.get("top_p", 1) <= 1):
            raise ValueError("生成参数超出支持范围")
        config, examples = self.benchmarks.dataset(task, split, fewshot, limit)
        choices = task in ("ceval", "cmmlu")
        engine = executable("llama-server")
        version = subprocess.run([engine, "--version"], capture_output=True, text=True,
                                 timeout=10, check=True)
        tokens = 1 if choices else max_tokens
        config.update(
            engine=(version.stdout + version.stderr).strip(),
            engine_sha256=sha256(Path(engine)), context=CONTEXT, gpu_layers=99,
            offline_sandbox="macos-loopback-v2" if offline else None, generation=GENERATION | generation | {"max_tokens": tokens},
            choices_grammar="[ABCD]" if choices else None,
            prompt_set_sha256=fingerprint([asdict(example) for example in examples]),
        )
        protocol = fingerprint(config)
        with self.store.exclusive():
            model_path = Path(model.path)
            model_stamp = file_stamp(model_path.stat())
            if sha256(model_path) != model.sha256:
                raise ValueError("模型 SHA256 已变化，请重新扫描后再运行")
            if resume:
                prior, = self.store.runs(resume)
                if (prior["protocol"] != protocol or prior["model"]["sha256"] != model.sha256
                        or prior["state"] == "complete"):
                    raise ValueError("恢复来源的模型、配置或状态不匹配")
            run_id = self.store.create("benchmark", protocol, asdict(model),
                                       config | {"resumed_from": resume})
            log = self.store.root / run_id / "llama.log"
            start = time.monotonic()
            try:
                completed = set()
                if resume:
                    for index, payload in self.store.samples(resume):
                        self.store.save_sample(run_id, index, payload)
                        completed.add(index)
                inference = InferenceProvider(model_path, log, offline=offline, binary=engine)
                if progress:
                    progress(len(completed), len(examples))
                with inference:
                    for index, example in enumerate(examples):
                        if index in completed:
                            continue
                        reply = inference.infer(example.prompt, tokens, choices=choices,
                                                **({"generation": generation} if generation else {}))
                        if choices and reply.text.strip() not in {"A", "B", "C", "D"}:
                            raise ValueError(f"题目 {index + 1} 返回不兼容的多选格式")
                        if not reply.text.strip():
                            raise ValueError(f"题目 {index + 1} 未返回文本，请检查提示格式和上下文")
                        self.store.save_sample(run_id, index, asdict(example) | asdict(reply) | {
                            "score": score(task, example.expected, reply.text)
                        })
                        if progress and ((index + 1) % 10 == 0 or index + 1 == len(examples)):
                            progress(index + 1, len(examples))
                if file_stamp(model_path.stat()) != model_stamp:
                    raise ValueError("实验期间模型文件发生变化，请重新扫描并从头评测")
                result = summarize(payload for _, payload in self.store.samples(run_id))
                result.update(peak_rss_bytes=inference.process.peak_rss or None,
                              load_seconds=inference.load_seconds, load_verified=True,
                              unload_verified=inference.process.proc.poll() is not None,
                              metal_verified=bool(re.search(
                                  r"using device Metal|offloaded [1-9]\d*/\d+ layers to GPU",
                                  log.read_text(errors="replace"))),
                              performance_scope="resumed_samples_and_current_load" if resume else "single_run")
                self.store.finish(run_id, time.monotonic() - start, result)
            except BaseException as exc:
                logger.exception("评测失败 %s", run_id)
                self.store.finish(run_id, time.monotonic() - start, error=str(exc) or type(exc).__name__)
                if not isinstance(exc, Exception):
                    raise
        return self.store.runs(run_id)[0]

    def comparison(self, protocol: str, *, include_limited: bool = False) -> list[dict]:
        latest = {}
        for run in self.store.runs():
            if (run["kind"] != "benchmark" or run["state"] != "complete"
                    or run["protocol"] != protocol or (run["config"]["limit"] and not include_limited)):
                continue
            model, result = run["model"], run["result"]
            origin = model.get("notes", {}).get("成绩来源") or ORIGINS[0]
            latest.setdefault((model["sha256"], origin), {
                "实验 ID": run["id"], "模型": model["name"], "来源": origin, "SHA256": model["sha256"],
                "量化": model["quantization"], "大小 MB": model["size_bytes"] / 1_000_000,
                "≤350 MB": model["size_bytes"] <= 350_000_000, **result["metrics"],
                "Token/s": result["tokens_per_second"],
                "峰值进程 RSS bytes": result["peak_rss_bytes"],
            })
        return list(latest.values())

    def quantization(self, baseline: dict, variants: list[dict]) -> list[dict]:
        rows = []
        for variant in variants:
            if variant["实验 ID"] == baseline["实验 ID"]:
                continue
            deltas = {f"Δ {key}": variant[key] - baseline[key]
                      for key in (*SCORE_FIELDS, "Token/s", "峰值进程 RSS bytes")
                      if variant.get(key) is not None and baseline.get(key) is not None}
            rows.append(variant | deltas | {"基线实验": baseline["实验 ID"],
                        "Δ 大小 MB": variant["大小 MB"] - baseline["大小 MB"]})
        return rows


class ReportService:
    def __init__(self, store: Store):
        self.store = store

    def export(self, run_id: str, format: str) -> str:
        run, = self.store.runs(run_id)
        if format in ("json", "html"):
            samples = [payload for _, payload in self.store.samples(run_id)]
            report = json.dumps(run | {"samples": samples, "reviews": self.store.reviews(run_id)},
                                indent=2, ensure_ascii=False)
            if format == "json":
                return report
            payload = html.escape(report)
            return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                    '<title>实验报告</title><h1>实验报告</h1>'
                    f'<pre style="white-space:pre-wrap">{payload}</pre></html>')
        if format == "csv":
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            result = run["result"] or {}
            metrics = result.get("metrics", {})
            writer.writerow(["experiment_id", "model_sha256", "size_bytes", "protocol", "state",
                             "sample_count", "output_token_per_second", "peak_rss_bytes",
                             *metrics.keys(), "config", "result", "error"])
            writer.writerow([run_id, run["model"].get("sha256"), run["model"].get("size_bytes"),
                             run["protocol"], run["state"], self.store.sample_count(run_id),
                             result.get("tokens_per_second"), result.get("peak_rss_bytes"),
                             *metrics.values(), json.dumps(run["config"], ensure_ascii=False),
                             json.dumps(result, ensure_ascii=False), run["error"]])
            return buffer.getvalue()
        raise ValueError(f"不支持的报告格式：{format}")
