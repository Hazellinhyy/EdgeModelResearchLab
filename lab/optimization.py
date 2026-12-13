"""Reproducible candidate generation, MLX LoRA and GGUF PTQ runs."""
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import yaml

from lab.inference import InferenceProvider, executable
from lab.models import Model, fingerprint, inspect, sha256
from lab.paths import datasets_dir
from lab.storage import Store

TRAIN_METHODS = ("lora", "qlora")
PTQ_TYPES = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K", "IQ2_XXS")


def split_manifest(folder: Path, revision: str) -> dict:
    if not revision.strip():
        raise ValueError("需要训练数据版本")
    files = {key: (folder / f"{name}.jsonl").resolve(strict=True)
             for key, name in (("train", "train"), ("validation", "valid"), ("test", "test"))}
    seen: dict[str, str] = {}
    for split, path in files.items():
        if path.is_relative_to(datasets_dir()):
            raise ValueError("公开评测集目录不可用于训练流程")
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("review_status") == "UNREVIEWED":
                    raise ValueError(f"{path} 含有未审核的候选输出")
                prompt = row.get("prompt") or row.get("input") or row.get("text") or row.get("messages")
                if not prompt:
                    raise ValueError(f"{path} 有样本缺少输入")
                if isinstance(prompt, list) and prompt[-1].get("role") == "assistant":
                    prompt = prompt[:-1]
                key = fingerprint(prompt)
                if seen.setdefault(key, split) != split:
                    raise ValueError(f"{path} 与另一数据分割存在重复输入")
                count += 1
        if not count:
            raise ValueError(f"{path} 无数据")
    return {"revision": revision, "splits": {key: {"path": str(path), "sha256": sha256(path)}
                                              for key, path in files.items()}}


def tree_manifest(folder: Path) -> dict:
    files = {str(p.relative_to(folder)): sha256(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and ".cache" not in p.relative_to(folder).parts}
    if not files:
        raise ValueError(f"目录没有本地产物：{folder}")
    return {"path": str(folder), "sha256": fingerprint(files), "files": files}


class OptimizationService:
    def __init__(self, store: Store):
        self.store = store

    def _run(self, method: str, model: dict, config: dict, work: Callable[[Path], dict]) -> dict:
        with self.store.exclusive():
            run_id = self.store.create(method, fingerprint(config), model, config)
            start = time.monotonic()
            try:
                path = self.store.root / run_id
                path.mkdir()
                result = work(path)
                self.store.finish(run_id, time.monotonic() - start, result)
            except BaseException as exc:
                self.store.finish(run_id, time.monotonic() - start, error=str(exc) or type(exc).__name__)
                if not isinstance(exc, Exception):
                    raise
        return self.store.runs(run_id)[0]

    def distill(self, teachers: list[Model], dataset: Path, revision: str) -> dict:
        data = split_manifest(dataset, revision)
        if not teachers:
            raise ValueError("至少选择一个教师模型")
        binary = executable("llama-server")
        config = {"data": data, "teachers": [asdict(model) for model in teachers],
                  "engine": binary, "engine_sha256": sha256(Path(binary)),
                  "max_tokens": 512, "offline_sandbox": True}

        def work(folder: Path) -> dict:
            source = Path(data["splits"]["train"]["path"])
            output = folder / "candidates.jsonl"
            with output.open("x", encoding="utf-8") as stream:
                for index, teacher in enumerate(teachers):
                    if sha256(Path(teacher.path)) != teacher.sha256:
                        raise ValueError(f"教师模型已变化：{teacher.path}")
                    with (
                        InferenceProvider(Path(teacher.path), folder / f"teacher-{index}.log",
                                          offline=True, binary=binary) as engine,
                        source.open(encoding="utf-8") as rows,
                    ):
                        for line in rows:
                            prompt = json.loads(line)["prompt"]
                            reply = engine.infer(prompt, 512)
                            stream.write(json.dumps({
                                "prompt": prompt, "completion": reply.text,
                                "teacher_sha256": teacher.sha256, "review_status": "UNREVIEWED",
                                "raw": reply.raw,
                            }, ensure_ascii=False) + "\n")
                            stream.flush()
            return {"output": str(output), "sha256": sha256(output)}

        return self._run("distillation-candidates", asdict(teachers[0]), config, work)

    def train(self, method: str, settings: Path, revision: str) -> dict:
        if method not in TRAIN_METHODS:
            raise ValueError("当前训练执行器支持 LoRA / QLoRA")
        config = yaml.safe_load(settings.read_text())
        model = Path(config["model"]).expanduser().resolve(strict=True)
        model_settings = json.loads((model / "config.json").read_text())
        if bool(model_settings.get("quantization") or model_settings.get("quantization_config")) != (method == "qlora"):
            raise ValueError("QLoRA 需要已量化的本地 MLX 模型，LoRA 需要未量化模型")
        data = Path(config["data"]).expanduser().resolve(strict=True)
        manifest = split_manifest(data, revision)
        config.update(model=str(model), data=str(data), train=True, test=False, fine_tune_type="lora")
        artifact = tree_manifest(model)

        def work(folder: Path) -> dict:
            target = folder / "adapters"
            options = config | {"adapter_path": str(target)}
            options.pop("resume_adapter_file", None)
            path = folder / "config.yaml"
            path.write_text(yaml.safe_dump(options))
            self._execute([sys.executable, "-m", "mlx_lm", "lora", "--config", str(path)],
                          folder / "train.log")
            if not (target / "adapters.safetensors").is_file():
                raise ValueError("训练未生成 adapter")
            return {"artifact": tree_manifest(target)}

        return self._run(method, artifact, {"settings": config, "data": manifest}, work)

    def fuse(self, model: Path, adapters: Path, dequantize: bool = False) -> dict:
        model, adapters = model.resolve(strict=True), adapters.resolve(strict=True)
        artifact, adapter = tree_manifest(model), tree_manifest(adapters)

        def work(folder: Path) -> dict:
            target = folder / "fused"
            command = [sys.executable, "-m", "mlx_lm", "fuse", "--model", str(model),
                       "--adapter-path", str(adapters), "--save-path", str(target)]
            if dequantize:
                command.append("--dequantize")
            self._execute(command, folder / "fuse.log")
            return {"artifact": tree_manifest(target)}

        return self._run("lora-fusion", artifact, {"adapter": adapter, "dequantize": dequantize}, work)

    def quantize(self, source: Path, quant: str, calibration: Path | None = None,
                 revision: str | None = None) -> dict:
        if quant not in PTQ_TYPES or quant == "F16":
            raise ValueError("选择有效的 GGUF 事后量化类型")
        artifact = inspect(source)
        quantizer = executable("llama-quantize")
        config = {"quant": quant, "quantizer_sha256": sha256(Path(quantizer))}
        if calibration:
            calibration = calibration.resolve(strict=True)
            if not revision or calibration.is_relative_to(datasets_dir()):
                raise ValueError("校准仅接受自有训练语料，并须记录数据版本")
            config["calibration"] = {"path": str(calibration), "sha256": sha256(calibration),
                                     "revision": revision}

        def work(folder: Path) -> dict:
            if sha256(source) != artifact.sha256:
                raise ValueError("量化源文件已变化")
            target = folder / f"model-{quant}.gguf"
            command = [quantizer]
            if calibration:
                matrix = folder / "imatrix.gguf"
                self._execute([executable("llama-imatrix"), "-m", str(source), "-f", str(calibration),
                               "-o", str(matrix), "-ngl", "99"], folder / "imatrix.log")
                command.extend(["--imatrix", str(matrix)])
            self._execute([*command, str(source), str(target), quant], folder / "quantize.log")
            result = inspect(target)
            return {"artifact": asdict(result), "within_350_mb": result.within_budget}

        return self._run("ptq-imatrix" if calibration else "ptq", asdict(artifact), config, work)

    def convert(self, model: Path, checkout: Path) -> dict:
        model = model.resolve(strict=True)
        converter = (checkout / "convert_hf_to_gguf.py").resolve(strict=True)
        artifact = tree_manifest(model)

        def work(folder: Path) -> dict:
            target = folder / "model-f16.gguf"
            self._execute([sys.executable, str(converter), str(model), "--outfile", str(target),
                           "--outtype", "f16"], folder / "convert.log")
            result = inspect(target)
            return {"artifact": asdict(result), "within_350_mb": result.within_budget}

        return self._run("gguf-conversion", artifact, {"converter_sha256": sha256(converter)}, work)

    @staticmethod
    def _execute(command: list[str], log: Path) -> None:
        with log.open("xb") as output:
            subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True,
                           env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
