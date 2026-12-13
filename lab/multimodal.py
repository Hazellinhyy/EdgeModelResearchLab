"""Offline multimodal adapters with component manifests."""
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from lab.inference import (
    InferenceProvider,
    MeasuredProcess,
    executable,
    offline_command,
)
from lab.models import ModelPackage, fingerprint, required_roles, sha256
from lab.storage import Store

COMPONENT_FLAGS = {
    "model": "-m", "diffusion_model": "--diffusion-model", "vae": "--vae",
    "clip_l": "--clip_l", "clip_g": "--clip_g", "t5xxl": "--t5xxl",
    "llm": "--llm", "llm_vision": "--llm_vision",
}
REVIEW_DIMENSIONS = {
    "vision": ("中文描述", "中文问答", "OCR", "图表理解"),
    "image": ("提示词遵循", "物体数量", "颜色准确性", "空间关系", "图片质量"),
}


def components(files: dict[str, Path], expected: dict[str, str] | None = None) -> dict:
    manifest = {}
    unique = {}
    for role, file in files.items():
        path = file.expanduser().resolve(strict=True)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"{role} 需要有效的本地权重文件")
        if path not in unique:
            unique[path] = {"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path)}
        manifest[role] = unique[path]
        if expected is not None and manifest[role]["sha256"] != expected.get(role):
            raise ValueError(f"{role} 权重已变更，请重新扫描并验证组件配置")
    return {"sha256": fingerprint({k: v["sha256"] for k, v in manifest.items()}),
            "size_bytes": sum(item["size_bytes"] for item in unique.values()), "components": manifest}


def offline_evidence() -> dict:
    probe = subprocess.run(
        offline_command([sys.executable, "-c",
                         "import socket; socket.create_connection(('192.0.2.1',443), 2)"], True),
        capture_output=True, text=True, timeout=5, check=False,
    )
    return {"verification": "macos-loopback-v2", "outbound_probe_target": "192.0.2.1:443",
            "outbound_blocked_eperm": "[Errno 1] Operation not permitted" in probe.stderr,
            "outbound_probe_stderr": probe.stderr}


class MultimodalService:
    def __init__(self, store: Store):
        self.store = store

    def run_package(self, package: ModelPackage, prompt: str, *,
                    image: bytes | None = None, mime: str | None = None,
                    generation: dict | None = None, verify: bool = False) -> dict:
        if package.missing:
            raise ValueError("缺少必要组件：" + "、".join(package.missing))
        if not verify and not package.ready:
            raise ValueError("当前适配器尚未验证该组合")
        paths = {role: Path(model.path) for role, model in package.components.items()}
        if package.kind == "vision" and image and mime:
            return self.understand(paths["model"], paths["projector"], image, prompt, mime,
                                   expected=package.manifest)
        if package.kind == "image" and generation is not None:
            return self.generate(paths, prompt, **generation, expected=package.manifest)
        raise ValueError("缺少预期的图片输入或生成配置")

    def understand(self, model: Path, projector: Path, image: bytes, prompt: str, mime: str,
                   *, expected: dict[str, str] | None = None) -> dict:
        if not prompt.strip() or not image or mime not in ("image/png", "image/jpeg"):
            raise ValueError("请输入问题并上传 PNG 或 JPEG")
        if model.resolve() == projector.resolve():
            raise ValueError("主模型与视觉投影组件必须分别提供")
        with self.store.exclusive():
            weights = components({"model": model, "projector": projector}, expected)
            binary = executable("llama-server")
            config = {"prompt": prompt, "mime": mime, "input_sha256": hashlib.sha256(image).hexdigest(),
                      "engine": binary, "engine_sha256": sha256(Path(binary)), "offline_sandbox": True}
            run_id = self.store.create("vision", fingerprint(config), weights, config)
            folder = self.store.root / run_id
            start = time.monotonic()
            try:
                self.store.review(run_id, offline_evidence())
                folder.mkdir()
                path = folder / ("input.png" if mime == "image/png" else "input.jpg")
                path.write_bytes(image)
                with Image.open(path) as uploaded:
                    uploaded.verify()
                engine = InferenceProvider(model, folder / "llama.log", projector=projector,
                                           offline=True, binary=binary)
                with engine:
                    reply = engine.infer(prompt, 512, image=image, mime=mime)
                (folder / "reply.json").write_text(json.dumps(reply.raw, ensure_ascii=False), encoding="utf-8")
                if not reply.text.strip():
                    raise ValueError("引擎未产生图片回答，原始响应已保存")
                self.store.finish(run_id, time.monotonic() - start, asdict(reply) | {
                    "input": str(path), "peak_rss_bytes": engine.process.peak_rss or None,
                    "load_seconds": engine.load_seconds,
                    "unload_verified": engine.process.proc.poll() is not None,
                })
            except BaseException as exc:
                self.store.finish(run_id, time.monotonic() - start, error=str(exc) or type(exc).__name__)
                if not isinstance(exc, Exception):
                    raise
        return self.store.runs(run_id)[0]

    def generate(self, files: dict[str, Path], prompt: str, width: int, height: int,
                 steps: int = 20, seed: int = 42, cfg_scale: float = 1.0,
                 *, expected: dict[str, str] | None = None) -> dict:
        if ("model" in files) == ("diffusion_model" in files) or files.keys() - COMPONENT_FLAGS.keys():
            raise ValueError("请选择一个一体权重或一个 diffusion_model，并填写其所需组件")
        missing = required_roles("image", files) - files.keys()
        if missing:
            raise ValueError("缺少必要组件：" + "、".join(sorted(missing)))
        if (not prompt.strip() or any(n < 128 or n > 2048 or n % 64 for n in (width, height))
                or not 1 <= steps <= 100 or not 1 <= cfg_scale <= 20):
            raise ValueError("检查提示词、分辨率、步数和 CFG scale")
        with self.store.exclusive():
            weights = components(files, expected)
            binary = executable("sd-cli")
            config = {"prompt": prompt, "width": width, "height": height, "steps": steps, "seed": seed,
                      "cfg_scale": cfg_scale, "engine": binary, "engine_sha256": sha256(Path(binary)),
                      "offline_sandbox": True}
            run_id = self.store.create("image", fingerprint(config), weights, config)
            folder = self.store.root / run_id
            output = folder / "output.png"
            command = [binary, "-p", prompt, "-W", str(width), "-H", str(height), "--steps",
                       str(steps), "-s", str(seed), "--cfg-scale", str(cfg_scale), "-o", str(output)]
            for role, component in weights["components"].items():
                command.extend([COMPONENT_FLAGS[role], component["path"]])
            start = time.monotonic()
            try:
                self.store.review(run_id, offline_evidence())
                with MeasuredProcess(command, folder / "sd.log", offline=True) as process:
                    if process.proc.wait(timeout=1800):
                        raise process.failure()
                with Image.open(output) as image:
                    if image.format != "PNG" or image.size != (width, height):
                        raise ValueError("引擎输出 PNG 的尺寸或格式不匹配")
                    image.verify()
                elapsed = time.monotonic() - start
                self.store.finish(run_id, elapsed, {
                    "output": str(output), "output_sha256": sha256(output), "seconds": elapsed,
                    "peak_rss_bytes": process.peak_rss or None,
                    "unload_verified": process.proc.poll() is not None,
                })
            except BaseException as exc:
                self.store.finish(run_id, time.monotonic() - start, error=str(exc) or type(exc).__name__)
                if not isinstance(exc, Exception):
                    raise
        return self.store.runs(run_id)[0]
