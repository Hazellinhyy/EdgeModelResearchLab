import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import requests
from gguf import GGUFWriter
from streamlit.testing.v1 import AppTest

from lab.benchmarks import BenchmarkProvider, Example, score
from lab.experiments import ExperimentService, ReportService
from lab.inference import InferenceProvider
from lab.models import ModelProvider, inspect, sha256
from lab.multimodal import components
from lab.optimization import split_manifest
from lab.paths import ROOT
from lab.storage import Store


@pytest.fixture
def gguf(tmp_path: Path) -> Path:
    path = tmp_path / "sample.GGUF"
    writer = GGUFWriter(path, "llama")
    writer.add_name("测试模型")
    writer.add_tokenizer_model("llama")
    for name in ("token_embd.weight", "output_norm.weight", "blk.0.attn_q.weight"):
        writer.add_tensor(name, np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_registry_and_true_metadata(tmp_path: Path, gguf: Path) -> None:
    store = Store(tmp_path / "results")
    provider = ModelProvider(store)
    assert provider.scan(tmp_path) == (1, [])
    model, = provider.models()
    assert (model.name, model.architecture, model.tokenizer["model"]) == ("测试模型", "llama", "llama")
    assert model.sha256 == hashlib.sha256(gguf.read_bytes()).hexdigest()
    assert model.parameter_count is None and model.quantization is None
    assert replace(model, size_bytes=350_000_000).within_budget
    assert not replace(model, size_bytes=350_000_001).within_budget
    provider.annotate(model.path, {"中文支持": "待验证"})
    assert ModelProvider(Store(store.root)).models()[0].notes["中文支持"] == "待验证"
    provider.remove(model.path)
    assert provider.scan(tmp_path) == (0, [])
    assert not provider.models()
    assert provider.scan(gguf, explicit=True) == (1, [])


def test_missing_or_corrupt_files(tmp_path: Path) -> None:
    provider = ModelProvider(Store(tmp_path / "results"))
    with pytest.raises(FileNotFoundError):
        provider.scan(tmp_path / "absent")
    invalid = tmp_path / "corrupt.gguf"
    invalid.write_bytes(b"GGUF")
    assert provider.scan(invalid)[0] == 0
    with pytest.raises(ValueError):
        inspect(invalid)


def test_benchmark_scores() -> None:
    assert score("ceval", "D", "D\n") == {"accuracy": 1}
    assert score("mgsm", "1000", "推理过程\n答案：1,000.0")["exact_match"] == 1
    assert score("mgsm", "1000", "答案：1")["exact_match"] == 0
    assert score("lcsts", "中文摘要", "中文摘要")["rouge2"] == 1
    assert score("cluener", [["name", "张三", 0, 1]], '[["name","张三",0,1]]')["tp"] == 1
    assert score("cluener", [], "bad")["invalid_json"] == 1
    spo = {"subject": "某公司", "subject_type": "企业", "predicate": "董事长",
           "object": {"@value": "张三"}, "object_type": {"@value": "人物"}}
    assert score("duie", [spo], json.dumps([spo]))["exact_match"] == 1


def test_dataset_failures(tmp_path: Path) -> None:
    provider = BenchmarkProvider(tmp_path)
    with pytest.raises(FileNotFoundError):
        provider.dataset("ceval", "val", 0)
    with pytest.raises(ValueError, match="评测集"):
        provider.dataset("cmmlu", "val", 0)
    with pytest.raises(ValueError, match="Few-shot"):
        provider.dataset("mgsm", "test", 1)


def test_history_comparison_report_and_resume(tmp_path: Path, gguf: Path, monkeypatch) -> None:
    store = Store(tmp_path / "results")
    provider = BenchmarkProvider(tmp_path)
    monkeypatch.setattr(provider, "dataset", lambda *_: (
        {"task": "ceval", "split": "test", "limit": 0, "fewshot": 0, "revision": "test-fixture"},
        [Example("1", "数学", "示例 1", "A"), Example("2", "数学", "示例 2", "B")],
    ))
    model = inspect(gguf)
    service = ExperimentService(store, provider)
    version_command = next(path for path in ("/usr/bin/true", "/bin/true") if Path(path).is_file())
    monkeypatch.setattr("lab.experiments.executable", lambda _: version_command)
    monkeypatch.setattr("lab.models.executable", lambda _: version_command)
    ModelProvider(store).scan(gguf)
    verified_id = store.create("text_validation", "test", {"sha256": model.sha256},
                               {"engine_sha256": sha256(Path(version_command))})
    store.finish(verified_id, 0, {"load_verified": True})
    # Ignore host-specific --version semantics for the fake engine.
    monkeypatch.setattr("lab.experiments.subprocess.run", lambda *_, **__: type(
        "Version", (), {"stdout": "mock", "stderr": ""}
    )())
    invoked = []

    class FakeEngine:
        def __init__(self, path, log, **kwargs):
            self.log = log
            self.process = type("Process", (), {
                "peak_rss": 12, "proc": type("Proc", (), {"poll": lambda _: 0})()
            })()
            self.load_seconds = 0.1

        def __enter__(self):
            self.log.parent.mkdir()
            self.log.write_text("")
            return self

        def __exit__(self, *args):
            pass

        def infer(self, prompt, *args, **kwargs):
            from lab.inference import Reply

            invoked.append(prompt)
            if len(invoked) == 2:
                raise TimeoutError("超时")
            return Reply("A" if prompt.endswith("1") else "B", {}, 1, 1, None)

    monkeypatch.setattr("lab.experiments.InferenceProvider", FakeEngine)
    failed = service.benchmark(model, "ceval", "test")
    assert failed["state"] == "failed"
    assert len(list(store.samples(failed["id"]))) == 1
    with pytest.raises(ValueError, match="配置"):
        service.benchmark(model, "ceval", "test", offline=True, resume=failed["id"])
    fresh = service.benchmark(model, "ceval", "test", resume=failed["id"])
    assert fresh["result"]["metrics"]["accuracy"] == 1
    assert invoked.count("示例 1") == 1
    assert store.runs(failed["id"])[0]["state"] == "failed"
    assert len(service.comparison(fresh["protocol"])) == 1
    report = ReportService(store)
    assert len(json.loads(report.export(fresh["id"], "json"))["samples"]) == 2
    assert model.sha256 in report.export(fresh["id"], "csv")
    assert "<!doctype html>" in report.export(fresh["id"], "html")


def test_timeout_service_unavailable_and_memory_error(tmp_path: Path, monkeypatch) -> None:
    failed_engine = tmp_path / "fake-llama"
    failed_engine.write_text("#!/bin/sh\nexit 1\n")
    failed_engine.chmod(0o755)
    model = tmp_path / "model.gguf"
    model.touch()
    inference = InferenceProvider(model, tmp_path / "engine.log", binary=str(failed_engine))

    def timeout(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(inference.http, "post", timeout)
    with pytest.raises(TimeoutError, match="推理超时"):
        inference.infer("测试", 1)
    with pytest.raises(RuntimeError, match="退出"), inference:
        pytest.fail("Unavailable process must not load")
    (tmp_path / "engine.log").write_text("Metal allocation failed: out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        raise inference.process.failure()


def test_components_and_training_splits(tmp_path: Path, gguf: Path) -> None:
    with pytest.raises(FileNotFoundError):
        components({"model": gguf, "projector": tmp_path / "absent"})
    bundle = components({"model": gguf, "second_role": gguf})
    assert bundle["size_bytes"] == gguf.stat().st_size
    for name in ("train", "valid", "test"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps({"prompt": name}) + "\n")
    assert split_manifest(tmp_path, "v1")["revision"] == "v1"
    (tmp_path / "test.jsonl").write_text('{"prompt":"train"}\n')
    with pytest.raises(ValueError, match="重复"):
        split_manifest(tmp_path, "v1")


def test_streamlit_routes(tmp_path: Path, monkeypatch) -> None:
    import lab.storage

    real_store = Store(tmp_path / "results")
    monkeypatch.setattr(lab.storage, "Store", lambda: real_store)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    for page in ("工作台", "模型管理", "中文 Benchmark", "图片理解", "图片生成",
                 "实验记录",):
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page


@pytest.mark.skipif(not os.environ.get("EDGE_REAL_GGUF"), reason="可选真实模型集成测试")
def test_real_llama_load_infer_unload(tmp_path: Path) -> None:
    model = Path(os.environ["EDGE_REAL_GGUF"]).resolve(strict=True)
    with InferenceProvider(model, tmp_path / f"{uuid4().hex}.log", offline=True) as server:
        reply = server.infer("以下选项中，2+2 等于几？A. 1 B. 2 C. 3 D. 4\n答案：", 1, choices=True)
        assert reply.text in "ABCD" and len(reply.text) == 1
        assert server.process.peak_rss > 0
    assert server.process.proc.poll() is not None


def test_multimodal_png_and_component_accounting(tmp_path: Path, gguf: Path, monkeypatch) -> None:
    import sys

    from PIL import Image

    from lab.multimodal import MultimodalService

    output_file = tmp_path / "fixture.png"
    Image.new("RGB", (128, 192)).save(output_file)
    monkeypatch.setattr("lab.multimodal.executable", lambda _: sys.executable)
    vae = tmp_path / "vae.safetensors"
    vae.write_bytes(b"test-only model component")

    monkeypatch.setattr("lab.multimodal.offline_evidence", lambda: {"outbound_blocked_eperm": True})

    class FixtureProcess:
        peak_rss = 42

        def __init__(self, args, log, offline):
            assert offline
            assert args[args.index("--vae") + 1] == str(vae)
            self.target = Path(args[args.index("-o") + 1])
            self.proc = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return 0

        def wait(self, timeout):
            self.target.parent.mkdir()
            self.target.write_bytes(output_file.read_bytes())
            return 0

    monkeypatch.setattr("lab.multimodal.MeasuredProcess", FixtureProcess)
    store = Store(tmp_path / "results")
    service = MultimodalService(store)
    result = service.generate({"diffusion_model": gguf, "vae": vae, "llm": gguf}, "一张测试图片", 128, 192)
    assert result["state"] == "complete"
    assert result["model"]["size_bytes"] == gguf.stat().st_size + vae.stat().st_size
    assert Path(result["result"]["output"]).is_file()
    assert result["result"]["peak_rss_bytes"] == 42
    with pytest.raises(FileNotFoundError):
        service.understand(gguf, tmp_path / "missing.mmproj", b"test", "测试", "image/png")


@pytest.mark.skipif(not os.environ.get("EDGE_REAL_WORKSPACES"), reason="需要本机完整权重及数据")
def test_real_three_workspaces_and_history(tmp_path, monkeypatch):
    import lab.storage
    from lab.multimodal import MultimodalService

    store = Store(tmp_path / "results")
    provider = ModelProvider(store)
    _, errors = provider.scan(ROOT / "models")
    assert not errors
    reference = Store(ROOT / "results")
    vision_reference = reference.runs("b937cbe9f0534cdfb4730fdb096be9c0")[0]
    image_reference = reference.runs("afc40cdfe1ee434191e62620c9892bde")[0]

    def inputs(record):
        parts = record["model"]["components"]
        return ({key: Path(part["path"]) for key, part in parts.items()},
                {key: part["sha256"] for key, part in parts.items()})

    vision_files, vision_hashes = inputs(vision_reference)
    image_files, image_hashes = inputs(image_reference)
    model = next(m for m in provider.models() if Path(m.path) == vision_files["model"])
    sample = Path(vision_reference["result"]["input"]).read_bytes()
    text = vision_reference["config"]["prompt"]
    experiments = ExperimentService(store)
    multimodal = MultimodalService(store)
    def bench():
        return experiments.benchmark(model, "ceval", "val", limit=1, offline=True)

    def vision():
        return multimodal.understand(vision_files["model"], vision_files["projector"],
                                     sample, text, "image/png", expected=vision_hashes)

    def generate():
        return multimodal.generate(image_files, "白底上的一朵红花", 256, 256, steps=2, expected=image_hashes)

    proof = experiments.verify_text(model)
    assert proof["state"] == "complete", proof["error"]
    with Store(store.root).exclusive():
        for task in (bench, vision, generate):
            with pytest.raises(RuntimeError, match="已有本地计算任务运行"):
                task()
    assert len(store.runs()) == 1
    progress = []
    batch = list(experiments.batch([model], [("ceval", "val", 0), ("cmmlu", "test", 0)], 1, True,
                                   progress=lambda name, n, total: progress.append((name, n, total))))
    assert len(batch) == 2 and all(run and not error for _, run, error in batch)
    assert [n for _, n, _ in progress] == [0, 1, 0, 1]
    records = [batch[0][1], vision(), generate()]
    assert batch[1][1]["result"]["unload_verified"]

    for run in records:
        assert run["state"] == "complete", run["error"]
        assert run["result"]["unload_verified"]
        assert run["result"]["peak_rss_bytes"] > 0
        assert Store(store.root).runs(run["id"])[0]["state"] == "complete"
    assert provider.configurations("vision") and provider.configurations("image")
    assert provider.capabilities([model])[model.path]["image_understanding"] == "支持"

    monkeypatch.setattr(lab.storage, "Store", lambda: store)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    app.session_state["model_assets_scan_v2"] = True
    app.run()
    app.sidebar.radio[0].set_value("实验记录").run()
    for run in records[1:]:
        app.radio(key="history-experiment").set_value(run["id"]).run()
        assert not app.exception
        assert any("EPERM" in msg.value for msg in app.success)
        assert any("完整权重体积" in msg.value for msg in app.markdown)
        assert any("峰值进程 RSS" in msg.value for msg in app.markdown)
        assert app.get("image")
    app.radio(key="history-experiment").set_value(records[1]["id"]).run()
    assert records[1]["result"]["text"] in [item.value for item in app.text]
