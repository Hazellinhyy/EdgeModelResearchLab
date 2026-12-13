import json
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from gguf import GGUFWriter

from lab.experiments import ExperimentService
from lab.models import ModelProvider, inspect, sha256
from lab.multimodal import MultimodalService
from lab.storage import Store


def gguf_file(path: Path, arch: str, names: tuple[str, ...], tokenizer: bool = False) -> Path:
    writer = GGUFWriter(path, arch)
    if tokenizer:
        writer.add_tokenizer_model("llama")
    if arch == "clip":
        writer.add_bool("clip.has_vision_encoder", True)
    for name in names:
        writer.add_tensor(name, np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    monkeypatch.setattr("lab.models.executable", lambda _: sys.executable)
    weights = tmp_path / "weights"
    weights.mkdir()

    def path(ext="gguf"):
        return weights / f"{uuid4().hex}.{ext}"

    vae = path("safetensors")
    header = json.dumps({k: {"dtype": "F32", "shape": [1], "data_offsets": [i * 4, (i + 1) * 4]}
                         for i, k in enumerate(("encoder.conv.weight", "decoder.conv.weight"))}).encode()
    vae.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 8)
    paths = {
        "language": gguf_file(path(), "llama", ("token_embd.weight", "output_norm.weight", "blk.0.attn_q.weight"),
                              tokenizer=True),
        "vision": gguf_file(path(), "clip", ("v.blk.0.attn_q.weight",)),
        "diffusion": gguf_file(path(), "diffusion", ("x_embedder.weight", "cap_embedder.0.weight",
                                                      "final_layer.linear.weight"), tokenizer=True),
        "vae": vae,
        "unknown": gguf_file(path(), "unclassified", ("unrelated.weight",)),
    }
    provider = ModelProvider(Store(tmp_path / "results"))
    assert provider.scan(weights) == (5, [])
    by_path = {Path(m.path): m for m in provider.models()}
    return provider, {name: by_path[file.resolve()] for name, file in paths.items()}


def proof(provider, kind, model):
    run = provider.store.create(kind, "fixture", model, {"engine_sha256": sha256(Path(sys.executable))})
    provider.store.finish(run, 0.1, {"load_verified": True})
    return run


def test_plain_text_type(catalog):
    _, assets = catalog
    assert assets["language"].asset_type == "language"
    assert assets["language"].text_supported


@pytest.mark.parametrize(("which", "expected"), [
    ("vision", "vision_component"), ("vae", "generation_component"),
    ("diffusion", "generation_component"), ("unknown", "unknown"),
])
def test_components_and_unknown_never_enter_benchmark(catalog, which, expected):
    provider, assets = catalog
    model = assets[which]
    assert model.asset_type == expected
    assert not model.text_supported
    with pytest.raises(ValueError, match="完整 GGUF 语言模型"):
        ExperimentService(provider.store).benchmark(model, "ceval", "val")


def test_manual_classification_does_not_grant_run_permission(catalog):
    provider, assets = catalog
    provider.annotate(assets["unknown"].path, {"confirmed_type": "language"})
    model = next(m for m in provider.models() if m.path == assets["unknown"].path)
    assert model.display_type == "language"
    assert not model.text_supported


def test_verified_text_only_and_adapter_upgrade(catalog, monkeypatch):
    provider, assets = catalog
    model = assets["language"]
    assert not any(p.ready for p in provider.packages())
    with pytest.raises(ValueError, match="未通过当前适配器验证"):
        ExperimentService(provider.store).benchmark(model, "ceval", "val")
    proof(provider, "text_validation", {"sha256": model.sha256})
    rows = [p for p in provider.packages() if p.kind == "text" and p.ready]
    assert [p.components["model"] for p in rows] == [model]
    assert "text_generation" in rows[0].capabilities
    monkeypatch.setattr("lab.models.executable", lambda _: model.path)
    assert not any(p.ready for p in provider.packages())


def test_new_arbitrary_gguf_scans(catalog):
    provider, assets = catalog
    folder = Path(assets["language"].path).parent
    file = gguf_file(folder / "data-no-known-model-name.gguf", "other-arch",
                     ("token_embd.weight", "output_norm.weight", "blk.0.attn_q.weight"), tokenizer=True)
    assert provider.scan(folder) == (6, [])
    assert inspect(file).asset_type == "language"
    assert not any(p.ready for p in provider.packages() if p.kind == "text")


def test_verified_image_and_vision_are_separate(catalog):
    provider, assets = catalog
    llm, proj, vae, diffusion = (assets[k] for k in ("language", "vision", "vae", "diffusion"))
    definitions = (("vision", {"model": llm, "projector": proj}),
                   ("image", {"diffusion_model": diffusion, "vae": vae, "llm": llm}))
    for kind, bundle in definitions:
        provider.save_package(kind, bundle)
        assert not provider.configurations(kind)
        proof(provider, kind, {"components": {
            role: {"sha256": asset.sha256} for role, asset in bundle.items()
        }})
    vision, = provider.configurations("vision").values()
    image, = provider.configurations("image").values()
    assert set(vision) == {"model", "projector"}
    assert set(image) == {"diffusion_model", "vae", "llm"}
    generation = next(p for p in provider.packages() if p.kind == "image")
    assert generation.size_bytes == sum(asset.size_bytes for asset in image.values())
    assert generation.capabilities == ("image_generation",)
    proof(provider, "text_validation", {"sha256": llm.sha256})
    assert not [p for p in provider.packages() if p.kind == "text"]


def test_missing_required_weights_block_execution(catalog):
    provider, assets = catalog
    provider.save_package("image", {"diffusion_model": assets["diffusion"]})
    package, = [p for p in provider.packages() if p.kind == "image"]
    assert set(package.missing) == {"vae", "llm"}
    assert not package.ready
    with pytest.raises(ValueError, match="缺少必要组件"):
        MultimodalService(provider.store).generate(
            {"diffusion_model": Path(assets["diffusion"].path)}, "测试图", 512, 512)
    assert not provider.store.runs()
