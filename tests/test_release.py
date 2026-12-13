import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from lab.paths import ROOT, datasets_dir, models_dir, results_dir
from scripts.runtime_tools import checked_path, digest, release


def test_workspace_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("EDGE_LAB_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("EDGE_LAB_MODELS_DIR", "weights")
    monkeypatch.setenv("EDGE_LAB_DATASETS_DIR", str(tmp_path / "shared"))
    monkeypatch.delenv("EDGE_LAB_RESULTS_DIR", raising=False)
    assert models_dir() == tmp_path / "home/weights"
    assert datasets_dir() == tmp_path / "shared"
    assert results_dir() == tmp_path / "home/results"


def test_checked_path_rejects_escape_and_tamper(tmp_path):
    path = tmp_path / "weight.gguf"
    path.write_bytes(b"model data")
    item = {"path": path.name, "size_bytes": path.stat().st_size, "sha256": digest(path)}
    assert checked_path(tmp_path, item) == path
    with pytest.raises(ValueError, match="路径"):
        checked_path(tmp_path, item | {"path": "../weight.gguf"})
    path.write_bytes(b"fake model")
    with pytest.raises(ValueError, match="SHA256"):
        checked_path(tmp_path, item)


def test_source_archive_filters_machine_files_and_permissions(tmp_path, monkeypatch):
    release("source", tmp_path, None)
    with ZipFile(tmp_path / "EdgeModelResearchLab-Source.zip") as archive:
        names = archive.namelist()
        assert "EdgeModelResearchLab/uv.lock" in names
        assert archive.getinfo("EdgeModelResearchLab/install.sh").external_attr >> 16 & 0o111
        assert not any(set(Path(name).parts) & {".venv", ".venv-uv", "models", "results", "data", "__pycache__"}
                       for name in names)
    manifest = json.loads((ROOT / "models_manifest.json").read_text())["files"]
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"models": [{"path": manifest[0]["path"], "license": "Apache-2.0"}]}))
    with pytest.raises(ValueError, match="未确认"):
        release("models", tmp_path, selection)
