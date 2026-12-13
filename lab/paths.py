"""Workspace paths shared by runtime entry points."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def workspace_path(name: str, default: str) -> Path:
    base = Path(os.environ.get("EDGE_LAB_HOME", ROOT)).expanduser().resolve()
    path = Path(os.environ.get(f"EDGE_LAB_{name}_DIR", base / default)).expanduser()
    return (base / path).resolve()


def models_dir() -> Path:
    return workspace_path("MODELS", "models")


def datasets_dir() -> Path:
    return workspace_path("DATASETS", "data/raw")


def results_dir() -> Path:
    return workspace_path("RESULTS", "results")
