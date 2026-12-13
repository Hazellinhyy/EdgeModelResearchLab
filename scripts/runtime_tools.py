"""Portable diagnostics and release commands."""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lab.paths import ROOT, datasets_dir, models_dir, results_dir

CORE = ("streamlit", "pandas", "yaml", "requests", "huggingface_hub", "gguf", "psutil", "PIL")
SOURCE_FILES = (
    "app.py", "pyproject.toml", "uv.lock", "README_CN.md", "CHANGELOG.md", ".gitignore",
    "pytest.ini", "install.sh", "install_macos.sh", "doctor.sh", "run.sh",
    "models_manifest.json", "datasets_manifest.json", ".streamlit/config.toml", ".streamlit/lab.css",
)
SOURCE_DIRS = ("lab", "scripts", "tests", "training", "config", "docs", "benchmarks")
SOURCE_SUFFIXES = {".py", ".sh", ".md", ".yaml", ".json", ".csv"}
LICENSES = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0",
            "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0", "CC0-1.0"}


def engine_candidates(name: str) -> list[Path]:
    checkout = os.getenv("LLAMA_CPP_DIR")
    found = shutil.which(name)
    paths = [Path(sys.executable).parent / name]
    if checkout and name.startswith("llama-"):
        paths.append(Path(checkout) / "build/bin" / name)
    if found:
        paths.append(Path(found))
    paths.extend(Path(root) / name for root in ("/opt/homebrew/bin", "/usr/local/bin"))
    return list(dict.fromkeys(p for p in paths if p.is_file() and os.access(p, os.X_OK)))


def probe(args: list[str], timeout: int = 15) -> tuple[int, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)


def usable_sd_cli(path: Path) -> bool:
    if probe([str(path), "--version"])[0]:
        return False
    code, help_text = probe([str(path), "--help"])
    return code == 0 and all(flag in help_text for flag in ("--diffusion-model", "--llm", "--vae", "--cfg-scale"))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def entries(manifest: Path) -> list[dict]:
    return json.loads(manifest.read_text(encoding="utf-8"))["files"]


def checked_path(root: Path, entry: dict) -> Path:
    relative = Path(entry["path"])
    if relative.is_absolute() or not relative.parts or any(part.startswith(".") for part in relative.parts):
        raise ValueError(f"清单路径必须位于资产目录内：{relative}")
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"文件缺失或越过资产目录：{relative}")
    if path.stat().st_size != entry["size_bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"大小或 SHA256 不匹配：{relative}")
    return path


def doctor(output: Path) -> int:
    checks: dict[str, dict] = {}

    def add(name: str, status: str, detail: object) -> None:
        checks[name] = {"status": status, "detail": detail}

    system = platform.system()
    arch = platform.machine()
    add("macOS", "已通过" if system == "Darwin" else "不支持", platform.mac_ver()[0] or system)
    add("架构", "已通过" if arch in ("arm64", "x86_64") else "不支持", arch)
    brew = shutil.which("brew")
    brew_status, brew_version = probe([brew, "--version"]) if brew else (1, "未找到 Homebrew")
    add("Homebrew", "已通过" if not brew_status else "未安装" if not brew else "待验证", brew_version)
    add("Python", "已通过" if (3, 11) <= sys.version_info[:2] < (3, 15) else "不支持", sys.version.split()[0])
    uv = shutil.which("uv")
    code, version = probe([uv, "--version"]) if uv else (1, "未找到 uv")
    add("uv", "已通过" if not code else "未安装" if not uv else "待验证", version)
    isolated = sys.prefix != sys.base_prefix
    add("虚拟环境", "已通过" if isolated else "未安装", sys.prefix)
    missing = [name for name in CORE if importlib.util.find_spec(name) is None]
    import_code, import_detail = probe(
        [sys.executable, "-c", "import " + ", ".join(CORE)], timeout=45,
    ) if not missing else (1, "")
    add("核心依赖", "未安装" if missing else "待验证" if import_code else "已通过",
        missing or import_detail or list(CORE))
    for name in ("llama-server", "llama-cli", "sd-cli"):
        candidates = engine_candidates(name)
        code, version = probe([str(candidates[0]), "--version"]) if candidates else (1, "未找到引擎")
        if name == "sd-cli" and not code and not usable_sd_cli(candidates[0]):
            code, version = 1, f"{version} · 缺少本项目所需的扩散、文本编码器或 VAE 参数"
        add(name, "已通过" if not code else "未安装" if not candidates else "待验证", version)
        if name == "llama-server":
            device_code, devices = probe([str(candidates[0]), "--list-devices"]) if not code else (code, version)
            metal = not device_code and re.search(r"\bMTL\d+|Metal\d*:", devices)
            status = ("不支持" if platform.system() != "Darwin" else "已通过" if metal
                      else "未安装" if not candidates else "待验证")
            add("Metal", status, devices)
    if platform.system() != "Darwin":
        add("MPS", "不支持", platform.system())
    elif importlib.util.find_spec("torch") is None:
        add("MPS", "未安装", "未安装可选的 PyTorch")
    else:
        rc, result = probe([sys.executable, "-c",
                            "import torch; print(torch.ones(1, device='mps').item())"], timeout=45)
        add("MPS", "已通过" if not rc else "待验证", result)

    model_root, data_root = models_dir(), datasets_dir()
    add("模型目录", "已通过" if model_root.is_dir() else "未安装", str(model_root))
    for name, directory, manifest in (("模型完整性", model_root, "models_manifest.json"),
                                       ("Benchmark 数据集", data_root, "datasets_manifest.json")):
        expected = {item["path"]: item for item in entries(ROOT / manifest)}
        paths = [p for p in directory.rglob("*") if p.is_file() and (
            p.suffix.lower() in {".gguf", ".safetensors", ".parquet", ".csv", ".tsv", ".json", ".jsonl"}
            and not any(part.startswith(".") for part in p.relative_to(directory).parts)
        )]
        verified, pending, faults = [], [], []
        for path in sorted(paths):
            relative = path.relative_to(directory).as_posix()
            if relative not in expected:
                pending.append(relative)
                continue
            try:
                checked_path(directory, expected[relative])
                verified.append(relative)
            except (OSError, ValueError) as exc:
                faults.append(str(exc))
        missing_files = sorted(expected.keys() - set(verified) - set(pending))
        status = ("未安装" if not paths else "待验证" if pending or faults
                  or (name == "Benchmark 数据集" and missing_files) else "已通过")
        add(name, status, {"verified_count": len(verified), "未有清单指纹": pending, "错误": faults,
                          "未核验清单项": missing_files})
    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free
    add("磁盘空间", "已通过" if free >= 1024**3 else "待验证", {"free_bytes": free})
    report = {"generated_at": datetime.now(UTC).isoformat(), "platform": platform.platform(), "checks": checks}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, row in checks.items():
        print(f"{row['status']} · {name}")
    print(f"诊断报告：{output}")
    essentials = ("Python", "uv", "虚拟环境", "核心依赖")
    return int(any(checks[name]["status"] != "已通过" for name in essentials)
               or any(checks[name]["detail"]["错误"] for name in ("模型完整性", "Benchmark 数据集")))


def source_members() -> list[Path]:
    members = [ROOT / f for f in SOURCE_FILES]
    for directory in SOURCE_DIRS:
        base = ROOT / directory
        members.extend(path for path in sorted(base.rglob("*")) if path.is_file()
                       and path.suffix in SOURCE_SUFFIXES
                       and not any(part.startswith(".") or part == "__pycache__"
                                   for part in path.relative_to(base).parts))
    if any(path.is_symlink() for path in members):
        raise ValueError("源码包拒绝符号链接")
    return members


def release(mode: str, output: Path, selection: Path | None) -> None:
    """Build only from source allowlists and explicitly approved asset entries."""
    assets: list[tuple[Path, Path]] = []
    if mode != "source":
        if selection is None:
            raise ValueError("资产包须提供显式授权清单 --selection")
        approved = json.loads(selection.read_text(encoding="utf-8"))
        for category, directory, archive_dir in (("models", models_dir(), "models"),
                                                  ("datasets", datasets_dir(), "data/raw")):
            items = approved.get(category, [])
            if mode == "models" and category == "datasets" and items:
                raise ValueError("离线模型包仅接受模型文件")
            catalog = {item["path"]: item for item in entries(ROOT / f"{category}_manifest.json")}
            for item in items:
                entry = catalog.get(item["path"])
                if (not entry or entry["license"] not in LICENSES or item.get("license") != entry["license"]
                        or item.get("redistribution_confirmed") is not True or not item.get("permission_basis", "").strip()
                        or not item.get("notice", "").strip()):
                    raise ValueError(f"未确认许可证、授权依据或署名通知：{item['path']}")
                path = checked_path(directory, entry)
                assets.append((path, Path(archive_dir) / entry["path"]))
        if not assets:
            raise ValueError("授权清单未选择任何资产")
    names = {"source": "Source", "models": "Models", "release": "Release"}
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"EdgeModelResearchLab-{names[mode]}.zip"
    from uuid import uuid4

    temp = archive.with_suffix(f".{uuid4().hex}.part")
    with ZipFile(temp, "x", compression=ZIP_DEFLATED, compresslevel=4) as target:
        if mode != "models":
            for path in source_members():
                target.write(path, Path("EdgeModelResearchLab") / path.relative_to(ROOT))
        else:
            for name in ("models_manifest.json", "datasets_manifest.json"):
                target.write(ROOT / name, Path("EdgeModelResearchLab") / name)
        for path, relative in assets:
            target.write(path, Path("EdgeModelResearchLab") / relative)
        if assets:
            notices = [f"{k}/{item['path']}\n{item['license']}\n{item['notice']}"
                       for k in ("models", "datasets") for item in approved.get(k, [])]
            target.writestr("EdgeModelResearchLab/ASSET-NOTICES.txt", "\n\n".join(notices))
    temp.replace(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest(archive)}  {archive.name}\n", encoding="utf-8")
    print(archive)


def main() -> None:
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("engine-path")
    diagnostic = actions.add_parser("doctor")
    diagnostic.add_argument("--output", type=Path, default=results_dir() / "environment-report.json")
    bundle = actions.add_parser("release")
    bundle.add_argument("--mode", choices=("source", "models", "release"), default="source")
    bundle.add_argument("--output", type=Path, default=ROOT / "dist")
    bundle.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.action == "engine-path":
        for path in engine_candidates("llama-server"):
            if probe([str(path), "--version"])[0] == 0:
                print(path)
                return
        raise SystemExit(1)
    if args.action == "doctor":
        raise SystemExit(doctor(args.output))
    try:
        release(args.mode, args.output, args.selection)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"打包失败：{exc}\n")


if __name__ == "__main__":
    main()
