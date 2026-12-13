"""Install or reuse a stable-diffusion.cpp CLI in the managed environment."""
import argparse
import platform
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from scripts.runtime_tools import digest, engine_candidates, probe, usable_sd_cli

RELEASE = "master-1226-8dfbec8"
ASSET = "sd-master-8dfbec8-bin-Darwin-macOS-26.7.3-arm64.zip"
SHA256 = "1239dde77a5a1d26df0d2fd43ca47e2b4b318444e8227a74236b900cc6d05076"
URL = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}/{ASSET}"
MEMBERS = ("sd-cli", "libstable-diffusion.dylib", "boringssl.txt", "ggml.txt", "libwebm.txt",
           "libwebp.txt", "stable-diffusion.cpp.txt")


def bind_engine(binary: Path, launcher: Path) -> None:
    if launcher.resolve() == binary.resolve() and launcher.exists():
        return
    if launcher.exists() and not launcher.is_symlink():
        raise ValueError(f"已有项目内 sd-cli 文件，需先移走不可用版本：{launcher}")
    with TemporaryDirectory(prefix=".sd-link-", dir=launcher.parent) as temp:
        link = Path(temp) / "sd-cli"
        link.symlink_to(binary.resolve())
        link.replace(launcher)


def unpack_release(archive: Path, destination: Path) -> Path:
    if digest(archive) != SHA256:
        raise ValueError("sd-cli 压缩包 SHA256 不匹配")
    print(f"sd-cli 压缩包 SHA256 校验通过：{SHA256}", flush=True)
    with ZipFile(archive) as contents:
        for name in MEMBERS:
            target = destination / name
            with contents.open(name) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            target.chmod(0o755 if name == "sd-cli" else 0o644)
    return destination / "sd-cli"


def install(archive: Path | None = None) -> tuple[Path, bool]:
    launcher = Path(sys.executable).parent / "sd-cli"
    for candidate in engine_candidates("sd-cli"):
        if usable_sd_cli(candidate):
            bind_engine(candidate, launcher)
            return launcher, True

    if (platform.system() != "Darwin" or platform.machine() != "arm64"
            or int((platform.mac_ver()[0] or "0").split(".")[0]) < 26):
        raise ValueError("预编译 sd-cli 需要 Apple Silicon 和 macOS 26+；请自行安装兼容版本并加入 PATH")

    engine_home = Path(sys.prefix) / "opt"
    engine_home.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".sd-install-", dir=engine_home) as temporary:
        stage = Path(temporary)
        if archive is None:
            archive = stage / ASSET
            print(f"下载 stable-diffusion.cpp {RELEASE}：{URL}", flush=True)
            with urlopen(URL, timeout=30) as source, archive.open("wb") as output:
                shutil.copyfileobj(source, output)
        payload = stage / "engine"
        payload.mkdir()
        candidate = unpack_release(archive, payload)
        if not usable_sd_cli(candidate):
            _, detail = probe([str(candidate), "--version"])
            raise RuntimeError(f"sd-cli 无法运行或缺少所需参数：{detail}")
        destination = engine_home / f"stable-diffusion.cpp-{RELEASE}"
        if destination.exists():
            if not usable_sd_cli(destination / "sd-cli"):
                raise ValueError(f"发现损坏的运行时目录，请移走后重试：{destination}")
        else:
            payload.rename(destination)
        bind_engine(destination / "sd-cli", launcher)
    return launcher, False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="预先下载的官方压缩包，仍须通过固定 SHA256 校验")
    args = parser.parse_args()
    try:
        path, reused = install(args.archive)
        print(f"{'复用' if reused else '已安装'} sd-cli：{path}")
        _, version = probe([str(path), "--version"])
        print(version)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"sd-cli 安装失败：{exc}\n")


if __name__ == "__main__":
    main()
