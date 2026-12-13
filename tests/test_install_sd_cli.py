from pathlib import Path

import pytest

from scripts import install_sd_cli, runtime_tools


def test_reuse_external_cli_without_downloading(tmp_path, monkeypatch):
    env_bin = tmp_path / "env/bin"
    env_bin.mkdir(parents=True)
    external = tmp_path / "external-sd-cli"
    external.write_text("fixture")
    monkeypatch.setattr(install_sd_cli.sys, "executable", str(env_bin / "python"))
    monkeypatch.setattr(install_sd_cli, "engine_candidates", lambda _: [external])
    monkeypatch.setattr(install_sd_cli, "usable_sd_cli", lambda path: path == external)
    path, reused = install_sd_cli.install()
    assert reused and path.is_symlink() and path.resolve() == external


def test_reject_bad_archive_before_unpacking(tmp_path):
    archive = tmp_path / "invalid.zip"
    archive.write_bytes(b"wrong digest")
    with pytest.raises(ValueError, match="SHA256"):
        install_sd_cli.unpack_release(archive, tmp_path)
    assert not (tmp_path / "sd-cli").exists()


def test_cli_requires_supported_parameters(monkeypatch):
    def fake_probe(args):
        if args[-1] == "--version":
            return 0, "fixture version"
        return 0, "--llm --vae --cfg-scale"

    monkeypatch.setattr(runtime_tools, "probe", fake_probe)
    assert not runtime_tools.usable_sd_cli(Path("sd-cli"))
