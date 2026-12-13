"""Managed, loopback-only llama.cpp inference and process measurements."""
import base64
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import psutil
import requests

SANDBOX = (
    '(version 1)(allow default)(deny network*)'
    '(allow network-bind (local ip "localhost:*"))'
    '(allow network-inbound (local ip "localhost:*"))'
    '(allow network-outbound (remote ip "localhost:*"))'
)
GENERATION = {"temperature": 0.0, "top_p": 1.0, "seed": 42, "stop": []}
CONTEXT = 4096


def executable(name: str) -> str:
    local = Path(sys.executable).parent / name
    if os.access(local, os.X_OK):
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    checkout = os.environ.get("LLAMA_CPP_DIR")
    candidate = Path(checkout) / "build/bin" / name if checkout else None
    if candidate and os.access(candidate, os.X_OK):
        return str(candidate)
    for homebrew in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
        if os.access(homebrew / name, os.X_OK):
            return str(homebrew / name)
    raise FileNotFoundError(f"找不到 {name}，请检查 PATH 或 LLAMA_CPP_DIR")


def offline_command(command: list[str], offline: bool) -> list[str]:
    if not offline:
        return command
    sandbox = shutil.which("sandbox-exec")
    if sandbox is None:
        raise RuntimeError("网络隔离需要 macOS sandbox-exec")
    return [sandbox, "-p", SANDBOX, *command]


class MeasuredProcess:
    def __init__(self, command: list[str], log: Path, offline: bool = False):
        self.command = offline_command(command, offline)
        self.log = log
        self.peak_rss = 0
        self.stop = threading.Event()

    def __enter__(self) -> Self:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("ab") as output:
            self.proc = subprocess.Popen(self.command, stdout=output, stderr=subprocess.STDOUT)
        self.thread = threading.Thread(target=self._measure, daemon=True)
        self.thread.start()
        return self

    def _measure(self) -> None:
        try:
            process = psutil.Process(self.proc.pid)
            while not self.stop.is_set():
                self.peak_rss = max(self.peak_rss, process.memory_info().rss)
                self.stop.wait(0.05)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return

    def failure(self) -> RuntimeError:
        with self.log.open("rb") as source:
            source.seek(max(0, self.log.stat().st_size - 5000))
            tail = source.read().decode(errors="replace")
        return RuntimeError(f"引擎退出 ({self.proc.poll()})：{tail}")

    def __exit__(self, *args: object) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.stop.set()
        self.thread.join()


@dataclass(frozen=True)
class Reply:
    text: str
    raw: dict
    tokens: int
    seconds: float
    generation_ms: float | None


class InferenceProvider:
    def __init__(self, model: Path, log: Path, *, projector: Path | None = None,
                 offline: bool = False, binary: str | None = None):
        self.model = model.resolve(strict=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        command = [
            binary or executable("llama-server"), "-m", str(self.model), "--host", "127.0.0.1",
            "--port", str(port), "--parallel", "1", "-ngl", "99", "-c", str(CONTEXT), "--offline",
            "-lv", "4",
        ]
        command.extend(["--mmproj", str(projector), "--reasoning", "off"] if projector else ["--no-mmproj"])
        self.process = MeasuredProcess(command, log, offline)
        self.url = f"http://127.0.0.1:{port}"
        self.http = requests.Session()
        self.http.trust_env = False

    def __enter__(self) -> Self:
        start = time.monotonic()
        self.process.__enter__()
        try:
            while time.monotonic() - start < 120:
                if self.process.proc.poll() is not None:
                    raise self.process.failure()
                try:
                    if self.http.get(self.url + "/health", timeout=1).ok:
                        properties = self.http.get(self.url + "/props", timeout=2)
                        properties.raise_for_status()
                        actual = properties.json().get("model_path")
                        if not actual or Path(actual).resolve() != self.model:
                            raise RuntimeError("llama.cpp 回环端点加载的模型路径与实验配置不一致")
                        self.load_seconds = time.monotonic() - start
                        return self
                except (requests.ConnectionError, requests.Timeout):
                    pass
                time.sleep(0.15)
            raise TimeoutError("llama.cpp 模型加载超时")
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *args: object) -> None:
        self.http.close()
        self.process.__exit__()

    def infer(self, prompt: str, max_tokens: int, *, choices: bool = False,
              image: bytes | None = None, mime: str = "image/png",
              generation: dict | None = None) -> Reply:
        config = GENERATION | (generation or {}) | {"cache_prompt": False}
        if image is not None:
            data_url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
            content = [{"type": "image_url", "image_url": {"url": data_url}},
                       {"type": "text", "text": prompt}]
            payload = {**config, "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_tokens}
            endpoint = "/v1/chat/completions"
        else:
            payload = {**config, "prompt": prompt, "n_predict": max_tokens}
            if choices:
                payload["grammar"] = 'root ::= [ABCD]'
            endpoint = "/completion"
        start = time.monotonic()
        try:
            response = self.http.post(self.url + endpoint, json=payload, timeout=180)
        except requests.Timeout as exc:
            raise TimeoutError("llama.cpp 推理超时") from exc
        except requests.ConnectionError as exc:
            if self.process.proc.poll() is not None:
                raise self.process.failure() from exc
            raise RuntimeError("llama.cpp 推理服务不可用") from exc
        if not response.ok:
            raise RuntimeError(f"llama.cpp HTTP {response.status_code}: {response.text[:1000]}")
        raw = response.json()
        timing = raw.get("timings", {})
        if image is not None:
            text = raw["choices"][0]["message"]["content"] or ""
            tokens = raw.get("usage", {}).get("completion_tokens", 0)
        else:
            text, tokens = raw["content"], raw.get("tokens_predicted", 0)
        return Reply(text, raw, tokens, time.monotonic() - start, timing.get("predicted_ms"))
