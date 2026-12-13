"""GGUF metadata and persistent local model registration."""
import hashlib
import json
from dataclasses import asdict, dataclass
from os import stat_result
from pathlib import Path
from typing import Any

from gguf import GGUFReader

from lab.inference import executable
from lab.storage import Store


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def file_stamp(stat: stat_result) -> str:
    return f"{stat.st_mtime_ns}:{stat.st_ctime_ns}:{stat.st_size}"


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


ASSET_TYPES = {
    "language": "语言模型", "vision_component": "视觉理解组件",
    "generation_component": "图片生成组件", "unknown": "Unknown",
}


def identify(architecture: str | None, tensors: set[str], tokenizer: dict,
             *, gguf: bool, model_type: str | None = None, projector: bool = False,
             split_count: int = 1) -> tuple[str, str | None]:
    if projector or model_type == "mmproj":
        return "vision_component", "projector"
    if {"x_embedder.weight", "cap_embedder.0.weight", "final_layer.linear.weight"} <= tensors:
        return "generation_component", "diffusion_model"
    if (any(k.startswith("encoder.") for k in tensors)
            and any(k.startswith("decoder.") for k in tensors)):
        return "generation_component", "vae"
    if architecture in {"clip", "t5", "t5encoder"} or any(
        k.startswith(("text_model.encoder.", "cond_stage_model.", "first_stage_model."))
        for k in tensors
    ):
        return "generation_component", None
    if (gguf and architecture and split_count == 1 and model_type in (None, "model")
            and tokenizer.get("model") and "token_embd.weight" in tensors
            and "output_norm.weight" in tensors and any(k.startswith("blk.") for k in tensors)):
        return "language", "model"
    return "unknown", None


@dataclass(frozen=True)
class ModelAsset:
    path: str
    name: str
    sha256: str
    size_bytes: int
    architecture: str | None
    parameter_count: int | None
    file_type: int | None
    quantization: str | None
    tokenizer: dict
    notes: dict
    asset_type: str = "unknown"
    component_role: str | None = None

    @property
    def display_type(self) -> str:
        return self.notes.get("confirmed_type", self.asset_type) if self.asset_type == "unknown" else self.asset_type

    @property
    def text_supported(self) -> bool:
        return self.asset_type == "language"

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1_000_000

    @property
    def within_budget(self) -> bool:
        return self.size_bytes <= 350_000_000


# Preserve the existing CLI and history deserialization interface.
Model = ModelAsset


@dataclass(frozen=True)
class ModelPackage:
    id: str
    kind: str
    name: str
    manifest: dict[str, str]
    components: dict[str, ModelAsset]
    missing: tuple[str, ...]
    verified: bool
    verification_id: str | None

    @property
    def capabilities(self) -> tuple[str, ...]:
        if not self.ready:
            return ()
        return {
            "text": ("text_generation", "text_understanding"),
            "vision": ("image_understanding",),
            "image": ("image_generation",),
        }[self.kind]

    @property
    def ready(self) -> bool:
        return self.verified and not self.missing

    @property
    def size_bytes(self) -> int:
        return sum({asset.path: asset.size_bytes for asset in self.components.values()}.values())


def required_roles(kind: str, manifest: dict[str, str]) -> set[str]:
    if kind == "vision":
        return {"model", "projector"}
    if kind == "image" and ("diffusion_model" in manifest or "model" not in manifest):
        encoders = {"llm", "clip_l", "clip_g", "t5xxl"} & manifest.keys()
        return {"diffusion_model", "vae"} | (encoders or {"llm"})
    return {"model"}


def inspect(path: Path, notes: dict | None = None) -> Model:
    from gguf import LlamaFileType

    path = path.resolve(strict=True)
    if path.suffix.lower() == ".safetensors":
        with path.open("rb") as source:
            length = int.from_bytes(source.read(8), "little")
            if not 0 < length <= min(100_000_000, path.stat().st_size - 8):
                raise ValueError(f"无效 Safetensors 头：{path}")
            header = json.loads(source.read(length))
            if not isinstance(header, dict) or not any(
                isinstance(value, dict) and {"dtype", "shape", "data_offsets"} <= value.keys()
                for key, value in header.items() if key != "__metadata__"
            ):
                raise ValueError(f"无效 Safetensors 张量表：{path}")
        asset_type, role = identify(None, set(header) - {"__metadata__"}, {}, gguf=False)
        return Model(str(path), path.stem, sha256(path), path.stat().st_size,
                     None, None, None, None, {}, notes or {}, asset_type, role)
    with path.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise ValueError(f"无效 GGUF 文件：{path}")
    try:
        reader = GGUFReader(path)

        def field(key: str) -> Any:
            item = reader.get_field(key)
            return item.contents() if item else None

        file_type = field("general.file_type")
        try:
            quant = LlamaFileType(file_type).name.removeprefix("MOSTLY_")
        except ValueError:
            quant = None
        architecture = field("general.architecture")
        tokenizer = {key: field(f"tokenizer.ggml.{key}") for key in
                     ("model", "pre", "bos_token_id", "eos_token_id")}
        asset_type, role = identify(architecture, {tensor.name for tensor in reader.tensors}, tokenizer,
                                    gguf=True, model_type=field("general.type"),
                                    projector=bool(field("clip.has_vision_encoder")),
                                    split_count=field("split.count") or 1)
        return Model(
            str(path), field("general.name") or path.stem, sha256(path),
            path.stat().st_size, architecture,
            field("general.parameter_count"), file_type, quant,
            tokenizer, notes or {}, asset_type, role,
        )
    except (ValueError, IndexError, KeyError, OverflowError) as exc:
        raise ValueError(f"无法读取 GGUF：{path} ({exc})") from exc


class ModelProvider:
    def __init__(self, store: Store):
        self.store = store

    def models(self) -> list[Model]:
        with self.store.connect() as db:
            return [Model(**json.loads(row[0])) for row in db.execute(
                "SELECT metadata FROM models WHERE active = 1 ORDER BY path"
            )]

    def packages(self, assets: list[ModelAsset] | None = None) -> list[ModelPackage]:
        assets = self.models() if assets is None else assets
        registered = {asset.sha256: asset for asset in assets if Path(asset.path).is_file()}
        engines = {}
        for kind, executable_name in (("text", "llama-server"), ("image", "sd-cli")):
            try:
                engines[kind] = sha256(Path(executable(executable_name)))
            except FileNotFoundError:
                engines[kind] = None
        engines["vision"] = engines["text"]
        manifests: dict[tuple[str, str], dict[str, str]] = {}
        proofs: dict[tuple[str, str], str] = {}
        for run in self.store.runs():
            kind = {"benchmark": "text", "text_validation": "text", "vision": "vision",
                    "image": "image"}.get(run["kind"])
            if kind is None or run["state"] != "complete":
                continue
            if kind == "text":
                if not (run.get("result") or {}).get("load_verified"):
                    continue
                manifest = {"model": run["model"]["sha256"]}
            else:
                manifest = {role: part["sha256"]
                            for role, part in run["model"].get("components", {}).items()}
            if not manifest:
                continue
            key = (kind, fingerprint(manifest))
            manifests[key] = manifest
            if engines[kind] and run["config"].get("engine_sha256") == engines[kind]:
                proofs.setdefault(key, run["id"])
        with self.store.connect() as db:
            for kind, key, manifest in db.execute("SELECT kind, id, manifest FROM model_packages"):
                manifests.setdefault((kind, key), json.loads(manifest))
        conditioners = {manifest[role] for (kind, _), manifest in manifests.items() if kind == "image"
                        for role in ("llm", "clip_l", "clip_g", "t5xxl") if role in manifest}
        for asset in assets:
            if asset.text_supported and asset.sha256 not in conditioners:
                manifest = {"model": asset.sha256}
                manifests.setdefault(("text", fingerprint(manifest)), manifest)
        packages = []
        for (kind, key), manifest in manifests.items():
            selected = {role: registered[digest] for role, digest in manifest.items() if digest in registered}
            primary_hash = manifest.get("model") or manifest.get("diffusion_model")
            if kind == "text" and (primary_hash in conditioners or not selected.get("model")
                                   or not selected["model"].text_supported):
                continue
            primary = selected.get("model") or selected.get("diffusion_model")
            missing = tuple(sorted((required_roles(kind, manifest) | manifest.keys()) - selected.keys()))
            packages.append(ModelPackage(key, kind, primary.name if primary else key[:12],
                                         manifest, selected, missing, (kind, key) in proofs,
                                         proofs.get((kind, key))))
        return packages

    @staticmethod
    def component_options(kind: str, role: str, assets: list[ModelAsset]) -> list[ModelAsset]:
        if kind == "vision":
            if role == "model":
                return [m for m in assets if m.text_supported]
            return [m for m in assets if m.display_type == "vision_component"]
        if role in ("llm", "clip_l", "clip_g", "t5xxl", "llm_vision"):
            return [m for m in assets if m.display_type in ("language", "generation_component", "unknown")]
        return [m for m in assets if m.display_type in ("generation_component", "unknown")
                and m.component_role in (None, role)]

    def save_package(self, kind: str, components: dict[str, ModelAsset]) -> str:
        if kind not in ("vision", "image") or not components:
            raise ValueError("请选择图片理解或图片生成组件")
        if kind == "image" and {"model", "diffusion_model"} <= components.keys():
            raise ValueError("一体模型和独立扩散模型只能选择其一")
        manifest = {role: model.sha256 for role, model in components.items()}
        key = fingerprint(manifest)
        with self.store.connect() as db:
            db.execute("INSERT OR IGNORE INTO model_packages VALUES (?, ?, ?)",
                       (key, kind, json.dumps(manifest)))
        return key

    def configurations(self, kind: str) -> dict[str, dict[str, ModelAsset]]:
        return {package.id: package.components for package in self.packages()
                if package.kind == kind and package.ready}

    def capabilities(self, models: list[ModelAsset],
                     packages: list[ModelPackage] | None = None) -> dict[str, dict[str, str]]:
        result = {m.path: {"text_generation": "未知", "text_understanding": "未知",
                           "image_understanding": "未知", "image_generation": "未知",
                           "embedding": "未知（预留）"} for m in models}
        for model in models:
            if model.display_type in ("vision_component", "generation_component"):
                capability = ("image_understanding_component" if model.display_type == "vision_component"
                              else "image_generation_component")
                result[model.path][capability] = "支持"
        for package in self.packages() if packages is None else packages:
            primary = package.components.get("model") or package.components.get("diffusion_model")
            if primary and primary.path in result:
                result[primary.path].update(dict.fromkeys(package.capabilities, "支持"))
            if package.kind == "image":
                for role, component in package.components.items():
                    if role not in ("model", "diffusion_model") and component.path in result:
                        result[component.path]["image_generation_component"] = "支持"
        return result

    def scan(self, path: Path, *, explicit: bool = False) -> tuple[int, list[str]]:
        if not path.exists():
            raise FileNotFoundError(path)
        files = [path] if path.is_file() else sorted(
            p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in {".gguf", ".safetensors"}
        )
        count, errors = 0, []
        for file in files:
            try:
                count += self._register(file, explicit)
            except (OSError, ValueError) as exc:
                errors.append(f"{file}: {exc}")
        return count, errors

    def _register(self, file: Path, explicit: bool) -> int:
        if file.suffix.lower() not in {".gguf", ".safetensors"}:
            raise ValueError("支持 GGUF 和 Safetensors 权重")
        path = str(file.resolve(strict=True))
        stat = file.stat()
        stamp = f"2:{file_stamp(stat)}"
        with self.store.connect() as db:
            row = db.execute(
                "SELECT metadata, stamp, active FROM models WHERE path = ?", (path,)
            ).fetchone()
        if row and not row["active"] and not explicit:
            return 0
        if row and row["stamp"] == stamp:
            model = Model(**json.loads(row["metadata"]))
        else:
            model = inspect(file, json.loads(row["metadata"])["notes"] if row else None)
            final_stat = file.stat()
            if stamp != f"2:{file_stamp(final_stat)}":
                raise ValueError("注册期间文件已更改，请重新扫描")
        return self._save(model, stamp, explicit)

    def _save(self, model: Model, stamp: str, explicit: bool) -> int:
        with self.store.connect() as db:
            # Re-read annotations and active state under the write transaction.
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT metadata, active FROM models WHERE path = ?", (model.path,)).fetchone()
            if row and not row["active"] and not explicit:
                return 0
            metadata = asdict(model)
            if row:
                metadata["notes"] = json.loads(row["metadata"])["notes"]
            db.execute(
                """INSERT INTO models VALUES (?, ?, ?, 1)
                   ON CONFLICT(path) DO UPDATE SET metadata=excluded.metadata,
                       stamp=excluded.stamp, active=1""",
                (model.path, json.dumps(metadata, ensure_ascii=False), stamp),
            )
            return 1

    def annotate(self, path: str, notes: dict) -> None:
        with self.store.connect() as db:
            row = db.execute("SELECT metadata FROM models WHERE path = ?", (path,)).fetchone()
            if row is None:
                raise KeyError(path)
            metadata = json.loads(row[0])
            metadata["notes"] = notes
            db.execute("UPDATE models SET metadata = ? WHERE path = ?",
                       (json.dumps(metadata, ensure_ascii=False), path))

    def remove(self, path: str) -> None:
        with self.store.connect() as db:
            db.execute("UPDATE models SET active = 0 WHERE path = ?", (path,))
