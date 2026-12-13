import importlib.util
import tempfile
from pathlib import Path

spec=importlib.util.spec_from_file_location('scan',Path(__file__).parents[1]/'scripts/scan_models.py')
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
def test_sha256_deterministic():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'x'; p.write_bytes(b'edge-model')
        assert mod.sha256(p)==mod.sha256(p)
