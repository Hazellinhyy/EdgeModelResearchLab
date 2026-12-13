"""SQLite journal, artifact storage and a host-wide inference lock per workspace."""
import fcntl
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from lab.paths import results_dir


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, root: Path | None = None):
        self.root = (root or results_dir()).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS models (
                    path TEXT PRIMARY KEY, metadata TEXT NOT NULL, stamp TEXT NOT NULL,
                    active INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS model_packages (
                    id TEXT NOT NULL, kind TEXT NOT NULL, manifest TEXT NOT NULL,
                    PRIMARY KEY (id, kind)
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, protocol TEXT NOT NULL,
                    model TEXT NOT NULL, config TEXT NOT NULL, state TEXT NOT NULL,
                    started TEXT NOT NULL, ended TEXT, elapsed REAL, result TEXT, error TEXT
                );
                CREATE TABLE IF NOT EXISTS samples (
                    run_id TEXT NOT NULL REFERENCES runs(id), idx INTEGER NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY (run_id, idx)
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(id),
                    created TEXT NOT NULL, payload TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.root / "lab.sqlite3", timeout=15)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with (self.root / "compute.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("已有本地计算任务运行") from exc
            yield

    def create(self, kind: str, protocol: str, model: dict, config: dict) -> str:
        run_id = uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, 'running', ?, NULL, NULL, NULL, NULL)",
                (run_id, kind, protocol, json.dumps(model, ensure_ascii=False),
                 json.dumps(config, ensure_ascii=False), utc_now()),
            )
        return run_id

    def save_sample(self, run_id: str, index: int, payload: dict) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO samples VALUES (?, ?, ?)",
                       (run_id, index, json.dumps(payload, ensure_ascii=False)))

    def finish(self, run_id: str, elapsed: float, result: dict | None = None,
               error: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                """UPDATE runs SET state=?, ended=?, elapsed=?, result=?, error=?
                   WHERE id=? AND state='running'""",
                ("failed" if error is not None else "complete", utc_now(), elapsed,
                 json.dumps(result, ensure_ascii=False), error, run_id),
            )

    def runs(self, run_id: str | None = None) -> list[dict]:
        query = "SELECT * FROM runs"
        params = ()
        if run_id:
            query += " WHERE id=?"
            params = (run_id,)
        with self.connect() as db:
            rows = [dict(row) for row in db.execute(query + " ORDER BY started DESC", params)]
        for row in rows:
            for key in ("model", "config", "result"):
                row[key] = json.loads(row[key]) if row[key] else None
        return rows

    def samples(self, run_id: str) -> Iterator[tuple[int, dict]]:
        with self.connect() as db:
            for row in db.execute("SELECT idx,payload FROM samples WHERE run_id=? ORDER BY idx", (run_id,)):
                yield row["idx"], json.loads(row["payload"])

    def sample_count(self, run_id: str) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM samples WHERE run_id=?", (run_id,)).fetchone()[0]

    def sample(self, run_id: str, index: int) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM samples WHERE run_id=? AND idx=?",
                             (run_id, index)).fetchone()
        if row is None:
            raise KeyError(f"实验 {run_id} 缺少样本 {index}")
        return json.loads(row["payload"])

    def review(self, run_id: str, payload: dict) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO reviews VALUES (?, ?, ?, ?)",
                       (uuid4().hex, run_id, utc_now(), json.dumps(payload, ensure_ascii=False)))

    def reviews(self, run_id: str) -> list[dict]:
        with self.connect() as db:
            return [dict(row) | {"payload": json.loads(row["payload"])} for row in db.execute(
                "SELECT * FROM reviews WHERE run_id=? ORDER BY created", (run_id,)
            )]
