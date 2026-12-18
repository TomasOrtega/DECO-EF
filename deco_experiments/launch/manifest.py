"""JSONL manifest helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


@dataclass
class ManifestRecord:
    run_id: str
    output_dir: str
    status: str
    config_path: str | None = None
    run_index: int | None = None
    seed: int | None = None
    started_at: str | None = None
    finished_at: str | None = None
    message: str = ""
    device: str = "cpu"
    returncode: int | None = None
    command: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def started(cls, run_id: str, output_dir: str, **kwargs: Any) -> "ManifestRecord":
        return cls(
            run_id=run_id,
            output_dir=output_dir,
            status="running",
            started_at=utc_now(),
            **kwargs,
        )

    def finish(self, status: str, message: str = "") -> "ManifestRecord":
        self.status = status
        self.message = message
        self.finished_at = utc_now()
        return self


class RunManifest:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: ManifestRecord) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")

    def records(self) -> list[ManifestRecord]:
        if not self.path.exists():
            return []
        records = []
        for line in self.path.read_text().splitlines():
            if line.strip():
                records.append(ManifestRecord(**json.loads(line)))
        return records

    def latest_status(self, run_id: str) -> str | None:
        status = None
        for record in self.records():
            if record.run_id == run_id:
                status = record.status
        return status

    def latest_by_run_id(self) -> dict[str, ManifestRecord]:
        latest: dict[str, ManifestRecord] = {}
        for record in self.records():
            latest[record.run_id] = record
        return latest


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_completed(output_dir: str | Path) -> bool:
    summary = Path(output_dir) / "summary.json"
    if not summary.exists():
        return False
    try:
        payload = json.loads(summary.read_text())
    except json.JSONDecodeError:
        return False
    return payload.get("status", "completed") in {"completed", "complete", "ok"}


RunRecord = ManifestRecord
Manifest = RunManifest
