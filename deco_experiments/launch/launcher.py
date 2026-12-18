"""Process launcher and device assignment."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Sequence

from ..core.config import RunSpec, infer_run_index, load_runs, write_run_config
from .manifest import ManifestRecord, RunManifest, is_completed


@dataclass(frozen=True)
class Device:
    kind: str
    index: int | None = None

    @property
    def torch_name(self) -> str:
        if self.kind == "cuda" and self.index is not None:
            return f"cuda:{self.index}"
        return "cpu"

    @property
    def visible_cuda_devices(self) -> str | None:
        if self.kind == "cuda" and self.index is not None:
            return str(self.index)
        return None


DeviceAssignment = Device


@dataclass(frozen=True)
class LaunchResult:
    run_id: str
    status: str
    returncode: int | None
    output_dir: Path


def discover_devices(*, force_cpu: bool = False) -> list[Device]:
    if force_cpu:
        return [Device("cpu")]
    try:
        import torch

        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        count = 0
    if count <= 0:
        return [Device("cpu")]
    return [Device("cuda", index) for index in range(count)]


def job_array_index_from_env() -> int | None:
    return infer_run_index()


def should_skip(run: RunSpec, *, resume: bool = True) -> bool:
    return resume and is_completed(run.output_dir)


def run_indices_for_config(config_path: str | Path) -> Sequence[int]:
    return range(len(load_runs(config_path)))


def launch_runs(
    config_path: str | Path,
    *,
    run_index: int | None = None,
    max_workers: int | None = None,
    resume: bool = True,
    manifest_path: str | Path | None = None,
    module: str = "deco_experiments.cli",
    force_cpu: bool = False,
    dry_run: bool = False,
    command: Sequence[str] | None = None,
) -> int:
    if run_index is None:
        run_index = job_array_index_from_env()
    runs = load_runs(config_path, run_index=run_index)
    output_root = _output_root_from_runs(runs)
    launcher = Launcher(
        manifest_path=manifest_path or output_root / "manifest.jsonl",
        module=module,
        command=command,
        force_cpu=force_cpu,
        dry_run=dry_run,
    )
    results = launcher.launch(runs, resume=resume, max_workers=max_workers)
    return sum(1 for result in results if result.status == "failed")


class Launcher:
    """Launch independent runs as subprocesses with round-robin devices."""

    def __init__(
        self,
        *,
        manifest_path: str | Path,
        module: str = "deco_experiments.cli",
        command: Sequence[str] | None = None,
        force_cpu: bool = False,
        dry_run: bool = False,
    ):
        self.manifest = RunManifest(manifest_path)
        self.module = module
        self.command = list(command) if command is not None else None
        self.devices = discover_devices(force_cpu=force_cpu)
        self.dry_run = dry_run

    def launch(
        self,
        runs: Sequence[RunSpec],
        *,
        resume: bool = True,
        max_workers: int | None = None,
    ) -> list[LaunchResult]:
        if not runs:
            return []
        worker_count = max(1, min(max_workers or len(self.devices), len(runs)))
        results: list[LaunchResult] = []
        pending = iter(runs)
        active: list[tuple[subprocess.Popen[str], RunSpec, ManifestRecord, float]] = []

        try:
            from tqdm import tqdm
        except ModuleNotFoundError:  # pragma: no cover
            tqdm = None

        progress = tqdm(total=len(runs), desc="runs", unit="run") if tqdm else None
        try:
            while True:
                while len(active) < worker_count:
                    try:
                        run = next(pending)
                    except StopIteration:
                        break
                    if should_skip(run, resume=resume):
                        results.append(LaunchResult(run.run_id, "skipped", None, run.output_dir))
                        if progress:
                            progress.update(1)
                        continue
                    device = self.devices[(len(active) + len(results)) % len(self.devices)]
                    started = self._start(run, device)
                    if started is None:
                        results.append(LaunchResult(run.run_id, "planned", None, run.output_dir))
                        if progress:
                            progress.update(1)
                    else:
                        active.append(started)

                if not active:
                    break

                time.sleep(0.2)
                remaining: list[tuple[subprocess.Popen[str], RunSpec, ManifestRecord, float]] = []
                for proc, run, record, start_time in active:
                    returncode = proc.poll()
                    if returncode is None:
                        remaining.append((proc, run, record, start_time))
                        continue
                    status = "completed" if returncode == 0 else "failed"
                    elapsed = time.monotonic() - start_time
                    self.manifest.append(
                        ManifestRecord(
                            run.run_id,
                            str(run.output_dir),
                            status,
                            record.config_path,
                            run.run_index,
                            run.seed,
                            started_at=record.started_at,
                            finished_at=_utc_now(),
                            device=record.device,
                            returncode=returncode,
                            command=record.command,
                            metadata={**record.metadata, "elapsed_seconds": elapsed},
                        )
                    )
                    results.append(LaunchResult(run.run_id, status, returncode, run.output_dir))
                    if progress:
                        progress.update(1)
                active = remaining
        finally:
            if progress:
                progress.close()
        return results

    def _start(
        self,
        run: RunSpec,
        device: Device,
    ) -> tuple[subprocess.Popen[str], RunSpec, ManifestRecord, float] | None:
        run.output_dir.mkdir(parents=True, exist_ok=True)
        run_config_path = run.output_dir / "config.json"
        write_run_config(run_config_path, run)
        metadata = _metadata(run, device)
        _write_json(run.output_dir / "metadata.json", {**metadata, "status": "running"})
        cmd = self._command(run_config_path, run, device)
        record = ManifestRecord.started(
            run.run_id,
            str(run.output_dir),
            config_path=str(run_config_path),
            run_index=run.run_index,
            seed=run.seed,
            device=device.torch_name,
            command=cmd,
            metadata=metadata,
        )
        self.manifest.append(record)
        if self.dry_run:
            self.manifest.append(record.finish("planned", "dry run"))
            _write_json(run.output_dir / "metadata.json", {**metadata, "status": "planned"})
            return None

        env = os.environ.copy()
        env["DECO_RUN_INDEX"] = str(run.run_index)
        env["DECO_RUN_ID"] = run.run_id
        env["DECO_OUTPUT_DIR"] = str(run.output_dir)
        env["DECO_DEVICE"] = device.torch_name
        if device.visible_cuda_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = device.visible_cuda_devices
        elif device.kind == "cpu":
            env.setdefault("CUDA_VISIBLE_DEVICES", "")

        stdout = (run.output_dir / "stdout.log").open("a", encoding="utf-8")
        stderr = (run.output_dir / "stderr.log").open("a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path.cwd()),
            env=env,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
        return proc, run, record, time.monotonic()

    def _command(self, config_path: Path, run: RunSpec, device: Device) -> list[str]:
        if self.command is not None:
            return [
                token.format(
                    config=str(config_path),
                    run_index=0,
                    source_run_index=run.run_index,
                    output_dir=str(run.output_dir),
                    device=device.torch_name,
                    seed=run.seed,
                )
                for token in self.command
            ]
        return [
            sys.executable,
            "-m",
            self.module,
            "run-one",
            "--config",
            str(config_path),
            "--run-index",
            "0",
            "--device",
            device.torch_name,
        ]


def _metadata(run: RunSpec, device: Device) -> dict[str, object]:
    payload: dict[str, object] = {
        "run_id": run.run_id,
        "run_index": run.run_index,
        "seed": run.seed,
        "device": device.torch_name,
        "python": sys.version,
        "platform": platform.platform(),
        "argv": sys.argv,
    }
    try:
        import torch

        payload["package_versions"] = {"torch": torch.__version__}
    except Exception:
        payload["package_versions"] = {}
    return payload


def _output_root_from_runs(runs: Sequence[RunSpec]) -> Path:
    if not runs:
        return Path("outputs")
    try:
        return runs[0].output_dir.parents[1]
    except IndexError:
        return runs[0].output_dir.parent


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")
