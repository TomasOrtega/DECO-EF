"""Offline-safe data utilities for DECO experiments.

The helpers here intentionally avoid mandatory downloads.  Real LIBSVM files can
be parsed from disk, while tiny synthetic streams provide deterministic CPU
smoke tests for runners and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import bz2
import gzip
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence
import hashlib
import json
import math
import ssl
import urllib.request
from urllib.error import URLError

import torch


TensorPair = tuple[torch.Tensor, torch.Tensor]
CacheHook = Callable[[str, Path], Path | None]
LIBSVM_REGRESSION_BASE_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression"

LIBSVM_DATASETS: dict[str, dict[str, object]] = {
    "abalone": {
        "url": f"{LIBSVM_REGRESSION_BASE_URL}/abalone",
        "num_examples": 4177,
        "num_features": 8,
        "source": "UCI / Abalone",
    },
    "cadata": {
        "url": f"{LIBSVM_REGRESSION_BASE_URL}/cadata",
        "num_examples": 20640,
        "num_features": 8,
        "source": "StatLib / houses.zip",
    },
    "cpusmall": {
        "url": f"{LIBSVM_REGRESSION_BASE_URL}/cpusmall",
        "num_examples": 8192,
        "num_features": 12,
        "source": "Delve / comp-activ",
    },
    "space_ga": {
        "url": f"{LIBSVM_REGRESSION_BASE_URL}/space_ga",
        "num_examples": 3107,
        "num_features": 6,
        "source": "StatLib / space_ga",
    },
    "year_prediction_msd": {
        "url": f"{LIBSVM_REGRESSION_BASE_URL}/YearPredictionMSD.bz2",
        "num_examples": 463715,
        "num_features": 90,
        "source": "UCI / YearPredictionMSD",
    },
}


@dataclass(frozen=True)
class StreamSplit:
    """A deterministic train/eval stream split."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    eval_x: torch.Tensor
    eval_y: torch.Tensor
    permutation: torch.Tensor


@dataclass(frozen=True)
class ClientStreams:
    """Per-client online streams with a dense feature matrix per client."""

    xs: list[torch.Tensor]
    ys: list[torch.Tensor]

    @property
    def num_clients(self) -> int:
        return len(self.xs)

    @property
    def num_features(self) -> int:
        if not self.xs:
            return 0
        return int(self.xs[0].shape[1])

    def rounds(self, drop_last: bool = True) -> Iterator[TensorPair]:
        """Yield synchronous rounds shaped ``(num_clients, dim)`` and ``(num_clients,)``."""

        if not self.xs:
            return
        lengths = [int(x.shape[0]) for x in self.xs]
        total = min(lengths) if drop_last else max(lengths)
        for t in range(total):
            batch_x: list[torch.Tensor] = []
            batch_y: list[torch.Tensor] = []
            for x_client, y_client in zip(self.xs, self.ys):
                if t < x_client.shape[0]:
                    batch_x.append(x_client[t])
                    batch_y.append(y_client[t])
                elif not drop_last:
                    batch_x.append(torch.zeros_like(x_client[0]))
                    batch_y.append(torch.zeros_like(y_client[0]))
            yield torch.stack(batch_x, dim=0), torch.stack(batch_y, dim=0).reshape(-1)


def _resolve_libsvm_source(
    source: str | Path,
    cache_dir: str | Path | None = None,
    cache_hook: CacheHook | None = None,
    allow_download: bool = False,
    allow_insecure_ssl: bool = False,
) -> Path:
    """Resolve a local path, cache hook result, or optional URL download."""

    path = Path(source)
    if path.exists():
        return path

    if cache_hook is not None:
        if cache_dir is None:
            raise ValueError("cache_dir is required when cache_hook is provided")
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        resolved = cache_hook(str(source), cache_root)
        if resolved is not None and Path(resolved).exists():
            return Path(resolved)

    source_text = str(source)
    registry_entry = LIBSVM_DATASETS.get(source_text)
    if registry_entry is not None:
        source_text = str(registry_entry["url"])

    if source_text.startswith(("http://", "https://")):
        if not allow_download:
            raise FileNotFoundError(
                f"{source!r} resolves to {source_text!r}; pass allow_download=True or provide a cache_hook"
            )
        if cache_dir is None:
            raise ValueError("cache_dir is required for downloads")
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()[:16]
        filename = source_text.rstrip("/").split("/")[-1] or f"libsvm-{digest}.txt"
        target = cache_root / filename
        if target.exists() and target.stat().st_size == 0:
            target.unlink()
        if not target.exists():
            download_url(source_text, target, allow_insecure_ssl=allow_insecure_ssl)
            save_libsvm_cache_metadata(
                target,
                {
                    "requested_source": str(source),
                    "url": source_text,
                    "sha256": file_sha256(target),
                    "bytes": target.stat().st_size,
                    "registry": registry_entry or {},
                },
            )
        return target

    raise FileNotFoundError(f"LIBSVM source not found: {source}")


def parse_libsvm(
    source: str | Path,
    *,
    num_features: int | None = None,
    dtype: torch.dtype = torch.float32,
    cache_dir: str | Path | None = None,
    cache_hook: CacheHook | None = None,
    allow_download: bool = False,
    allow_insecure_ssl: bool = False,
    max_examples: int | None = None,
) -> TensorPair:
    """Parse a LIBSVM regression/classification text file into dense tensors.

    Feature indices are one-based, matching the LIBSVM convention.  ``num_features``
    may be supplied to keep a known ambient dimension; otherwise it is inferred
    from the largest feature index present in the file.
    """

    path = _resolve_libsvm_source(source, cache_dir, cache_hook, allow_download, allow_insecure_ssl)
    labels: list[float] = []
    rows: list[dict[int, float]] = []
    max_index = 0

    with open_text(path) as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if max_examples is not None and len(labels) >= max_examples:
                break
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            try:
                labels.append(float(parts[0]))
            except ValueError as exc:
                raise ValueError(f"Invalid label on line {line_number}: {parts[0]!r}") from exc

            row: dict[int, float] = {}
            for token in parts[1:]:
                if ":" not in token:
                    continue
                index_text, value_text = token.split(":", 1)
                index = int(index_text) - 1
                if index < 0:
                    raise ValueError(f"LIBSVM indices must be one-based on line {line_number}")
                value = float(value_text)
                row[index] = value
                max_index = max(max_index, index + 1)
            rows.append(row)

    dim = num_features if num_features is not None else max_index
    if dim < max_index:
        raise ValueError(f"num_features={dim} is smaller than observed dimension {max_index}")

    x = torch.zeros((len(rows), dim), dtype=dtype)
    for i, row in enumerate(rows):
        for j, value in row.items():
            x[i, j] = value
    y = torch.tensor(labels, dtype=dtype)
    return x, y


def download_libsvm_dataset(
    name: str,
    *,
    cache_dir: str | Path = "data/libsvm",
    force: bool = False,
    allow_insecure_ssl: bool = True,
) -> Path:
    """Download a registered LIBSVM regression dataset into the cache."""

    metadata = libsvm_dataset_metadata(name)
    target = Path(cache_dir) / Path(str(metadata["url"])).name
    if force and target.exists():
        target.unlink()
        sidecar = target.with_suffix(target.suffix + ".metadata.json")
        if sidecar.exists():
            sidecar.unlink()
    return _resolve_libsvm_source(
        name,
        cache_dir=cache_dir,
        allow_download=True,
        allow_insecure_ssl=allow_insecure_ssl,
    )


def download_url(
    url: str,
    target: str | Path,
    *,
    allow_insecure_ssl: bool = False,
    timeout_seconds: float = 60.0,
) -> None:
    """Download a public dataset URL, with an explicit SSL fallback if enabled."""

    target = Path(target)
    partial = target.with_suffix(target.suffix + ".part")

    def download_once(context: ssl.SSLContext | None) -> None:
        if partial.exists():
            partial.unlink()
        try:
            with urllib.request.urlopen(url, context=context, timeout=timeout_seconds) as response, partial.open(
                "wb"
            ) as handle:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
        except Exception:
            if partial.exists():
                partial.unlink()
            raise
        partial.replace(target)

    try:
        download_once(None)
    except URLError:
        if not allow_insecure_ssl or not url.startswith("https://"):
            raise
        download_once(ssl._create_unverified_context())


def save_libsvm_cache_metadata(path: str | Path, metadata: dict[str, object]) -> Path:
    """Write sidecar metadata for a cached LIBSVM file."""

    target = Path(path).with_suffix(Path(path).suffix + ".metadata.json")
    target.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    return target


def libsvm_dataset_metadata(name: str) -> dict[str, object]:
    """Return known metadata for a registered LIBSVM regression dataset."""

    try:
        return dict(LIBSVM_DATASETS[name])
    except KeyError as exc:
        known = ", ".join(sorted(LIBSVM_DATASETS))
        raise KeyError(f"Unknown LIBSVM dataset {name!r}; known datasets: {known}") from exc


def file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_text(path: str | Path):
    """Open plain, gzip, or bzip2 LIBSVM text as a text stream."""

    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    if path.suffix == ".bz2":
        return bz2.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def normalize_rows_l2(
    x: torch.Tensor,
    *,
    radius: float = 1.0,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    """Scale each row so ``||x_i||_2 <= radius``."""

    if radius <= 0:
        raise ValueError("radius must be positive")
    norms = x.norm(dim=1, keepdim=True)
    scales = torch.clamp(radius / torch.clamp(norms, min=eps), max=1.0)
    return x * scales


def standardize_features(
    x: torch.Tensor,
    *,
    mean: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Column-standardize features and return ``(x_standardized, mean, scale)``."""

    if mean is None:
        mean = x.mean(dim=0)
    centered = x - mean
    if scale is None:
        scale = centered.std(dim=0, unbiased=False)
    safe_scale = torch.where(scale > eps, scale, torch.ones_like(scale))
    return centered / safe_scale, mean, safe_scale


def standardize_targets(
    y: torch.Tensor,
    *,
    mean: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standardize regression targets and return ``(y_standardized, mean, scale)``."""

    if mean is None:
        mean = y.mean()
    centered = y - mean
    if scale is None:
        scale = centered.std(unbiased=False)
    safe_scale = torch.where(scale > eps, scale, torch.ones_like(scale))
    return centered / safe_scale, mean, safe_scale


def prepare_regression_features(
    x: torch.Tensor,
    *,
    standardize: bool = False,
    row_radius: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float | bool]]:
    """Prepare regression features for the online loss.

    The paper experiments row-scale features by default to enforce
    ``||z_t||_2 <= 1``.  Column standardization remains available for
    exploratory runs via ``standardize=True``.
    """

    stats: dict[str, torch.Tensor | float | bool] = {"standardize": standardize}
    if standardize:
        x, mean, scale = standardize_features(x)
        stats["mean"] = mean
        stats["scale"] = scale
    x = normalize_rows_l2(x, radius=row_radius)
    stats["row_radius"] = float(row_radius)
    return x, stats


def make_stream_split(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    eval_fraction: float = 0.2,
    seed: int = 0,
    shuffle: bool = True,
) -> StreamSplit:
    """Optionally shuffle once and split into train/eval streams."""

    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")
    if not 0.0 <= eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in [0, 1)")
    if shuffle:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        permutation = torch.randperm(x.shape[0], generator=generator)
    else:
        permutation = torch.arange(x.shape[0])
    eval_count = int(math.floor(x.shape[0] * eval_fraction))
    eval_idx = permutation[:eval_count]
    train_idx = permutation[eval_count:]
    return StreamSplit(x[train_idx], y[train_idx], x[eval_idx], y[eval_idx], permutation)


def partition_clients(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    num_clients: int,
    mode: str = "round_robin",
    seed: int = 0,
    shuffle: bool = True,
) -> ClientStreams:
    """Partition a stream into client-local streams."""

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same number of rows")

    indices = torch.arange(x.shape[0])
    if shuffle:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        indices = indices[torch.randperm(indices.numel(), generator=generator)]

    if mode == "round_robin":
        parts = [indices[i::num_clients] for i in range(num_clients)]
    elif mode == "contiguous":
        parts = list(torch.tensor_split(indices, num_clients))
    else:
        raise ValueError("mode must be 'round_robin' or 'contiguous'")

    return ClientStreams([x[idx].clone() for idx in parts], [y[idx].clone() for idx in parts])


def synthetic_regression_stream(
    *,
    num_examples: int = 96,
    num_features: int = 8,
    noise_std: float = 0.03,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create a tiny theorem-aligned absolute-loss regression stream."""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(num_examples, num_features, generator=generator)
    x = normalize_rows_l2(x)
    w_star = torch.randn(num_features, generator=generator)
    w_star = w_star / torch.clamp(w_star.norm(), min=1.0e-12)
    noise = noise_std * torch.randn(num_examples, generator=generator)
    y = x.mv(w_star) + noise
    return x, y, w_star


def synthetic_heterogeneous_client_streams(
    *,
    num_clients: int = 20,
    num_rounds: int = 3000,
    num_features: int = 20,
    center_scale: float = 1.5,
    noise_std: float = 0.03,
    seed: int = 0,
) -> tuple[ClientStreams, torch.Tensor, dict[str, float | int | str]]:
    """Create personalized per-agent regression streams with shared signal."""

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if num_rounds <= 0:
        raise ValueError("num_rounds must be positive")
    if num_features <= 0:
        raise ValueError("num_features must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    w_star = torch.randn(num_features, generator=generator)
    w_star = w_star / torch.clamp(w_star.norm(), min=1.0e-12)
    base = torch.randn(num_rounds, num_features, generator=generator)
    centers = center_scale * torch.randn(num_clients, num_features, generator=generator)
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for center in centers:
        x_client = normalize_rows_l2(base + center)
        noise = noise_std * torch.randn(num_rounds, generator=generator)
        y_client = x_client.mv(w_star) + noise
        xs.append(x_client)
        ys.append(y_client)
    metadata = {
        "name": "synthetic_heterogeneous",
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "num_features": num_features,
        "center_scale": float(center_scale),
        "noise_std": float(noise_std),
    }
    return ClientStreams(xs, ys), w_star, metadata


def iter_client_rounds(client_streams: ClientStreams, *, drop_last: bool = True) -> Iterable[TensorPair]:
    """Functional wrapper around :meth:`ClientStreams.rounds`."""

    return client_streams.rounds(drop_last=drop_last)
