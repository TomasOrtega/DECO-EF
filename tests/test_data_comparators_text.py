from pathlib import Path
import bz2
import json

import torch

from deco_experiments.data import (
    file_sha256,
    libsvm_dataset_metadata,
    make_stream_split,
    normalize_rows_l2,
    open_text,
    parse_libsvm,
    partition_clients,
    save_libsvm_cache_metadata,
    standardize_targets,
    synthetic_regression_stream,
)
from deco_experiments.runners.comparators import absolute_loss, fit_absolute_loss_comparator


def test_libsvm_parser_normalization_split_and_clients(tmp_path: Path) -> None:
    path = tmp_path / "tiny.libsvm"
    path.write_text("1.0 1:3 3:4\n-1.0 2:5\n0.5 1:1 2:2 3:2\n", encoding="utf-8")

    x, y = parse_libsvm(path, num_features=4)
    assert x.shape == (3, 4)
    assert torch.allclose(y, torch.tensor([1.0, -1.0, 0.5]))

    x = normalize_rows_l2(x)
    assert torch.all(x.norm(dim=1) <= 1.0 + 1.0e-6)

    split = make_stream_split(x, y, eval_fraction=1 / 3, seed=7)
    assert split.train_x.shape[0] == 2
    assert split.eval_x.shape[0] == 1

    clients = partition_clients(split.train_x, split.train_y, num_clients=2, shuffle=False)
    rounds = list(clients.rounds())
    assert len(rounds) == 1
    assert rounds[0][0].shape == (2, 4)


def test_libsvm_registry_metadata_and_compressed_text(tmp_path: Path) -> None:
    metadata = libsvm_dataset_metadata("cadata")
    assert metadata["num_features"] == 8
    assert str(metadata["url"]).endswith("/cadata")
    year_metadata = libsvm_dataset_metadata("year_prediction_msd")
    assert year_metadata["num_features"] == 90
    assert str(year_metadata["url"]).endswith("/YearPredictionMSD.bz2")

    compressed = tmp_path / "tiny.libsvm.bz2"
    compressed.write_bytes(bz2.compress(b"2.0 1:1 2:-1\n3.0 1:0.5\n"))
    with open_text(compressed) as handle:
        assert handle.readline().startswith("2.0")

    x, y = parse_libsvm(compressed, num_features=2, max_examples=1)
    assert x.shape == (1, 2)
    assert torch.allclose(y, torch.tensor([2.0]))

    standardized, mean, scale = standardize_targets(torch.tensor([1.0, 2.0, 3.0]))
    assert torch.allclose(standardized.mean(), torch.tensor(0.0), atol=1.0e-6)
    assert torch.allclose(mean, torch.tensor(2.0))
    assert scale > 0

    sidecar = save_libsvm_cache_metadata(compressed, {"sha256": file_sha256(compressed)})
    payload = json.loads(sidecar.read_text())
    assert payload["sha256"] == file_sha256(compressed)


def test_absolute_loss_comparator_improves_synthetic_stream() -> None:
    x, y, _ = synthetic_regression_stream(num_examples=48, num_features=5, seed=4)
    baseline = absolute_loss(torch.zeros(x.shape[1]), x, y).item()
    result = fit_absolute_loss_comparator(x, y, lr=0.08, steps=80, l2_radius=2.0, seed=4)
    assert result.weights.shape == (5,)
    assert result.final_loss < baseline

