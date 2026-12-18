import gzip
from pathlib import Path

import pytest
import torch

from deco_experiments.data import (
    make_stream_split,
    normalize_rows_l2,
    open_text,
    parse_libsvm,
    partition_clients,
    prepare_regression_features,
)


def test_parse_libsvm_rejects_invalid_rows_and_dimensions(tmp_path: Path) -> None:
    invalid_label = tmp_path / "invalid_label.libsvm"
    invalid_label.write_text("nope 1:2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid label"):
        parse_libsvm(invalid_label)

    zero_based = tmp_path / "zero_based.libsvm"
    zero_based.write_text("1 0:2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one-based"):
        parse_libsvm(zero_based)

    too_small = tmp_path / "too_small.libsvm"
    too_small.write_text("1 3:2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="smaller than observed"):
        parse_libsvm(too_small, num_features=2)


def test_parse_libsvm_uses_cache_hook_for_nonlocal_sources(tmp_path: Path) -> None:
    def cache_hook(source: str, cache_root: Path) -> Path:
        cached = cache_root / f"{source}.libsvm"
        cached.write_text("2 1:1 2:-1\n", encoding="utf-8")
        return cached

    x, y = parse_libsvm("remote-id", cache_dir=tmp_path, cache_hook=cache_hook)
    assert x.shape == (1, 2)
    assert torch.allclose(y, torch.tensor([2.0]))


def test_registered_libsvm_source_requires_explicit_download() -> None:
    with pytest.raises(FileNotFoundError, match="allow_download=True"):
        parse_libsvm("abalone", allow_download=False)


def test_gzip_open_text_and_stream_split_validation(tmp_path: Path) -> None:
    compressed = tmp_path / "tiny.libsvm.gz"
    compressed.write_bytes(gzip.compress(b"1 1:0.5\n"))
    with open_text(compressed) as handle:
        assert handle.readline() == "1 1:0.5\n"

    x = torch.ones(3, 2)
    y = torch.ones(2)
    with pytest.raises(ValueError, match="same number"):
        make_stream_split(x, y)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        make_stream_split(torch.ones(3, 2), torch.ones(3), eval_fraction=1.0)

    ordered = make_stream_split(
        torch.arange(6).reshape(6, 1).float(),
        torch.arange(6).float(),
        eval_fraction=1 / 3,
        shuffle=False,
    )
    assert torch.equal(ordered.eval_y, torch.tensor([0.0, 1.0]))
    assert torch.equal(ordered.train_y, torch.tensor([2.0, 3.0, 4.0, 5.0]))


def test_feature_preparation_and_partition_validation() -> None:
    x = torch.tensor([[3.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
    y = torch.tensor([1.0, 2.0, 3.0])
    prepared, stats = prepare_regression_features(x, standardize=False, row_radius=0.5)
    assert stats == {"standardize": False, "row_radius": 0.5}
    assert torch.all(prepared.norm(dim=1) <= 0.5 + 1.0e-6)

    with pytest.raises(ValueError, match="positive"):
        normalize_rows_l2(x, radius=0.0)
    with pytest.raises(ValueError, match="positive"):
        partition_clients(x, y, num_clients=0)
    with pytest.raises(ValueError, match="same number"):
        partition_clients(x, y[:2], num_clients=2)
    with pytest.raises(ValueError, match="round_robin"):
        partition_clients(x, y, num_clients=2, mode="bad")

