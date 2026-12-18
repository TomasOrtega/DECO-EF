import pytest
import torch

from deco_experiments.math.compressors import (
    IdentityCompressor,
    LowRankCompressor,
    ScaledSignCompressor,
    TopKCompressor,
    UniformQuantizationCompressor,
    compress_matrix_rows,
    compressor_residual_alpha,
    make_compressor,
    uniform_quantization_bits_per_coordinate,
    uniform_quantization_levels_for_bits,
)
from deco_experiments.math.graphs import (
    assert_gossip_matrix,
    complete_weights,
    factor_grid,
    make_graph,
    mean_zero_contraction_factor,
    ring_weights,
    spectral_gap,
    toroidal_grid_weights,
    uniform_closed_neighborhood_weights,
)
from deco_experiments.math.potentials import (
    KTPotential,
    Potential,
    ShiftedExponentialPotential,
    clip_by_norm,
    kt_log_potential,
    make_potential,
    shifted_exponential_log_potential,
)


def test_graph_validation_and_error_paths() -> None:
    assert factor_grid(7) == (1, 7)
    with pytest.raises(ValueError, match="n must be positive"):
        factor_grid(0)
    with pytest.raises(ValueError, match="n >= 2"):
        ring_weights(1)
    with pytest.raises(ValueError, match="n > 0"):
        complete_weights(0)
    with pytest.raises(ValueError, match="positive"):
        toroidal_grid_weights(0, 2)
    with pytest.raises(ValueError, match=r"rows\*cols"):
        make_graph("grid", 5, rows=2, cols=3)
    with pytest.raises(ValueError, match="graph name"):
        make_graph("bad", 3)
    with pytest.raises(ValueError, match="square"):
        spectral_gap(torch.ones(2, 3))
    with pytest.raises(ValueError, match="square"):
        mean_zero_contraction_factor(torch.ones(2, 3))


def test_closed_neighborhood_validation_and_gossip_assertions() -> None:
    weights = uniform_closed_neighborhood_weights([{0, 1}, {0, 1}])
    assert_gossip_matrix(weights)
    assert mean_zero_contraction_factor(weights) == pytest.approx(0.0)
    assert spectral_gap(weights) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least one"):
        uniform_closed_neighborhood_weights([])
    with pytest.raises(ValueError, match="include its own"):
        uniform_closed_neighborhood_weights([{1}, {1}])
    with pytest.raises(ValueError, match="outside"):
        uniform_closed_neighborhood_weights([{0, 2}, {1}])
    with pytest.raises(AssertionError, match="symmetric"):
        assert_gossip_matrix(torch.tensor([[1.0, 0.0], [0.5, 0.5]]))
    with pytest.raises(AssertionError, match="doubly stochastic"):
        assert_gossip_matrix(torch.tensor([[0.75, 0.25], [0.25, 0.25]]))


def test_compressor_factories_aliases_and_errors() -> None:
    vector = torch.tensor([0.0, 0.0, 0.0])
    assert isinstance(make_compressor({"name": "none"}), IdentityCompressor)
    assert isinstance(make_compressor({"kind": "top_k", "fraction": 0.34}), TopKCompressor)
    assert isinstance(make_compressor({"name": "sign"}), ScaledSignCompressor)
    assert isinstance(make_compressor({"name": "scalar_quantization", "s": 3}), UniformQuantizationCompressor)
    quantized_from_bits = make_compressor({"name": "uniform_quantization", "b": 4})
    assert isinstance(quantized_from_bits, UniformQuantizationCompressor)
    assert quantized_from_bits.levels == 7
    assert uniform_quantization_levels_for_bits(5) == 15
    assert uniform_quantization_bits_per_coordinate(15) == 5
    assert isinstance(make_compressor({"name": "low-rank", "rank": 1, "shape": [1, 3]}), LowRankCompressor)
    with pytest.raises(ValueError, match="unknown compressor"):
        make_compressor({"name": "mystery"})
    with pytest.raises(ValueError, match="levels"):
        UniformQuantizationCompressor(levels=0)
    with pytest.raises(ValueError, match="rank"):
        LowRankCompressor(rank=0)

    sign = ScaledSignCompressor().compress(vector)
    assert sign.metadata["scale"] == 0.0
    quantized = UniformQuantizationCompressor(levels=2).compress(vector)
    assert torch.equal(quantized.values, torch.zeros_like(vector))
    assert compressor_residual_alpha(IdentityCompressor(), 10) == 0.0
    assert compressor_residual_alpha(TopKCompressor(fraction=0.5), 10) == 0.5
    assert compressor_residual_alpha(ScaledSignCompressor(), 10) == 0.9
    assert compressor_residual_alpha(UniformQuantizationCompressor(levels=8), 64) == 0.25
    assert compressor_residual_alpha(LowRankCompressor(rank=2, rows=5, cols=4), 20) == 0.5
    with pytest.raises(ValueError, match="dimension"):
        compressor_residual_alpha(IdentityCompressor(), 0)


def test_topk_fraction_and_matrix_compression_bit_accounting() -> None:
    matrix = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-4.0, 0.0, 1.0, 2.0]])
    compressor = TopKCompressor(fraction=0.25)
    compressed, bits, residual = compress_matrix_rows(matrix, compressor)
    assert compressed.shape == matrix.shape
    assert int((compressed != 0).sum()) == 2
    assert bits == 2 * compressor.bits(4)
    assert residual > 0


def test_low_rank_shape_inference_and_errors() -> None:
    vector = torch.arange(12, dtype=torch.float32)
    compressor = LowRankCompressor(rank=1, rows=3)
    compressed = compressor.compress(vector)
    assert compressed.values.shape == vector.shape
    assert compressed.metadata["rows"] == 3
    assert compressed.metadata["cols"] == 4
    assert compressed.bits == 32 * (3 + 4 + 1)

    inferred = LowRankCompressor(rank=1)
    assert inferred.matrix_shape(12) == (3, 4)

    with pytest.raises(ValueError, match="does not match"):
        LowRankCompressor(rank=1, rows=2, cols=5).compress(vector)


def test_potential_error_paths_and_factory_predictions() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        clip_by_norm(torch.ones(2), -1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        shifted_exponential_log_potential(1.0, -1)
    with pytest.raises(ValueError, match="positive"):
        shifted_exponential_log_potential(1.0, 1, epsilon=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        kt_log_potential(1.0, -1)
    with pytest.raises(ValueError, match="positive"):
        kt_log_potential(1.0, 1, epsilon=0.0)
    with pytest.raises(ValueError, match="requires t >= 1"):
        KTPotential().betting_fraction(0.5, 0)
    with pytest.raises(ValueError, match="requires t >= 1"):
        ShiftedExponentialPotential().bet(torch.ones(2), 0)

    gradient = torch.tensor([1.0, -2.0])
    assert torch.isfinite(make_potential({"name": "kt"}).predict(gradient, 3)).all()
    assert torch.isfinite(Potential(name="shifted-exponential").predict(gradient, 3)).all()
    with pytest.raises(ValueError, match="unknown potential"):
        Potential(name="unknown").predict(gradient, 3)
