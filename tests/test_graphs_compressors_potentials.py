import math

import pytest
import torch

from deco_experiments.math.compressors import (
    IdentityCompressor,
    LowRankCompressor,
    ScaledSignCompressor,
    TopKCompressor,
    UniformScalarQuantizationCompressor,
    UniformQuantizationCompressor,
    bit_count,
    residual_norm,
)
from deco_experiments.math.graphs import (
    assert_gossip_matrix,
    complete_weight_matrix,
    make_graph,
    ring_weight_matrix,
    toroidal_grid_weight_matrix,
)
from deco_experiments.math.potentials import (
    KTPotential,
    Potential,
    ShiftedExponentialPotential,
    clip_by_norm,
    kt_log_potential,
    kt_prediction,
    shifted_exponential_log_potential,
    shifted_exponential_fraction,
    shifted_exponential_prediction,
)


def test_graphs_are_symmetric_and_doubly_stochastic() -> None:
    for graph in [
        make_graph("ring", 6),
        make_graph("complete", 6),
        make_graph("toroidal-grid", 6, rows=2, cols=3),
    ]:
        assert_gossip_matrix(graph.weights)
        assert 0.0 <= graph.spectral_gap <= 1.0
        assert 0.0 <= graph.mean_zero_contraction_factor <= 1.0
        assert graph.spectral_gap == pytest.approx(1.0 - graph.mean_zero_contraction_factor)
        assert graph.metadata["spectral_gap"] == pytest.approx(graph.spectral_gap)
        assert graph.metadata["mean_zero_contraction_factor"] == pytest.approx(
            graph.mean_zero_contraction_factor
        )
    assert ring_weight_matrix(6).shape == (6, 6)
    assert toroidal_grid_weight_matrix(3, 4).shape == (12, 12)
    assert torch.allclose(complete_weight_matrix(5), torch.full((5, 5), 0.2, dtype=torch.float64))


def test_compressor_bit_counts_and_residuals() -> None:
    vector = torch.tensor([1.0, -2.0, 0.25, 0.0])
    identity = IdentityCompressor().compress(vector)
    assert identity.bits == 128
    assert identity.residual_norm == 0.0

    topk = TopKCompressor(k=2).compress(vector)
    assert int((topk.values != 0).sum()) == 2
    assert topk.bits == 2 * (32 + 2)
    assert topk.residual_norm > 0
    tied = TopKCompressor(k=2).compress(torch.tensor([2.0, -2.0, 1.0]))
    assert torch.equal(tied.values, torch.tensor([2.0, -2.0, 0.0]))

    sign = ScaledSignCompressor().compress(vector)
    assert sign.bits == 36
    assert sign.values.shape == vector.shape

    quantized = UniformQuantizationCompressor(levels=4).compress(vector)
    assert quantized.bits == 32 + 4 * 4
    assert quantized.values.shape == vector.shape

    low_rank_matrix = torch.tensor([[1.0, 0.0], [0.0, 0.5]])
    low_rank = LowRankCompressor(rank=1, rows=2, cols=2).compress(low_rank_matrix.reshape(-1))
    assert low_rank.bits == 32 * 1 * (2 + 2 + 1)
    assert low_rank.values.shape == (4,)
    assert low_rank.residual_norm > 0

    assert UniformScalarQuantizationCompressor is UniformQuantizationCompressor
    assert bit_count(IdentityCompressor(), 4) == 128
    assert residual_norm(vector, IdentityCompressor()) == 0.0


def test_potentials_are_finite_and_clipped() -> None:
    g = torch.tensor([3.0, 4.0])
    clipped = clip_by_norm(g, 2.0)
    assert clipped.norm() <= 2.0 + 1.0e-6

    pred = shifted_exponential_prediction(g, 4, radius=2.0)
    assert torch.isfinite(pred).all()
    assert pred.norm() <= 2.0 + 1.0e-6
    assert 0.0 < float(shifted_exponential_fraction(g.norm(), 4)) < 1.0
    assert torch.isfinite(shifted_exponential_log_potential(2.0, 4))

    kt = kt_prediction(g, 3)
    assert torch.isfinite(kt).all()
    assert kt.norm() <= 1.0 + 1.0e-6
    assert math.isfinite(kt_log_potential(1.0, 3))
    assert torch.isfinite(ShiftedExponentialPotential(0.5).prediction(g, 3)).all()
    assert torch.isfinite(KTPotential(0.5).prediction(g, 3)).all()

    theory_pred = Potential(name="shifted_exp").predict(torch.tensor([20.0, 0.0]), 20)
    assert torch.isfinite(theory_pred).all()
    assert theory_pred[0] < 0.0
    assert theory_pred.norm() > 1.0

    clipped_theory_pred = Potential(name="kt").predict(torch.tensor([200.0, 0.0]), 20)
    boundary_theory_pred = Potential(name="kt").predict(torch.tensor([20.0, 0.0]), 20)
    assert torch.allclose(clipped_theory_pred, boundary_theory_pred)
