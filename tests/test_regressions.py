import torch

from deco_experiments.data import ClientStreams
from deco_experiments.math.compressors import CompressionResult, Compressor
from deco_experiments.runners.online import run_online_regression


class HalfCompressor(Compressor):
    def compress(self, vector):
        return CompressionResult(vector / 2, 32 * vector.numel(), float(vector.norm()) / 2, {})


class LinearPrediction:
    def predict(self, gradient_sum, t):
        return -gradient_sum


def test_deco_tracks_state_difference_without_double_counting_residual():
    clients = ClientStreams(
        [torch.tensor([[1.0], [1.0], [1.0]]), torch.tensor([[0.0], [0.0], [0.0]])],
        [torch.full((3,), 10.0), torch.full((3,), 10.0)],
    )
    mixing = torch.full((2, 2), 0.5, dtype=torch.float64)
    state = torch.zeros((2, 1), dtype=torch.float64)
    tracker = state.clone()
    for _ in range(3):
        state += torch.tensor([[-1.0], [0.0]])
        tracker += (state - tracker) / 2
        state += 0.5 * (mixing @ tracker - tracker)
    output = run_online_regression(
        clients, None, method="deco_ef", graph_weights=mixing,
        compressor=HalfCompressor(), potential=LinearPrediction(), gamma=0.5,
    )
    torch.testing.assert_close(output.final_states, -state)
    assert output.metrics[0].disagreement == 0.0


def test_scaled_sign_encodes_zero_with_the_positive_sign_bit():
    from deco_experiments.math.compressors import ScaledSignCompressor, compress_matrix_rows
    vector = torch.tensor([1.0, 0.0])
    compressor = ScaledSignCompressor()
    torch.testing.assert_close(compressor.compress(vector).values, torch.tensor([0.5, 0.5]))
    torch.testing.assert_close(compress_matrix_rows(vector[None], compressor)[0][0], torch.tensor([0.5, 0.5]))


def test_prediction_overflow_is_not_silently_capped():
    from deco_experiments.math.potentials import _safe_exp
    assert torch.isinf(_safe_exp(1000.0, dtype=torch.float64, device=torch.device("cpu")))


def test_dc_dogd_uses_current_compressed_tracker_and_projection():
    from deco_experiments.math.potentials import Potential
    clients = ClientStreams([torch.ones(3,1),torch.zeros(3,1)], [torch.full((3,),10.0),torch.full((3,),10.0)])
    mixing = torch.full((2,2),0.5,dtype=torch.float64)
    output = run_online_regression(clients,None,method="dc_dogd",graph_weights=mixing,compressor=HalfCompressor(),potential=Potential(),eta0=1,gamma=0.5,l2_radius=0.8)
    state = torch.zeros((2,1),dtype=torch.float64)
    tracker = state.clone()
    for t in range(1,4):
        tracker += (state-tracker)/2
        state = (state + 0.5*(mixing@tracker-tracker) + torch.tensor([[1.0],[0.0]])/t**0.5).clamp(-0.8,0.8)
    torch.testing.assert_close(output.final_states,state)
    assert output.summary["transmitted_bits"] == 3*2*32
    assert output.summary["projection_events"] == 3
    assert output.summary["max_preprojection_norm"] >= 1.0


def test_batched_compression_matches_individual_payloads():
    from deco_experiments.math.compressors import make_compressor, compress_matrix_rows
    matrix=torch.tensor([[1.0,0.0,-1.0,0.3],[0.0,0.0,0.0,0.0]],dtype=torch.float64)
    for config in ({"name":"identity"},{"name":"topk","fraction":0.5},{"name":"scaled_sign"},{"name":"uniform_quantization","b":3}):
        compressor=make_compressor(config)
        individual=[compressor.compress(row) for row in matrix]
        values,bits,_=compress_matrix_rows(matrix,compressor)
        torch.testing.assert_close(values,torch.stack([v.values for v in individual]))
        assert bits == sum(v.bits for v in individual)
