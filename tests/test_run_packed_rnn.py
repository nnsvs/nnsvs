import pytest
import torch
from nnsvs import util
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LENGTHS = [[8, 6, 3, 1], [5, 7, 2, 7], [8, 8, 8, 8]]


def _packed(lstm, x, lengths, total_length):
    sequence = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
    out, _ = pad_packed_sequence(
        lstm(sequence)[0], batch_first=True, total_length=total_length
    )
    return out


def _check(func, lstm, x, lengths, atol=1e-5):
    ref = _packed(lstm, x, lengths, 10)
    out = func(lstm, x, lengths, total_length=10)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=atol)

    # Gradients w.r.t. the weights and the input
    inputs = list(lstm.parameters()) + [x]
    w = torch.randn_like(ref)
    grads_ref = torch.autograd.grad((ref * w).sum(), inputs)
    grads = torch.autograd.grad((out * w).sum(), inputs)
    for g, g_ref in zip(grads, grads_ref):
        assert torch.allclose(g, g_ref, atol=10 * atol)


@pytest.mark.parametrize("lengths", LENGTHS)
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_run_unpacked_lstm(lengths, num_layers, bidirectional, bias):
    torch.manual_seed(0)
    lstm = nn.LSTM(
        5, 6, num_layers, bias=bias, batch_first=True, bidirectional=bidirectional
    )
    x = torch.randn(4, 8, 5, requires_grad=True)
    _check(util.run_unpacked_lstm, lstm, x, lengths)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("lengths", LENGTHS)
def test_run_packed_rnn_unpacked_cuda(monkeypatch, lengths):
    monkeypatch.setattr(util, "UNPACKED_RNN", True)
    torch.manual_seed(0)
    lstm = nn.LSTM(5, 6, 2, batch_first=True, bidirectional=True).cuda()
    x = torch.randn(4, 8, 5, device="cuda", requires_grad=True)
    # NOTE: on CUDA, the packed LSTM also differs from the CPU one by about 3e-5
    _check(util.run_packed_rnn, lstm, x, lengths, atol=1e-4)


@pytest.mark.parametrize("rnn_type", [nn.LSTM, nn.GRU])
def test_run_packed_rnn(rnn_type):
    torch.manual_seed(0)
    rnn = rnn_type(5, 6, 2, batch_first=True, bidirectional=True)
    x = torch.randn(4, 8, 5)
    for lengths in [LENGTHS[0], torch.tensor(LENGTHS[0])]:
        out = util.run_packed_rnn(rnn, x, lengths, total_length=10)
        assert torch.equal(out, _packed(rnn, x, lengths, 10))
