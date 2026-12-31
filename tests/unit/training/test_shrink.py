import pytest

torch = pytest.importorskip("torch")
from training.quant4 import round4
from training.shrink import keep_units


def test_keep_units_finds_the_ones_that_matter():
    torch.manual_seed(0)
    base = torch.randn(2000, 6)
    x = torch.cat([base, base @ torch.randn(6, 10)], 1)[:, torch.randperm(16)]  # 16 units, 6 independent
    reader = torch.randn(4, 16)
    keep, refit = keep_units(x, reader, 6, drop=2)
    want, got = x @ reader.T, x[:, keep] @ refit.T
    assert len(keep) == 6 and (got - want).pow(2).mean() < 1e-3 * want.var()


def test_round4_is_stable_and_close():
    w = torch.randn(20, 70)
    r = round4(w)
    assert torch.allclose(round4(r), r, atol=1e-6)
    assert (r - w).pow(2).mean() < 0.02 * w.pow(2).mean()
    assert all(len(row[:32].unique()) <= 15 for row in r)
