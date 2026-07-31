"""广义 JSD 散度的数学性质测试。Run: uv run pytest tests/test_distill.py -v"""
import torch

from src.distill import forward_kl, generalized_jsd


def make_logits(seed=0, b=2, seq=5, v=50):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, seq, v, generator=g)


def test_identical_distributions_give_zero():
    x = make_logits()
    mask = torch.ones(x.shape[:2])
    assert generalized_jsd(x, x.clone(), mask=mask).item() < 1e-6
    assert forward_kl(x, x.clone(), mask=mask).item() < 1e-6


def test_jsd_nonnegative():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    assert generalized_jsd(s, t, mask=mask).item() >= -1e-9


def test_jsd_symmetric_at_beta_half():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    a = generalized_jsd(s, t, beta=0.5, mask=mask).item()
    b = generalized_jsd(t, s, beta=0.5, mask=mask).item()
    assert abs(a - b) < 1e-6


def test_higher_temperature_softens_raw_divergence():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    raw1 = generalized_jsd(s, t, temperature=1.0, mask=mask, scale_t2=False).item()
    raw4 = generalized_jsd(s, t, temperature=4.0, mask=mask, scale_t2=False).item()
    assert raw4 < raw1


def test_mask_excludes_positions():
    s, t = make_logits(1, seq=6), make_logits(2, seq=6)
    mask = torch.ones(2, 6)
    mask[:, -1] = 0
    s2 = s.clone()
    s2[:, -1] += 100.0  # 只改被 mask 的位置，结果不应变化
    assert abs(generalized_jsd(s, t, mask=mask).item()
               - generalized_jsd(s2, t, mask=mask).item()) < 1e-5


def test_forward_kl_per_example_shape():
    s, t = make_logits(1), make_logits(2)
    mask = torch.ones(s.shape[:2])
    out = forward_kl(s, t, mask=mask, per_example=True)
    assert out.shape == (s.shape[0],)
