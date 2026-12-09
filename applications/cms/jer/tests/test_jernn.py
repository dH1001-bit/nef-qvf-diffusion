"""Tests of jernn.  The numpy parts always run; the network parts need torch (skipped without)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jernn import data as jd                                    # noqa: E402
from jernn.diffusion import (density_coefficients, forward_sample, hermite, linearisation,  # noqa: E402
                             noised_pdf, noised_score)
from jernn.features import Cut, Feature                         # noqa: E402

RNG = np.random.default_rng(7)
C = np.array([1.0, 0.3 - 0.2j, -0.15 + 0.1j, 0.05j, 0.02])      # an asymmetric amplitude, J = 4


# ------------------------------------------------------------------ diffusion (closed form)
def test_linearisation_matches_quadrature():
    J = 4
    z, wq = np.polynomial.hermite_e.hermegauss(40)
    wq = wq / np.sqrt(2 * np.pi)
    P = hermite(z, 2 * J)
    ref = np.einsum("q,qm,qn,qk->mnk", wq, P[:, :J + 1], P[:, :J + 1], P)
    assert np.allclose(linearisation(J), ref, atol=1e-10)


def test_density_coefficients_reproduce_born_density():
    z = np.linspace(-6, 6, 301)
    h = hermite(z, len(C) - 1) @ C
    born = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) * np.abs(h) ** 2 / np.sum(np.abs(C) ** 2)
    assert np.allclose(noised_pdf(z, 0.0, 1.0, C, 0.0), born, atol=1e-12)
    assert np.isclose(density_coefficients(C[None])[0, 0], 1.0)


@pytest.mark.parametrize("t", [0.0, 0.1, 0.7, 3.0])
def test_noised_density_is_normalised_and_positive(t):
    y = np.linspace(-1.0, 3.0, 4001)
    p = noised_pdf(y, 1.0, 0.1, C, t)
    assert np.all(p > -1e-12)
    assert np.isclose(np.trapezoid(p, y), 1.0, atol=1e-6)


def test_noised_density_matches_forward_samples():
    mu, sig, t = 1.0, 0.1, 0.4
    # draw y0 from the Born density by inverse CDF, then noise forward exactly
    yg = np.linspace(mu - 10 * sig, mu + 10 * sig, 20001)
    F = np.cumsum(noised_pdf(yg, mu, sig, C, 0.0)); F /= F[-1]
    y0 = np.interp(RNG.random(400000), F, yg)
    yt = forward_sample(y0, mu, sig, t, RNG)
    h, e = np.histogram(yt, 60, range=(mu - 4 * sig, mu + 4 * sig))
    pt = noised_pdf(0.5 * (e[1:] + e[:-1]), mu, sig, C, t) * np.diff(e) * len(yt)
    pull = (h - pt) / np.sqrt(np.maximum(pt, 1))
    assert np.mean(pull ** 2) < 2.0


def test_noised_density_tends_to_reference_gaussian():
    y = np.linspace(0.5, 1.5, 11)
    g = np.exp(-0.5 * ((y - 1) / 0.1) ** 2) / (0.1 * np.sqrt(2 * np.pi))
    assert np.allclose(noised_pdf(y, 1.0, 0.1, C, 30.0), g, rtol=1e-8)


def test_mean_relaxes_exponentially():
    y = np.linspace(-1, 3, 8001)
    m0 = np.trapezoid(y * noised_pdf(y, 1.0, 0.1, C, 0.0), y)
    for t in (0.2, 1.0):
        mt = np.trapezoid(y * noised_pdf(y, 1.0, 0.1, C, t), y)
        assert np.isclose(mt - 1.0, np.exp(-t) * (m0 - 1.0), atol=1e-7)


def test_score_is_derivative_of_log_density():
    y = np.linspace(0.8, 1.2, 41)
    h = 1e-6
    for t in (0.0, 0.3):
        num = (np.log(noised_pdf(y + h, 1, 0.1, C, t)) - np.log(noised_pdf(y - h, 1, 0.1, C, t))) / (2 * h)
        assert np.allclose(noised_score(y, 1, 0.1, C, t), num, rtol=1e-5, atol=1e-3)


def test_logpdf_and_tails():
    from jernn.diffusion import log_tail, noised_logpdf
    y = np.linspace(0.7, 1.3, 61)
    assert np.allclose(noised_logpdf(y, 1, 0.1, C, 0.2), np.log(noised_pdf(y, 1, 0.1, C, 0.2)))
    assert np.isfinite(noised_logpdf(np.array([0.0]), 1, 0.01, C, 0.0)).all()        # z = -100: no underflow
    c = np.stack([C, C[::-1]])
    lo, hi = np.array([-0.8, -1.5]), np.array([1.1, 0.4])
    yg = np.linspace(0, 1, 20001)
    for i in range(2):
        z = lo[i] + (hi[i] - lo[i]) * yg
        p_in = np.trapezoid(noised_pdf(z, 0, 1, c[i], 0.0), z)
        tot = p_in + np.exp(log_tail(lo[i:i + 1], c[i:i + 1], -1)) + np.exp(log_tail(hi[i:i + 1], c[i:i + 1], +1))
        assert np.isclose(tot[0], 1.0, atol=1e-8)


@pytest.mark.parametrize("t", [0.0, 0.4])
def test_closed_form_cdf(t):
    from jernn.diffusion import noised_cdf
    y = np.linspace(0.0, 2.0, 40001)
    p = noised_pdf(y, 1.0, 0.1, C, t)
    num = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(y))])
    F = noised_cdf(y, 1.0, 0.1, C, t)
    assert np.allclose(F, num + F[0], atol=1e-9)
    assert abs(F[0]) < 1e-12 and abs(F[-1] - 1) < 1e-12           # 10 sigma: the full mass
    c = np.stack([C, C[::-1]])                                     # rows x (rows, m) grid shapes
    Fg = noised_cdf(np.array([[0.9, 1.0, 1.1]] * 2), np.ones((2, 1)), np.full((2, 1), 0.1), c, t)
    assert Fg.shape == (2, 3) and np.isclose(Fg[0, 1], noised_cdf(1.0, 1.0, 0.1, C, t))


def test_rows_shapes():
    c = np.stack([C, C * 1j, C[::-1]])
    p_rows = noised_pdf(np.array([1.0, 1.1, 0.9]), np.ones(3), np.full(3, 0.1), c, 0.2)
    p_grid = noised_pdf(np.linspace(0.5, 1.5, 7)[None, :], np.ones((3, 1)), np.full((3, 1), 0.1), c, 0.2)
    assert p_rows.shape == (3,) and p_grid.shape == (3, 7)
    assert np.isclose(p_grid[0, 3], noised_pdf(1.0, 1.0, 0.1, C, 0.2))


# ------------------------------------------------------------------ features, data
def _write(tmp_path, name, weights=True, n=2000):
    pt = np.exp(RNG.uniform(np.log(30), np.log(3000), n))
    cols = dict(genpt=pt.astype(np.float32), recpt=(pt * RNG.normal(1, 0.1, n)).astype(np.float32),
                receta=RNG.uniform(-4, 4, n).astype(np.float32), dR=RNG.uniform(0, 0.6, n).astype(np.float32),
                rho=RNG.uniform(0, 40, n).astype(np.float32))
    if weights:
        cols["weight"] = RNG.lognormal(0, 1, n)
    p = tmp_path / name
    np.savez(p, **cols)
    return str(p)


def test_features_and_cuts(tmp_path):
    f = _write(tmp_path, "a.npz")
    D = jd.read([f], Feature("response"), [Feature("genpt:log"), Feature("receta:abs"), Feature("rho")],
                [Cut("dr<0.4"), Cut("genpt>=97"), Cut("abs(receta)<2.5")], verbose=False)
    with np.load(f) as z:
        m = (z["dR"] < 0.4) & (z["genpt"] >= 97) & (np.abs(z["receta"]) < 2.5)
        assert len(D["y"]) == m.sum()
        assert np.allclose(D["y"], (z["recpt"] / z["genpt"])[m], rtol=1e-6)
        assert np.allclose(D["X"][:, 0], np.log(z["genpt"][m]), rtol=1e-6)
        assert np.allclose(D["X"][:, 1], np.abs(z["receta"][m]))
        assert np.allclose(D["w"], z["weight"][m])
    assert D["meta"]["weight"] == "weight"
    with pytest.raises(KeyError):
        jd.read([f], Feature("response"), [Feature("nVtx")], verbose=False)


def test_unit_weights_without_weight_column(tmp_path):
    f = _write(tmp_path, "data.npz", weights=False)
    D = jd.read([f], Feature("response"), [Feature("genpt:log")], weight="weight", verbose=False)
    assert np.all(D["w"] == 1) and D["meta"]["weight"] == "unit"
    D2 = jd.read([_write(tmp_path, "b.npz")], Feature("response"), [Feature("genpt:log")], weight="none", verbose=False)
    assert np.all(D2["w"] == 1)


def test_mixing_weighted_and_unweighted_is_refused(tmp_path):
    with pytest.raises(ValueError):
        jd.read([_write(tmp_path, "w.npz"), _write(tmp_path, "u.npz", weights=False)], Feature("response"),
                [Feature("genpt:log")], verbose=False)


def test_inputs_unchanged(tmp_path):
    f = _write(tmp_path, "c.npz")
    before = open(f, "rb").read()
    jd.read([f], Feature("response"), [Feature("genpt:log")], fraction=0.5, verbose=False)
    assert open(f, "rb").read() == before


def test_balance():
    x = RNG.uniform(0, 1, 50000)
    w = np.where(x < 0.5, 10.0, 1.0) * RNG.lognormal(0, 0.3, len(x))
    ref = np.arange(len(x))
    g = jd.balance(x, w, ref, nbins=10, power=0.0)              # equal totals per (quantile) bin
    edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    tot = np.bincount(b, g * w)
    assert np.allclose(tot / tot.mean(), 1, atol=1e-6)
    assert np.isclose((g * w).sum(), w.sum())
    g1 = jd.balance(x, np.ones_like(x), ref, nbins=10, power=1.0)  # unit weights, alpha 1: no change
    assert np.allclose(g1, 1)


# ------------------------------------------------------------------ network (torch)
def test_network_density_normalised_and_censoring():
    torch = pytest.importorskip("torch")
    from jernn.model import BornNet
    torch.manual_seed(0)
    m = BornNet(2, J=4, width=16, depth=2, y_loc=1.0, y_scale=0.1, y_range=(0.7, 1.3))
    with torch.no_grad():
        m.head.weight.normal_(0, 0.3)                           # a non-trivial shape
    X = torch.tensor([[5.0, 0.3], [7.0, 2.0]])
    yg = torch.linspace(0.0, 2.0, 20001)
    for i in range(2):
        xi = X[i:i + 1].repeat(len(yg), 1)
        mu, sig, cre, cim, _ = m(xi)
        lnorm = torch.log((cre ** 2 + cim ** 2).sum(-1))
        z = (yg - mu) / sig
        lp = m._log_shape(z, cre, cim, lnorm) - torch.log(sig)
        p = torch.exp(lp).double()
        inside = (yg >= 0.7) & (yg < 1.3)
        p_in = torch.trapezoid(p[inside], yg[inside].double())
        lpc, _ = m.log_prob(torch.tensor([0.1, 1.9]), X[i:i + 1].repeat(2, 1))
        total = p_in + torch.exp(lpc.double()).sum()
        assert abs(float(total) - 1.0) < 2e-3


def test_log_shape_overflow_safe():
    """The scaled Hermite form equals the direct one where both are finite, and stays finite (with
    finite gradients) far beyond the float32 overflow of |h|^2 ~ z^16 (|z| >~ 500)."""
    torch = pytest.importorskip("torch")
    from jernn.model import BornNet, hermite, hermite_scaled
    torch.manual_seed(1)
    J = 8
    z = torch.linspace(-30, 30, 601, dtype=torch.float64)
    Psi, lns = hermite_scaled(z, J)
    assert torch.allclose(Psi * torch.exp(J * lns)[:, None], hermite(z, J), rtol=1e-10, atol=1e-12)
    m = BornNet(2, J=J, width=16, depth=2)
    cre = torch.randn(1, J + 1).repeat(5, 1).requires_grad_()
    cim = torch.randn(1, J + 1).repeat(5, 1)
    lnorm = torch.log((cre ** 2 + cim ** 2).sum(-1))
    zz = torch.tensor([0.3, -40.0, 1e3, -1e4, 1e5])
    lp = m._log_shape(zz, cre, cim, lnorm)
    assert torch.isfinite(lp).all()
    lp.sum().backward()
    assert torch.isfinite(cre.grad).all()
    # moderate z: float64 reference from the direct form
    zr = torch.tensor([0.3, -40.0], dtype=torch.float64)
    c64 = (cre[:2].detach().double(), cim[:2].double())
    h = hermite(zr, J)
    ref = -0.5 * zr ** 2 - 0.5 * np.log(2 * np.pi) + torch.log((h * c64[0]).sum(-1) ** 2 + (h * c64[1]).sum(-1) ** 2) \
        - torch.log((c64[0] ** 2 + c64[1] ** 2).sum(-1))
    assert torch.allclose(lp[:2].double(), ref, rtol=1e-5)


def test_mono_penalty_network():
    """Tail monotonicity penalty of the network: zero for the initial Gaussian, equal to the sum of
    squared rises of ln p computed independently (numpy, jernn.diffusion), gradients reach the net."""
    torch = pytest.importorskip("torch")
    from jernn.diffusion import noised_logpdf
    from jernn.model import BornNet, mono_penalty
    torch.manual_seed(3)
    J, n, npts, core = 6, 5, 40, 2.0
    m = BornNet(2, J=J, width=16, depth=2, y_loc=1.0, y_scale=0.1, y_range=(0.0, 2.0)).double()
    X = torch.randn(n, 2, dtype=torch.float64)
    cen = torch.full((n,), 1.0, dtype=torch.float64)
    wid = torch.full((n,), 0.08, dtype=torch.float64)
    with torch.no_grad():
        m.head.weight.zero_()                               # exactly the initial Gaussian
    assert float(mono_penalty(m, X, cen, wid, core, npts)) == 0.0
    with torch.no_grad():
        m.head.weight.normal_(0.0, 0.5)                     # a wiggly density
    pen = mono_penalty(m, X, cen, wid, core, npts)
    assert float(pen) > 0
    pen.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert m.head.weight.grad.abs().sum() > 0
    # numpy reference
    with torch.no_grad():
        mu, sig, cre, cim = (t.numpy() for t in m(X)[:4])
    c = cre + 1j * cim
    t = np.linspace(0, 1, npts + 1)
    ref = 0.0
    for i in range(n):
        for a_, b_, s in ((1.0 + core * 0.08, 2.0, 1.0), (0.0, 1.0 - core * 0.08, -1.0)):
            yg = a_ + (b_ - a_) * t
            lp = noised_logpdf(yg, mu[i], sig[i], c[i], 0.0)
            ref += 0.08 / ((b_ - a_) / npts) * np.sum(np.maximum(s * np.diff(lp), 0) ** 2)
    assert np.isclose(float(pen), ref / n, rtol=1e-6)


def test_tail_reference_cells():
    """per-cell median and sigma_68 of y, and draws uniform over the cells."""
    rng = np.random.default_rng(0)
    n = 40000
    X = np.c_[rng.uniform(0, 1, n), rng.uniform(0, 1, n)].astype(np.float32)
    y = 1.0 + 0.5 * X[:, 0] + (0.05 + 0.1 * X[:, 1]) * rng.standard_normal(n)
    ref = np.arange(n // 2)
    c, w, cell = jd.tail_reference(X, y, np.ones(n), ref, nbins=4, min_rows=100)
    sel = (cell == cell[0])
    yy = y[sel & (np.arange(n) < n // 2)]
    assert np.isclose(c[0], np.median(yy), atol=0.01)
    assert np.isclose(w[0], 0.5 * np.subtract(*np.quantile(yy, [0.84, 0.16])), rtol=0.05)
    p = jd.cell_prob(cell, ref)
    assert p[n // 2:].sum() == 0 and np.isclose(p.sum(), 1)
    per_cell = np.bincount(cell[ref], p[ref])
    assert np.allclose(per_cell[per_cell > 0], 1.0 / np.sum(per_cell > 0))


# ------------------------------------------------------------------ tail components (Born + wide Gaussians)
TAILS = (0.993, np.array([0.004, 0.003]), np.array([0.98, 0.85]), np.array([0.3, 0.15]))   # w_0, w, m, s


@pytest.mark.parametrize("t", [0.0, 0.3, 2.0])
def test_tail_mixture_density_cdf_score(t):
    from jernn.diffusion import noised_cdf, noised_logpdf
    y = np.linspace(-3.0, 5.0, 160001)
    p = noised_pdf(y, 1.0, 0.1, C, t, tails=TAILS)
    assert p.min() > 0 and np.isclose(np.trapezoid(p, y), 1.0, atol=1e-6)
    F = noised_cdf(y, 1.0, 0.1, C, t, tails=TAILS)
    Fn = np.concatenate([[0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(y))])
    assert np.allclose(F, Fn, atol=1e-6)
    assert np.allclose(noised_logpdf(y, 1.0, 0.1, C, t, tails=TAILS), np.log(p))
    ys = np.linspace(0.3, 1.8, 41)
    h = 1e-6
    num = (np.log(noised_pdf(ys + h, 1, 0.1, C, t, tails=TAILS)) -
           np.log(noised_pdf(ys - h, 1, 0.1, C, t, tails=TAILS))) / (2 * h)
    assert np.allclose(noised_score(ys, 1, 0.1, C, t, tails=TAILS), num, rtol=1e-5, atol=1e-3)


def test_tail_mixture_matches_forward_samples():
    """The tail Gaussians follow the OU noising exactly: samples of the mixture, noised forward."""
    rng = np.random.default_rng(5)
    mu, sig, t, n = 1.0, 0.1, 0.5, 400000
    yg = np.linspace(-1.0, 3.0, 40001)
    F = np.cumsum(noised_pdf(yg, mu, sig, C, 0.0)); F /= F[-1]
    k = rng.choice(3, n, p=[TAILS[0], *TAILS[1]])
    y0 = np.interp(rng.random(n), F, yg)
    for j in range(2):
        y0[k == j + 1] = TAILS[2][j] + TAILS[3][j] * rng.standard_normal((k == j + 1).sum())
    yt = forward_sample(y0, mu, sig, t, rng)
    e = np.linspace(0.6, 1.4, 41)
    pt = noised_pdf(0.5 * (e[1:] + e[:-1]), mu, sig, C, t, tails=TAILS) * np.diff(e) * n
    cnt = np.histogram(yt, e)[0]
    assert np.all(np.abs(cnt - pt) < 5 * np.sqrt(pt) + 5)


def test_tail_rows_shapes():
    from jernn.diffusion import noised_cdf
    c = np.stack([C, C * 1j, C.conj()])
    T3 = (np.full(3, TAILS[0]), np.tile(TAILS[1], (3, 1)), np.tile(TAILS[2], (3, 1)), np.tile(TAILS[3], (3, 1)))
    yr = np.array([1.0, 1.1, 0.9])
    p_rows = noised_pdf(yr, np.ones(3), np.full(3, 0.1), c, 0.2, tails=T3)
    yg = np.linspace(0.5, 1.5, 7)
    p_grid = noised_pdf(yg[None, :], np.ones((3, 1)), np.full((3, 1), 0.1), c, 0.2, tails=T3)
    F_grid = noised_cdf(yg[None, :], np.ones((3, 1)), np.full((3, 1), 0.1), c, 0.2, tails=T3)
    assert p_rows.shape == (3,) and p_grid.shape == (3, 7) and F_grid.shape == (3, 7)
    assert np.isclose(p_grid[0, 3], noised_pdf(1.0, 1.0, 0.1, C, 0.2, tails=TAILS))
    assert np.isclose(p_rows[2], noised_pdf(0.9, 1.0, 0.1, C.conj(), 0.2, tails=TAILS))
    assert np.isclose(F_grid[0, 3], noised_cdf(1.0, 1.0, 0.1, C, 0.2, tails=TAILS))


def _tail_net(torch, n_tail=2, y_range=(0.0, 2.0), seed=0):
    from jernn.model import BornNet
    torch.manual_seed(seed)
    m = BornNet(2, J=4, width=16, depth=2, y_loc=1.0, y_scale=0.1, y_range=y_range, n_tail=n_tail)
    with torch.no_grad():
        m.head.weight.normal_(0, 0.3)
        m.head.bias[12:] += torch.tensor([3.0, 0.5, 0.5, 2.0, -2.0, 0.0])    # visible, wide components
    return m


def test_network_tails_normalised_censoring_and_numpy():
    """Born + tail Gaussians: normalised inside + ln P(outside) = 1; equal to the numpy mixture
    (jernn.diffusion) from the Predictor's parameters; widths >= tail_min sigma."""
    torch = pytest.importorskip("torch")
    from jernn.diffusion import noised_logpdf
    from jernn.model import Predictor
    m = _tail_net(torch, y_range=(0.7, 1.3))
    X = torch.tensor([[5.0, 0.3], [7.0, 2.0]])
    yg = torch.linspace(-3.0, 5.0, 80001)
    for i in range(2):
        xi = X[i:i + 1].repeat(len(yg), 1)
        lp = m.log_density(yg, m(xi))
        inside = (yg >= 0.7) & (yg < 1.3)
        p = torch.exp(lp).double()
        assert abs(float(torch.trapezoid(p, yg.double())) - 1.0) < 2e-3
        lpc, _ = m.log_prob(torch.tensor([0.1, 1.9]), X[i:i + 1].repeat(2, 1))
        total = torch.trapezoid(p[inside], yg[inside].double()) + torch.exp(lpc.double()).sum()
        assert abs(float(total) - 1.0) < 2e-3
    P = Predictor(m, dict(target="response", conds=["genpt:log", "receta:abs"]))
    Xn = X.numpy()
    mu, sig, c = P.params(Xn)
    T = P.tails(Xn)
    assert T[1].shape == (2, 2) and np.allclose(T[0] + T[1].sum(1), 1) and np.all(T[3] >= 2 * sig[:, None] - 1e-6)
    yy = np.array([0.95, 1.2])
    ref = noised_logpdf(yy, mu, sig, c, 0.0, tails=T)
    assert np.allclose(P.log_prob(yy, Xn), ref, rtol=1e-4, atol=1e-4)


def test_network_tails_predictor_roundtrip(tmp_path):
    """save/load keeps the tail components; quantiles and PIT agree; samples follow the CDF."""
    torch = pytest.importorskip("torch")
    from jernn.model import Predictor, save
    m = _tail_net(torch)
    save(str(tmp_path / "t.pt"), m, dict(target="response", conds=["genpt:log", "receta:abs"]))
    P = Predictor.load(str(tmp_path / "t.pt"))
    assert P.model.n_tail == 2
    X = np.array([[5.0, 0.3], [7.0, 2.0], [6.0, 4.0]], np.float32)
    assert np.allclose(P.log_prob(np.array([0.9, 1.0, 1.4]), X),
                       Predictor(m, P.info).log_prob(np.array([0.9, 1.0, 1.4]), X))
    q = np.array([0.001, 0.05, 0.5, 0.95, 0.999])
    Q = P.quantiles(X, q)
    for i in range(3):
        assert np.allclose(P.pit(Q[i], np.repeat(X[i:i + 1], len(q), 0)), q, atol=2e-4)
    yg = np.linspace(-4.0, 6.0, 20001)
    assert np.allclose(np.trapezoid(P.pdf_grid(X, yg), yg, axis=1), 1.0, atol=1e-4)
    s = P.sample(np.repeat(X[:1], 50000, 0), rng=1)
    assert abs(np.mean(s < Q[0, 3]) - 0.95) < 0.005 and abs(np.mean(s < Q[0, 1]) - 0.05) < 0.005


def test_network_tails_mono_penalty():
    """The monotonicity penalty judges the whole mixture; gradients reach the tail outputs."""
    torch = pytest.importorskip("torch")
    from jernn.diffusion import noised_logpdf
    from jernn.model import Predictor, mono_penalty
    m = _tail_net(torch).double()
    X = torch.randn(4, 2, dtype=torch.float64)
    cen, wid = torch.full((4,), 1.0, dtype=torch.float64), torch.full((4,), 0.08, dtype=torch.float64)
    pen = mono_penalty(m, X, cen, wid, 2.0, 40)
    pen.backward()
    assert np.isfinite(float(pen)) and m.head.weight.grad[12:].abs().sum() > 0
    P = Predictor(m.float(), dict(target="response", conds=["genpt:log", "receta:abs"]))
    mu, sig, c = P.params(X.numpy())
    T = P.tails(X.numpy())
    t = np.linspace(0, 1, 41)
    ref = 0.0
    for i in range(4):
        Ti = tuple(v[i] for v in T)
        for a_, b_, s in ((1.16, 2.0, 1.0), (0.0, 0.84, -1.0)):
            lp = noised_logpdf(a_ + (b_ - a_) * t, mu[i], sig[i], c[i], 0.0, tails=Ti)
            ref += 0.08 / ((b_ - a_) / 40) * np.sum(np.maximum(s * np.diff(lp), 0) ** 2)
    assert np.isclose(float(pen), ref / 4, rtol=2e-3, atol=1e-6)


def test_log_outside_matches_network_censoring():
    """jernn.diffusion.log_outside (numpy, used by the comparison scripts) = the network's ln P(outside)."""
    torch = pytest.importorskip("torch")
    from jernn.diffusion import log_outside
    from jernn.model import Predictor
    m = _tail_net(torch, y_range=(0.7, 1.3))
    P = Predictor(m, dict(target="response", conds=["genpt:log", "receta:abs"]))
    X = np.array([[5.0, 0.3], [7.0, 2.0], [6.0, 4.0]], np.float32)
    mu, sig, c = P.params(X)
    T = P.tails(X)
    assert np.allclose(log_outside(0.7, mu, sig, c, -1, T), P.log_prob(np.full(3, 0.1), X), rtol=1e-4, atol=1e-4)
    assert np.allclose(log_outside(1.3, mu, sig, c, +1, T), P.log_prob(np.full(3, 1.9), X), rtol=1e-4, atol=1e-4)
    assert np.allclose(log_outside(np.full(3, 1.3), mu, sig, c, +1, T), log_outside(1.3, mu, sig, c, +1, T))
