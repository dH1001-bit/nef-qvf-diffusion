"""Closed-form noising of a Born density, in numpy, for using the network as the ground truth of a
diffusion model.

The network gives, for every condition x, a Born density in the reference frame z = (y - mu)/sigma

    p(y | x) = N(z) |h(z)|^2 / (sigma ||c||^2),     h(z) = sum_{n<=J} c_n phi_n(z),

phi_n = He_n / sqrt(n!) orthonormal under N(0, 1).  |h|^2 is a polynomial of degree 2J, so

    p(y | x) = N(z) / sigma * sum_{k<=2J} a_k phi_k(z),   a_k = sum_{mn} conj(c_m) c_n Lambda[m, n, k] / ||c||^2,

with the Hermite linearisation Lambda (a_0 = 1).  Under the Ornstein-Uhlenbeck process with the
condition's own reference as stationary law,

    dy = -(y - mu(x)) dt + sqrt(2) sigma(x) dW,
    y_t | y_0  ~  N(mu + e^{-t} (y_0 - mu), sigma^2 (1 - e^{-2t})),

phi_k is an eigenfunction with eigenvalue -k (Mehler), so the noised density at time t is

    p_t(y | x) = N(z) / sigma * sum_k a_k e^{-k t} phi_k(z),

exact, positive, and with an exact score d/dy ln p_t.  This is the repository's reference flow
(z -> e^{-t} z) for the normal family; the network supplies (mu, sigma, c) per condition.

Tail components (networks with n_tail > 0): p = w_0 p_Born + sum_j w_j N(y; m_j, s_j).  Under the
same OU process a Gaussian stays Gaussian,

    N(m, s^2)  ->  N(mu + e^{-t} (m - mu),  e^{-2t} s^2 + sigma^2 (1 - e^{-2t})),

so density, CDF and score of the mixture stay closed form at every t.  The functions below take
them as ``tails=(w_0, w, m, s)``: w_0 like mu (rows or scalar), w, m, s with a last axis n_tail
((rows, n_tail) for rows; (n_tail,) for one condition).  tails=None: the Born density alone.
"""
from __future__ import annotations

from functools import lru_cache
from math import lgamma

import numpy as np

LOG2PI = np.log(2 * np.pi)


def hermite(z, K):
    """phi_0 ... phi_K at z (last axis), by the stable recurrence."""
    z = np.asarray(z, float)
    out = np.empty(z.shape + (K + 1,))
    out[..., 0] = 1.0
    if K >= 1:
        out[..., 1] = z
    for n in range(1, K):
        out[..., n + 1] = (z * out[..., n] - np.sqrt(n) * out[..., n - 1]) / np.sqrt(n + 1)
    return out


@lru_cache(maxsize=None)
def linearisation(J):
    """Lambda[m, n, k] = E[phi_m phi_n phi_k] under N(0, 1), m, n <= J, k <= 2J:
    He_m He_n = sum_j C(m,j) C(n,j) j! He_{m+n-2j}."""
    L = np.zeros((J + 1, J + 1, 2 * J + 1))
    for m in range(J + 1):
        for n in range(J + 1):
            for j in range(min(m, n) + 1):
                k = m + n - 2 * j
                # C(m,j) C(n,j) j! sqrt(k!) / sqrt(m! n!), in logs
                L[m, n, k] = np.exp(lgamma(m + 1) + lgamma(n + 1) - lgamma(j + 1) - lgamma(m - j + 1)
                                    - lgamma(n - j + 1) + 0.5 * (lgamma(k + 1) - lgamma(m + 1) - lgamma(n + 1)))
    L.flags.writeable = False                        # cached: shared, read only
    return L


def density_coefficients(c):
    """c (..., J+1) complex -> a (..., 2J+1) real, a_0 = 1."""
    c = np.asarray(c, complex)
    J = c.shape[-1] - 1
    L = linearisation(J)
    a = np.einsum("...m,...n,mnk->...k", np.conj(c), c, L).real
    return a / np.sum(np.abs(c) ** 2, -1, keepdims=True)


def _coeffs_for(z, c, t):
    """a_k e^{-kt} shaped to multiply hermite(z): c (rows, J+1) with z (rows,) or (rows, m), or
    c (J+1,) / (1, J+1) with any z."""
    a = density_coefficients(np.atleast_2d(c))
    a = a * np.exp(-t * np.arange(a.shape[-1]))
    if z.ndim >= 2:
        a = a.reshape((a.shape[0],) + (1,) * (z.ndim - 1) + (a.shape[-1],))
    elif len(a) == 1:
        a = a[0]
    return a


def _tails_at(y, mu, sigma, tails, t):
    """The tail Gaussians at diffusion time t, shaped against y: (w_0, w, m_t, s_t, u) with w, m_t,
    s_t, u = (y - m_t)/s_t on a last axis n_tail."""
    w0, w, m, s = (np.asarray(v, float) for v in tails)
    y = np.asarray(y, float)
    if w.ndim == 2 and y.ndim == 2:                  # rows x grid
        w0, w, m, s = w0[:, None], w[:, None, :], m[:, None, :], s[:, None, :]
    mu_ = np.expand_dims(np.asarray(mu, float), -1)
    sg_ = np.expand_dims(np.asarray(sigma, float), -1)
    e = np.exp(-t)
    mt = mu_ + e * (m - mu_)
    st = np.sqrt(e * e * s * s + sg_ * sg_ * (1 - e * e))
    return w0, w, mt, st, (y[..., None] - mt) / st


def noised_pdf(y, mu, sigma, c, t, tails=None):
    """p_t(y | x).  Rows: y (rows,) or (rows, m), mu and sigma broadcast to y, c (rows, J+1);
    or one condition: c (J+1,), any y.  t >= 0 scalar; t = 0 is the network's density.
    tails: see the module docstring."""
    z = (np.asarray(y, float) - mu) / sigma
    a = _coeffs_for(z, c, t)
    s = np.sum(hermite(z, a.shape[-1] - 1) * a, -1)
    p = np.exp(-0.5 * z * z - 0.5 * LOG2PI) / sigma * s
    if tails is None:
        return p
    w0, w, mt, st, u = _tails_at(y, mu, sigma, tails, t)
    return w0 * p + np.sum(w * np.exp(-0.5 * u * u - 0.5 * LOG2PI) / st, -1)


def noised_logpdf(y, mu, sigma, c, t, tails=None):
    """ln p_t(y | x), in log space (no underflow far in the tails); shapes as noised_pdf."""
    z = (np.asarray(y, float) - mu) / sigma
    a = _coeffs_for(z, c, t)
    s = np.sum(hermite(z, a.shape[-1] - 1) * a, -1)
    lp = -0.5 * z * z - 0.5 * LOG2PI - np.log(sigma) + np.log(np.maximum(s, 1e-300))
    if tails is None:
        return lp
    return _mix_log(lp, tails, y, mu, sigma, t)[0]


def _mix_log(lp, tails, y, mu, sigma, t):
    """ln of the mixture from the Born ln p and the tails, and the components' ln terms (last axis:
    Born, tails) for responsibilities."""
    w0, w, mt, st, u = _tails_at(y, mu, sigma, tails, t)
    with np.errstate(divide="ignore"):
        L = np.concatenate([(np.log(w0) + lp)[..., None],
                            np.log(w) - 0.5 * u * u - np.log(st) - 0.5 * LOG2PI], -1)
    mx = L.max(-1, keepdims=True)
    tot = (mx + np.log(np.exp(L - mx).sum(-1, keepdims=True)))[..., 0]
    return tot, L, u, st


_GLX, _GLW = np.polynomial.legendre.leggauss(64)


def log_tail(zb, c, side, length=25.0):
    """ln P(z < zb) (side -1) or ln P(z >= zb) (side +1) of the Born density N(z)|h(z)|^2/||c||^2
    per row (zb (rows,), c (rows, J+1)); Gauss-Legendre over ``length`` units beyond the boundary,
    in log space.  The same rule as the network's censoring (jernn.model)."""
    zb = np.asarray(zb, float)
    lo = zb - length if side < 0 else zb
    z = lo[:, None] + (_GLX[None, :] + 1) * (length / 2)
    lq = noised_logpdf(z, 0.0, 1.0, c, 0.0) + np.log(_GLW * length / 2)[None, :]
    m = lq.max(1, keepdims=True)
    return (m + np.log(np.exp(lq - m).sum(1, keepdims=True)))[:, 0]


def log_outside(b, mu, sigma, c, side, tails=None):
    """ln P(y < b) (side -1) or ln P(y >= b) (side +1) per row at t = 0, as the network's censoring:
    the Born part by log_tail, the tail Gaussians in closed form.  b scalar or (rows,), mu, sigma
    (rows,), c (rows, J+1), tails per row as (w_0 (rows,), w, m, s (rows, n_tail)) or None."""
    lq = log_tail((b - np.asarray(mu, float)) / sigma, c, side)
    if tails is None:
        return lq
    w0, w, m, s = (np.asarray(v, float) for v in tails)
    u = -side * (np.asarray(b, float)[..., None] - m) / s if np.ndim(b) else -side * (b - m) / s
    with np.errstate(divide="ignore"):
        L = np.concatenate([(np.log(w0) + lq)[:, None], np.log(w) + np.log(np.maximum(_ndtr(u), 1e-300))], 1)
    mx = L.max(1, keepdims=True)
    return (mx + np.log(np.exp(L - mx).sum(1, keepdims=True)))[:, 0]


try:
    from scipy.special import ndtr as _ndtr
except ImportError:                                  # pragma: no cover
    from math import erfc as _erfc
    _ndtr = np.vectorize(lambda x: 0.5 * _erfc(-x / np.sqrt(2.0)))


def noised_cdf(y, mu, sigma, c, t, tails=None):
    """P(Y_t <= y | x) in closed form; shapes as noised_pdf (tails: + sum_j w_j Phi(u_j)).

    With p_t = N(z)/sigma sum_k a_k e^{-kt} phi_k(z) and int_{-inf}^z N(u) phi_k(u) du =
    -N(z) phi_{k-1}(z)/sqrt(k) (k >= 1; from (N He_{k-1})' = -N He_k):

        F_t(y) = Phi(z) - N(z) sum_{k>=1} a_k e^{-kt} phi_{k-1}(z) / sqrt(k),   a_0 = 1."""
    z = (np.asarray(y, float) - mu) / sigma
    F = cdf_from_a(z, _coeffs_for(z, c, t))
    if tails is None:
        return F
    w0, w, mt, st, u = _tails_at(y, mu, sigma, tails, t)
    return w0 * F + np.sum(w * _ndtr(u), -1)


def cdf_from_a(z, a):
    """The same in the reference frame, from density coefficients a (already shaped to z, as
    _coeffs_for returns them; e.g. a[:, None, :] for z (rows, m)): for repeated evaluations of
    the same rows (bisection) without recomputing a."""
    K = a.shape[-1] - 1
    P = hermite(z, K - 1)
    s = np.sum(P * (a[..., 1:] / np.sqrt(np.arange(1, K + 1))), -1)
    return _ndtr(z) - np.exp(-0.5 * z * z - 0.5 * LOG2PI) * s


def pdf_from_a(z, a):
    """N(z) sum_k a_k phi_k(z): the density in z (divide by sigma for y)."""
    return np.exp(-0.5 * z * z - 0.5 * LOG2PI) * np.sum(hermite(z, a.shape[-1] - 1) * a, -1)


def noised_score(y, mu, sigma, c, t, tails=None):
    """d/dy ln p_t(y | x), exact (phi_k' = sqrt(k) phi_{k-1}); shapes as noised_pdf.  With tails:
    the components' scores weighted by their responsibilities."""
    z = (np.asarray(y, float) - mu) / sigma
    a = _coeffs_for(z, c, t)
    K = a.shape[-1] - 1
    P = hermite(z, K)
    s = np.sum(P * a, -1)
    ds = np.sum(P[..., :-1] * a[..., 1:] * np.sqrt(np.arange(1, K + 1)), -1)
    sb = (ds / s - z) / sigma
    if tails is None:
        return sb
    lp = -0.5 * z * z - 0.5 * LOG2PI - np.log(sigma) + np.log(np.maximum(s, 1e-300))
    tot, L, u, st = _mix_log(lp, tails, y, mu, sigma, t)
    r = np.exp(L - tot[..., None])
    return r[..., 0] * sb + np.sum(r[..., 1:] * (-u / st), -1)


def forward_sample(y0, mu, sigma, t, rng=None):
    """One exact draw of y_t | y_0 (the noising step of the diffusion)."""
    rng = np.random.default_rng(rng)
    e = np.exp(-t)
    return mu + e * (np.asarray(y0) - mu) + sigma * np.sqrt(1 - e * e) * rng.standard_normal(np.shape(y0))
