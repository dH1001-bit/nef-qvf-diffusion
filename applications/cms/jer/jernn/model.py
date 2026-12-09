"""The network: conditions x -> Born density p(y | x), and loading a trained one.

    p(y | x) = N(y; mu(x), sigma(x)) |sum_{n<=J} c_n(x) phi_n(z)|^2 / ||c(x)||^2,   z = (y - mu)/sigma

The same family as the cell and global fits (response_models.BornModel), with (mu, sigma, c) now
given by a multilayer perceptron of the conditions instead of polynomials in ln pt per |eta| bin.
The density is normalised exactly for every x, so the unbinned likelihood needs no histogram, and
a new condition is one more input column.

Censoring (``y_range``): rows with y outside [lo, hi) enter with ln P(y < lo | x) or
ln P(y >= hi | x), as the tail terms of the global fit; the tails are not modelled pointwise.
These probabilities are integrated with Gauss-Legendre nodes in z over 25 units beyond the
boundary, in log space (no underflow far out).

Gauge: the overall scale and phase of c do not change p.  The scale is held near ||c|| = 1 by a
small penalty; the phase is left free.  (mu, sigma) and (c_1, c_2) can trade, as in the global fit:
single parameters are not physics, quantiles and moments are.

The network takes the RAW transformed conditions (e.g. ln pt, |eta|); the standardisation is a
buffer of the model, so a checkpoint is self-contained.

Tail components (``n_tail`` > 0): the density becomes the mixture

    p(y | x) = w_0 p_Born(y | x) + sum_{j<=n_tail} w_j N(y; m_j, s_j),
    (w_0, w_1, ...) = softmax(0, l_1, ...),  m_j = mu + sigma d_j,  s_j = sigma (tail_min + softplus(v_j)),

with (l_j, d_j, v_j) three more outputs per component.  A Gaussian times a polynomial can make a
tail heavier than Gaussian only through zeros of h near the real axis, which put secondary maxima
in the tails; wide Gaussians carry the tails instead, and h stays smooth (cell fits:
scripts/fit_tail_mixture_cells.py).  Every Gaussian stays Gaussian under the OU noising of
jernn.diffusion, so the mixture keeps the closed-form density, CDF and score at every diffusion
time.  ``forward`` returns (mu, sigma, Re c, Im c, tails) with tails = (ln w (rows, n_tail+1),
m (rows, n_tail), s (rows, n_tail)), or None without tail components.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

LOG2PI = math.log(2 * math.pi)
TAIL_NODES, TAIL_LEN = 64, 25.0
# initial tail components: weight exp(-6) ~ 0.25 % each, mean offset (sigma units), width (tail_min +
# softplus(v)) sigma; the first centred and about 3 sigma wide, further ones on the low side (the cell
# fits found one wide component near the peak and a narrower one in the left shoulder)
TAIL_INIT = ((-6.0, 0.0, 0.5413), (-6.0, -3.0, -1.0), (-6.0, 3.0, -1.0))


def hermite(z, J):
    """phi_0 ... phi_J (last axis), orthonormal under N(0, 1)."""
    out = [torch.ones_like(z)]
    if J >= 1:
        out.append(z)
    for n in range(1, J):
        out.append((z * out[n] - math.sqrt(n) * out[n - 1]) / math.sqrt(n + 1))
    return torch.stack(out, -1)


def hermite_scaled(z, J):
    """(psi, ln s) with phi_n(z) = s^J psi_n(z), s = max(1, |z|), computed without ever forming
    phi_n itself, so nothing overflows in float32 for any finite z (with J = 8, |h|^2 ~ z^16
    overflows float32 for |z| >~ 500).

    Recurrence for chi_n = phi_n / s^n (all |chi_n| <= O(1)):
        chi_{n+1} = ((z/s) chi_n - sqrt(n) chi_{n-1} / s^2) / sqrt(n+1),
    then psi_n = chi_n * s^(n-J) (factors <= 1).  For |z| <= 1, s = 1 and psi = phi."""
    s = torch.clamp(z.abs(), min=1.0)
    u, v = z / s, 1.0 / (s * s)
    chi = [torch.ones_like(z)]
    if J >= 1:
        chi.append(u)
    for n in range(1, J):
        chi.append((u * chi[n] - math.sqrt(n) * v * chi[n - 1]) / math.sqrt(n + 1))
    inv = 1.0 / s
    psi = [None] * (J + 1)
    f = torch.ones_like(z)                      # s^(n-J), built from n = J downwards
    for n in range(J, -1, -1):
        psi[n] = chi[n] * f
        f = f * inv
    return torch.stack(psi, -1), torch.log(s)


class BornNet(nn.Module):
    def __init__(self, n_cond, J=8, width=128, depth=4, x_mean=None, x_std=None, y_loc=1.0, y_scale=0.1,
                 y_range=None, n_tail=0, tail_min=2.0):
        super().__init__()
        self.n_cond, self.J, self.width, self.depth = int(n_cond), int(J), int(width), int(depth)
        self.n_tail, self.tail_min = int(n_tail), float(tail_min)
        self.register_buffer("x_mean", torch.as_tensor(np.zeros(n_cond) if x_mean is None else x_mean,
                                                       dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(np.ones(n_cond) if x_std is None else x_std,
                                                      dtype=torch.float32))
        self.y_loc, self.y_scale = float(y_loc), float(y_scale)
        self.y_range = None if y_range is None else (float(y_range[0]), float(y_range[1]))
        layers, d = [], n_cond
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, 2 + 2 * (J + 1) + 3 * self.n_tail)
        with torch.no_grad():                    # start: a Gaussian at (y_loc, y_scale) for every x
            self.head.weight.normal_(0.0, 1e-3)
            self.head.bias.zero_()
            self.head.bias[2] = 1.0              # Re c_0
            self.head.bias[2 + J + 2:4 + 2 * J] = 0.01    # Im c_1..c_J: at real c the gradient in Im c vanishes
            for j in range(self.n_tail):         # tail components (TAIL_INIT; beyond three: like the first)
                b0 = 4 + 2 * J + 3 * j
                self.head.bias[b0:b0 + 3] = torch.tensor(TAIL_INIT[j] if j < len(TAIL_INIT) else TAIL_INIT[0])
        x, w = np.polynomial.legendre.leggauss(TAIL_NODES)
        self.register_buffer("gl_x", torch.as_tensor(x, dtype=torch.float32))
        self.register_buffer("gl_lw", torch.as_tensor(np.log(w * TAIL_LEN / 2), dtype=torch.float32))

    def config(self):
        return dict(n_cond=self.n_cond, J=self.J, width=self.width, depth=self.depth, y_loc=self.y_loc,
                    y_scale=self.y_scale, y_range=self.y_range, n_tail=self.n_tail, tail_min=self.tail_min)

    # --- parameters of the density
    def forward(self, X):
        o = self.head(self.body((X - self.x_mean) / self.x_std))
        J = self.J
        mu = self.y_loc + self.y_scale * o[:, 0]
        sig = self.y_scale * torch.exp(torch.clamp(o[:, 1], -8.0, 5.0))
        tails = None
        if self.n_tail:
            t = o[:, 4 + 2 * J:].reshape(-1, self.n_tail, 3)
            lw = torch.log_softmax(torch.cat([torch.zeros_like(t[:, :1, 0]), t[..., 0]], -1), -1)
            m = mu[:, None] + sig[:, None] * t[..., 1]
            s = sig[:, None] * (self.tail_min + nn.functional.softplus(t[..., 2]))
            tails = (lw, m, s)
        return mu, sig, o[:, 2:3 + J], o[:, 3 + J:4 + 2 * J], tails

    # --- log density
    def _log_shape(self, z, cre, cim, lnorm):
        """ln N(z) + ln |h(z)|^2 - ln ||c||^2, z (..., ) with c broadcast over the leading axis.
        h is evaluated in the scaled form h = s^J g (hermite_scaled): finite for every finite z."""
        Psi, lns = hermite_scaled(z, self.J)
        if z.dim() == 2:                        # (rows, nodes)
            cre, cim = cre[:, None, :], cim[:, None, :]
            lnorm = lnorm[:, None]
        gr, gi = (Psi * cre).sum(-1), (Psi * cim).sum(-1)
        return (-0.5 * z * z - 0.5 * LOG2PI + 2 * self.J * lns + torch.log(gr * gr + gi * gi + 1e-30)
                - lnorm)

    def _log_tail(self, zb, side, cre, cim, lnorm):
        """ln P(z < zb) (side -1) or ln P(z >= zb) (side +1)."""
        a = zb - TAIL_LEN if side < 0 else zb
        z = a[:, None] + (self.gl_x[None, :] + 1) * (TAIL_LEN / 2)
        return torch.logsumexp(self._log_shape(z, cre, cim, lnorm) + self.gl_lw[None, :], -1)

    def log_density(self, y, params, lnorm=None):
        """ln p(y | x), normalised, not censored: y (rows,) or (rows, m) with the rows of params."""
        mu, sig, cre, cim, tails = params
        if lnorm is None:
            lnorm = torch.log((cre * cre + cim * cim).sum(-1) + 1e-30)
        if y.dim() == 2:
            mu_, sig_ = mu[:, None], sig[:, None]
        else:
            mu_, sig_ = mu, sig
        lp = self._log_shape((y - mu_) / sig_, cre, cim, lnorm) - torch.log(sig_)
        if tails is None:
            return lp
        lw, m, s = tails
        if y.dim() == 2:
            lw, m, s = lw[:, None, :], m[:, None, :], s[:, None, :]
        u = (y[..., None] - m) / s
        lt = lw[..., 1:] - 0.5 * u * u - torch.log(s) - 0.5 * LOG2PI
        return torch.logsumexp(torch.cat([(lw[..., 0] + lp)[..., None], lt], -1), -1)

    def log_prob(self, y, X, params=None):
        """ln p(y | X) per row; censored rows (outside y_range) get ln P(outside)."""
        params = self(X) if params is None else params
        mu, sig, cre, cim, tails = params
        lnorm = torch.log((cre * cre + cim * cim).sum(-1) + 1e-30)      # floor: c = 0 gives no +inf
        lp = self.log_density(y, params, lnorm)
        if self.y_range is not None:
            lo, hi = self.y_range
            for side, m in ((-1, y < lo), (+1, y >= hi)):
                if bool(m.any()):
                    idx = torch.nonzero(m).squeeze(1)
                    b = lo if side < 0 else hi
                    zb = (b - mu[idx]) / sig[idx]
                    lq = self._log_tail(zb, side, cre[idx], cim[idx], lnorm[idx])
                    if tails is not None:              # + the Gaussians' ln P(outside), closed form
                        lw, mt, st = (t[idx] for t in tails)
                        lg = torch.special.log_ndtr(-side * (b - mt) / st)
                        lq = torch.logsumexp(torch.cat([(lw[:, 0] + lq)[:, None], lw[:, 1:] + lg], -1), -1)
                    lp = lp.index_put((idx,), lq)
        return lp, lnorm


def loss_fn(model, y, X, w, norm_penalty=1e-3, ref_penalty=0.0):
    """Weighted mean negative log-likelihood (per unit |weight|) plus the gauge penalties."""
    params = model(X)
    lp, lnorm = model.log_prob(y, X, params)
    nll = -(w * lp).sum() / w.abs().sum()
    loss = nll + norm_penalty * (lnorm * lnorm).mean()
    if ref_penalty > 0:
        cre, cim = params[2], params[3]
        c12 = (cre[:, 1:3] ** 2 + cim[:, 1:3] ** 2).sum(-1) / torch.exp(lnorm)
        loss = loss + ref_penalty * c12.mean()
    return loss, nll


def mono_penalty(model, X, center, width, core=2.0, npts=64, params=None):
    """Tail monotonicity penalty per row, averaged over the rows (the same as
    fit_response_global.py --mono-penalty):

        width * sum_g relu(+-(ln p(y_g+1) - ln p(y_g)))^2 / dy  ~  width * int relu(+-d ln p/dy)^2 dy

    on npts + 1 equally spaced points from center + core * width to the upper end of the model's
    y_range (sign +: ln p must not rise with y) and from the lower end to center - core * width
    (sign -: must not fall).  Without a y_range the tails reach 8 widths beyond the core.  Zero for
    tails that fall monotonically (plateaus allowed): only secondary maxima cost.  ln ||c||^2 and
    ln sigma are the same at both points of a pair and drop out.  center, width (rows,): the data's
    median and sigma_68 per row (jernn.data.tail_reference), constants for the gradient.  With tail
    components the full mixture density is judged."""
    params = model(X) if params is None else params
    mu, sig, cre, cim, tails = params
    lo, hi = model.y_range if model.y_range is not None else (None, None)
    t = torch.linspace(0.0, 1.0, npts + 1, device=X.device, dtype=mu.dtype)
    zero = torch.zeros_like(mu)
    total = zero
    for sgn in (1.0, -1.0):
        if sgn > 0:
            a = center + core * width
            b = torch.full_like(a, hi) if hi is not None else center + 8 * width
        else:
            b = center - core * width
            a = torch.full_like(b, lo) if lo is not None else center - 8 * width
        span = b - a
        ok = span > 2e-3 * width
        y = a[:, None] + span.clamp(min=1e-6)[:, None] * t[None, :]
        if tails is None:                      # ln ||c||^2 and ln sigma drop out of the differences
            lp = model._log_shape((y - mu[:, None]) / sig[:, None], cre, cim, zero)
        else:
            lp = model.log_density(y, params)
        d = sgn * (lp[:, 1:] - lp[:, :-1])
        dy = span.clamp(min=1e-6) / npts
        total = total + torch.where(ok, width / dy * (torch.relu(d) ** 2).sum(-1), zero)
    return total.mean()


# ------------------------------------------------------------------ checkpoints
def save(path, model, info):
    torch.save(dict(kind="jernn-born", version=1, config=model.config(), state=model.state_dict(), info=info), path)


class Predictor:
    """A trained network for evaluation, numpy in and out.

        P = Predictor.load("fig/nn/best.pt")
        mu, sigma, c = P.params(X)              # X: (n, d) raw transformed conditions, in P.conds order
        lp = P.log_prob(y, X)
        X = P.make_X(genpt=300.0, receta=0.3)   # by column name (raw values; transforms applied)
    """

    def __init__(self, model, info, device="cpu"):
        self.model, self.info, self.device = model.eval(), info, device
        from .features import Feature
        self.target = Feature(info["target"])
        self.conds = [Feature(s) for s in info["conds"]]

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        if ck.get("kind") != "jernn-born":
            raise ValueError("%s is not a jernn checkpoint" % path)
        cfg = dict(ck["config"])
        m = BornNet(**cfg)
        m.load_state_dict(ck["state"])
        return cls(m.to(device), ck["info"], device)

    def make_X(self, **raw):
        """Rows of conditions from raw column values (scalars or arrays, broadcast)."""
        cols = []
        for f in self.conds:
            if f.column not in raw:
                raise KeyError("condition %r needs %s=..." % (f.spec, f.column))
            cols.append(f(lambda n, v=raw[f.column]: np.asarray(v, float), {f.column}))
        return np.stack(np.broadcast_arrays(*cols), -1).reshape(-1, len(self.conds))

    @torch.no_grad()
    def _raw(self, X, chunk=1 << 18):
        """(mu, sigma, c normalised, tails or None) as numpy; tails = (w_Born, w, m, s), w_Born (rows,),
        the others (rows, n_tail)."""
        out = [[], [], [], [], [], [], []]
        for i in range(0, len(X), chunk):
            mu, sig, cre, cim, tl = self.model(torch.as_tensor(X[i:i + chunk], dtype=torch.float32,
                                                               device=self.device))
            c = (cre + 1j * cim).cpu().numpy().astype(complex)
            out[0].append(mu.cpu().numpy()); out[1].append(sig.cpu().numpy())
            out[2].append(c / np.linalg.norm(c, axis=1, keepdims=True))
            if tl is not None:
                w = torch.exp(tl[0]).double().cpu().numpy()
                out[3].append(w[:, 0]); out[4].append(w[:, 1:])
                out[5].append(tl[1].double().cpu().numpy()); out[6].append(tl[2].double().cpu().numpy())
        mu, sig, c = (np.concatenate(o) for o in out[:3])
        tails = tuple(np.concatenate(o) for o in out[3:]) if out[3] else None
        return mu, sig, c, tails

    def params(self, X, chunk=1 << 18):
        """(mu, sigma, c) of the Born part (c normalised); the tail components: tails(X)."""
        return self._raw(X, chunk)[:3]

    def tails(self, X, chunk=1 << 18):
        """(w_Born (rows,), w, m, s (rows, n_tail)) of the tail components, or None without."""
        return self._raw(X, chunk)[3]

    @torch.no_grad()
    def log_prob(self, y, X, chunk=1 << 18):
        out = []
        for i in range(0, len(X), chunk):
            yy = torch.as_tensor(y[i:i + chunk], dtype=torch.float32, device=self.device)
            xx = torch.as_tensor(X[i:i + chunk], dtype=torch.float32, device=self.device)
            out.append(self.model.log_prob(yy, xx)[0].cpu().numpy())
        return np.concatenate(out)

    def pdf_grid(self, X, ygrid):
        """p(y | x) for every row of X (rows) on a common y grid (columns), not censored."""
        from .diffusion import noised_pdf
        mu, sig, c, T = self._raw(X)
        return noised_pdf(ygrid[None, :], mu[:, None], sig[:, None], c, 0.0, tails=T)

    # CDF in z = (y - mu)/sigma on a common grid: (rows, nz), chunked.  With tail components the
    # grid reaches further out (wide Gaussians) and the CDF is the closed form.
    ZGRID = np.linspace(-12.0, 12.0, 1601)
    ZGRID_TAILS = np.concatenate([np.linspace(-60.0, -12.0, 241)[:-1], ZGRID, np.linspace(12.0, 60.0, 241)[1:]])

    def zgrid(self, tails=None):
        return self.ZGRID if tails is None else self.ZGRID_TAILS

    def _cdf_z(self, c, mu=None, sig=None, tails=None, chunk=256):
        """F on zgrid(tails) per row.  Without tails: the Born density integrated on ZGRID and
        normalised there (as before).  With tails (mu, sig needed): the closed-form mixture CDF."""
        from .diffusion import noised_cdf, noised_pdf
        z = self.zgrid(tails)
        F = np.empty((len(c), len(z)))
        for i in range(0, len(c), chunk):
            sl = slice(i, i + chunk)
            if tails is None:
                p = noised_pdf(z[None, :], 0.0, 1.0, c[sl], 0.0)
                Fi = np.concatenate([np.zeros((len(p), 1)), np.cumsum(0.5 * (p[:, 1:] + p[:, :-1]) * np.diff(z), 1)], 1)
                F[sl] = Fi / Fi[:, -1:]
            else:
                y = mu[sl, None] + sig[sl, None] * z[None, :]
                T = tuple(t[sl] for t in tails)
                F[sl] = noised_cdf(y, mu[sl, None], sig[sl, None], c[sl], 0.0, tails=T)
        return F

    def _invert(self, F, u, z=None):
        """per row: z with F(z) = u (linear inside the grid cell)."""
        z = self.ZGRID if z is None else z
        j = np.clip((F < u[:, None]).sum(1) - 1, 0, len(z) - 2)
        r = np.arange(len(F))
        f0, f1 = F[r, j], F[r, j + 1]
        return z[j] + (z[j + 1] - z[j]) * np.clip((u - f0) / np.maximum(f1 - f0, 1e-300), 0, 1)

    def quantiles(self, X, q):
        """(rows, len(q)) quantiles of p(y | x)."""
        mu, sig, c, T = self._raw(X)
        F, z = self._cdf_z(c, mu, sig, T), self.zgrid(T)
        return np.stack([mu + sig * self._invert(F, np.full(len(mu), qq), z) for qq in np.atleast_1d(q)], 1)

    def pit(self, y, X):
        """F(y | x) per row: uniform on [0, 1] if the network is calibrated."""
        mu, sig, c, T = self._raw(X)
        F, z = self._cdf_z(c, mu, sig, T), self.zgrid(T)
        zi = np.clip((np.asarray(y) - mu) / sig, z[0], z[-1])
        j = np.clip(np.searchsorted(z, zi) - 1, 0, len(z) - 2)
        r = np.arange(len(zi))
        t = (zi - z[j]) / (z[j + 1] - z[j])
        return F[r, j] * (1 - t) + F[r, j + 1] * t

    def sample(self, X, rng=None):
        """One draw of y per row of X (inverse CDF on the grid)."""
        rng = np.random.default_rng(rng)
        mu, sig, c, T = self._raw(X)
        return mu + sig * self._invert(self._cdf_z(c, mu, sig, T), rng.random(len(mu)), self.zgrid(T))
