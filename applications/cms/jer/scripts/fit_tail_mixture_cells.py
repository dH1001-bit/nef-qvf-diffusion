#!/usr/bin/env python3
"""Does a wide-Gaussian tail component remove the tail bumps of the Born density?  Cell-wise test.

In a few (pt_gen, |eta|) cells of histograms2d.npz (fit_response_global.py) the response histogram
is fitted by binned weighted maximum likelihood with

    born J        p = N(z) |h(z)|^2 / (sigma ||c||^2),  z = (r - mu)/sigma,  h of degree J
    born J + n    p = (1 - eps) p_born + sum_j eps_j N(r; m_j, s_j),  s_j >= 2 sigma  (n wide Gaussians)

Every Gaussian component stays Gaussian under the OU noising, so the mixture keeps the closed-form
CDF and the exact diffusion of the Born density.  The fits start from a network (--start, J from
the checkpoint; lower J: its first coefficients).  Per fit: n_eff * (ln L - ln L[born J_net]),
the zeros of h (how many lie in the tails |Re z| > 2 within 0.5 of the real axis), the secondary
maxima of p, the bump template test against the data (as in quantiles_nn_global.py, level free)
and the tail fractions data/model.  Outputs in --outdir: one plot per cell (data and fits on a log
scale with residuals, the zeros of h in the complex plane) and summary.txt.

    python3 scripts/fit_tail_mixture_cells.py --hist fig/global_polynomial/histograms2d.npz \
        --start fig/nn_pt_eta_full3/best.pt --outdir fig/born_tail_mixture

Fits in-sample on the cell's histogram (no validation split): the likelihood differences are to be
read against the number of extra parameters (3 per Gaussian).  The inputs are only read.
"""
import argparse, math, os, re, sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial import hermite_e as HE

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jernn.diffusion import linearisation                        # noqa: E402
from jernn.model import Predictor                                # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--hist", required=True)
ap.add_argument("--start", required=True, help="network checkpoint for the starting values")
ap.add_argument("--cells", nargs="+", default=["1000:1200:0", "280:330:0", "140:200:3", "750:1000:1"],
                help="ptlo:pthi:eta_bin (index into the histogram's |eta| bins)")
ap.add_argument("--models", nargs="+", default=["10+0", "10+1", "10+2", "6+2", "4+2"],
                help="J+n: degree J of h and n wide Gaussians (J above the network's: zero-padded)")
ap.add_argument("--rebin", type=int, default=2, help="r bins of the histogram merged for the fit")
ap.add_argument("--outdir", default="fig/born_tail_mixture")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

H = np.load(a.hist)
sw, sw2, W, W2, SP = H["sw"], H["sw2"], H["W"], H["W2"], H["SP"]
Wlo, Whi, lpt_e, r_e, ETA = H["Wlo"], H["Whi"], H["lpt_edges"], H["r_edges"], H["eta_edges"]
NET = Predictor.load(a.start)

src = open(os.path.join(HERE, "quantiles_nn_global.py"), encoding="utf-8").read()
_ns = {"np": np}
exec(re.search(r"def monotonic\(.*?\n(?=\r?\n\r?\ndef )", src, re.S).group(0), _ns)   # the same bump finder
monotonic = _ns["monotonic"]
SQ2PI = math.sqrt(2 * math.pi)


def herm_t(z, K):
    out = [torch.ones_like(z), z]
    for n in range(1, K):
        out.append((z * out[n] - math.sqrt(n) * out[n - 1]) / math.sqrt(n + 1))
    return torch.stack(out[:K + 1], -1)


class Mix:
    """Born(J) + n wide Gaussians; parameters in one flat vector."""

    def __init__(self, J, n):
        self.J, self.n = J, n
        self.L = torch.tensor(np.array(linearisation(J)))          # copy: the cached array is read only

    def unpack(self, th):
        J, n = self.J, self.n
        mu, lsig = th[0], th[1]
        cre, cim = th[2:J + 3], torch.cat([th.new_zeros(1), th[J + 3:2 * J + 3]])
        t = th[2 * J + 3:].reshape(n, 3) if n else th.new_zeros(0, 3)
        return mu, torch.exp(lsig), cre, cim, t

    def a_coef(self, cre, cim):
        a = torch.einsum("m,n,mnk->k", cre, cre, self.L) + torch.einsum("m,n,mnk->k", cim, cim, self.L)
        return a / (cre @ cre + cim @ cim)

    def parts(self, th):
        mu, sig, cre, cim, t = self.unpack(th)
        e = torch.cat([th.new_zeros(1), t[:, 0]])
        w = torch.softmax(e, 0)                                   # born, tails
        m, s = t[:, 1], sig * (2 + torch.exp(t[:, 2]))
        return mu, sig, cre, cim, w, m, s

    def cdf(self, th, r):
        mu, sig, cre, cim, w, m, s = self.parts(th)
        A = self.a_coef(cre, cim)
        z = (r - mu) / sig
        K = 2 * self.J
        P = herm_t(z, K - 1)
        sb = P @ (A[1:] / torch.sqrt(torch.arange(1, K + 1, dtype=z.dtype)))
        F = w[0] * (torch.special.ndtr(z) - torch.exp(-0.5 * z * z) / SQ2PI * sb)
        for j in range(self.n):
            F = F + w[j + 1] * torch.special.ndtr((r - m[j]) / s[j])
        return F

    def pdf(self, th, r):
        mu, sig, cre, cim, w, m, s = self.parts(th)
        A = self.a_coef(cre, cim)
        z = (r - mu) / sig
        p = w[0] * torch.exp(-0.5 * z * z) / SQ2PI / sig * (herm_t(z, 2 * self.J) @ A)
        for j in range(self.n):
            u = (r - m[j]) / s[j]
            p = p + w[j + 1] * torch.exp(-0.5 * u * u) / SQ2PI / s[j]
        return p

    def nll(self, th, edges, d, wlo, whi, Wt):
        F = self.cdf(th, edges)
        P = torch.clamp(F[1:] - F[:-1], min=1e-300)
        ll = d @ torch.log(P) + wlo * torch.log(torch.clamp(F[0], min=1e-300)) \
            + whi * torch.log(torch.clamp(1 - F[-1], min=1e-300))
        _, _, cre, cim, _ = self.unpack(th)
        return -ll / Wt + 1e-3 * (cre @ cre + cim @ cim - 1) ** 2


def fit(model, th0, data):
    th = torch.tensor(th0, requires_grad=True)
    opt = torch.optim.LBFGS([th], lr=1, max_iter=2000, tolerance_grad=1e-12, tolerance_change=1e-15,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = model.nll(th, *data)
        l.backward()
        return l
    for _ in range(4):
        opt.step(closure)
    with torch.no_grad():
        return th.detach().clone(), float(model.nll(th, *data))


def start_vector(J, n, mu, sig, c, tails):
    cc = np.zeros(J + 1, complex)
    k = min(J, len(c) - 1)
    cc[:k + 1] = c[:k + 1]
    cc *= np.exp(-1j * np.angle(cc[0]))                       # phase gauge: c_0 real
    cc /= np.linalg.norm(cc)
    th = [mu, math.log(sig)] + list(cc.real) + list(cc.imag[1:])
    for eps, m, s in tails[:n]:
        th += [math.log(eps), m, math.log(max(s / sig - 2, 1e-2))]
    return np.array(th)


lines = []
for spec in a.cells:
    lo, hi, e = spec.split(":")
    lo, hi, e = float(lo), float(hi), int(e)
    pt_lo = np.exp(lpt_e[:-1])
    j = np.flatnonzero((pt_lo >= lo * 0.999) & (pt_lo < hi * 0.999) & (W[e] > 0))
    Wt, W2t = W[e, j].sum(), W2[e, j].sum()
    neff, wbar = Wt ** 2 / W2t, W2t / Wt
    d = sw[e, j].sum(0).reshape(-1, a.rebin).sum(1)
    edges = r_e[::a.rebin]
    data = (torch.as_tensor(edges), torch.as_tensor(d), float(Wlo[e, j].sum()), float(Whi[e, j].sum()), float(Wt))
    ptm = SP[e, j].sum() / Wt
    etam = 0.5 * (ETA[e] + ETA[e + 1])
    mu0, sig0, c0 = NET.params(NET.make_X(genpt=np.array([ptm]), receta=np.array([etam])))
    mu0, sig0, c0 = float(mu0[0]), float(sig0[0]), c0[0]
    Jn = len(c0) - 1
    tail_starts = [[(2e-3, mu0 - 0.35, 0.25), (1e-3, mu0 + 0.25, 0.15)],
                   [(5e-3, mu0 - 0.2, 0.4), (2e-3, mu0 + 0.1, 0.3)],
                   [(1e-3, mu0, 6 * sig0), (1e-3, mu0 - 0.5, 0.2)]]
    tag = "pt %g-%g |eta| %g-%g (mean pt %.0f, n_eff %.3g)" % (lo, hi, ETA[e], ETA[e + 1], ptm, neff)
    print(tag, flush=True)
    res = {}
    for mspec in a.models:
        J, n = map(int, mspec.split("+"))
        model = Mix(J, n)
        best = None
        for ts in (tail_starts if n else [[]]):
            th, l = fit(model, start_vector(J, n, mu0, sig0, c0, ts), data)
            if np.isfinite(l) and (best is None or l < best[1]):
                best = (th, l)
        res[mspec] = (model, *best)
        print("  %-5s nll/W %.7f" % (mspec, best[1]), flush=True)
    ref = res.get("%d+0" % Jn, next(iter(res.values())))[2]

    # ---------------------------------------------------------------- diagnostics
    rc5 = r_e[::5]                                          # 0.01 bins for the bump test
    d5 = sw[e, j].sum(0).reshape(-1, 5).sum(1)
    fine = np.linspace(0.0, 2.0, 4001)
    lines += ["", tag, "%-6s %4s %11s %8s %16s %6s %10s %8s   %s" % (
        "model", "npar", "neff*dlnL", "eps", "tail zeros(<0.5)", "maxima", "bumps/contra", "", "data/model: r<0.5  0.5-0.8  1.2-1.5  r>1.5")]
    curves = {}
    for mspec, (model, th, l) in res.items():
        with torch.no_grad():
            mu, sig, cre, cim, w, m, s = model.parts(th)
            F5 = model.cdf(th, torch.as_tensor(rc5)).numpy()
            pf = model.pdf(th, torch.as_tensor(fine)).numpy()
            Fq = model.cdf(th, torch.as_tensor(np.array([0.0, 0.5, 0.8, 1.2, 1.5, 2.0]))).numpy()
        c = (cre + 1j * cim).numpy()
        he = c / np.sqrt([math.factorial(k) for k in range(len(c))])
        roots = np.roots(HE.herme2poly(he)[::-1])
        ntail = int(np.sum((np.abs(roots.real) > 2) & (np.abs(roots.imag) < 0.5)))
        lp = np.log(np.maximum(pf, 1e-300)); i0 = int(np.argmax(lp))
        mx = [i for i in range(1, len(fine) - 1) if lp[i] > lp[i - 1] and lp[i] >= lp[i + 1] and i != i0
              and lp[i] - lp[min(i, i0):max(i, i0) + 1].min() > 0.01]
        pred = np.diff(F5) * Wt
        mono, runs = monotonic(pred, 0.05)
        ncon = 0
        for idx in runs:
            T = pred[idx] - mono[idx]; iv = 1 / np.maximum(pred[idx] * wbar, 1e-300); m_ = mono[idx]; dd = d5[idx]
            Fm = np.array([[np.sum(m_ * m_ * iv), np.sum(m_ * T * iv)], [np.sum(m_ * T * iv), np.sum(T * T * iv)]])
            if np.linalg.det(Fm) <= 1e-9 * Fm[0, 0] * Fm[1, 1]:
                continue
            Ci = np.linalg.inv(Fm); cl, Aa = Ci @ [np.sum(dd * m_ * iv), np.sum(dd * T * iv)]
            if cl > 0.1:
                A_ = Aa / cl
                V1 = cl / math.sqrt(max(Ci[1, 1] + Ci[0, 0] - 2 * Ci[0, 1], 1e-300))
                ncon += int((1 - A_) * V1 > 2)
        rb = np.r_[0.0, 0.5, 0.8, 1.2, 1.5, 2.0]
        dfr = np.array([d[(edges[:-1] >= x0 - 1e-9) & (edges[1:] <= x1 + 1e-9)].sum() for x0, x1 in zip(rb[:-1], rb[1:])]) / Wt
        mfr = np.diff(Fq)
        ratio = dfr / np.maximum(mfr, 1e-300)
        npar = 2 + 2 * model.J + 1 + 3 * model.n
        lines.append("%-6s %4d %11.1f %8.4f %10d of %2d %6d %6d / %-3d %8s   %18.2f %8.2f %8.2f %8.2f" % (
            mspec, npar, neff * (ref - l), float(1 - w[0]), ntail, len(roots), len(mx), len(runs), ncon, "",
            ratio[0], ratio[1], ratio[3], ratio[4]))
        curves[mspec] = (pf, roots, float(mu), float(sig), [(float(w[k + 1]), float(m[k]), float(s[k])) for k in range(model.n)])

    # ---------------------------------------------------------------- plot
    COL = {"10+0": "#257de0", "10+1": "#9467bd", "10+2": "#f47230", "6+2": "#2ca02c", "4+2": "#8c564b",
           "8+0": "#1b64be", "8+2": "#e377c2"}
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=(3, 1.2), width_ratios=(2.1, 1), hspace=0.06, wspace=0.18)
    ax, rx, zx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    rc = 0.5 * (rc5[1:] + rc5[:-1]); dens = d5 / (Wt * 0.01)
    err = np.sqrt(sw2[e, j].sum(0).reshape(-1, 5).sum(1)) / (Wt * 0.01)
    ok = dens > 0
    ax.errorbar(rc[ok], dens[ok], err[ok], fmt="o", ms=2.5, color="k", lw=0.8, label="data", zorder=5)
    for mspec, (pf, roots, mu, sig, tl) in curves.items():
        col = COL.get(mspec, None)
        lab = "Born J=%s" % mspec.split("+")[0] + ("" if mspec.endswith("+0") else " + %s wide Gauss" % mspec.split("+")[1])
        ax.plot(fine, pf, color=col, lw=1.5, label=lab)
        pb = np.interp(rc, fine, pf)
        rx.plot(rc[ok], (dens[ok] - pb[ok]) / pb[ok], color=col, lw=1.1)
        zx.plot(roots.real, roots.imag, "o", ms=5, mfc="none" if mspec.endswith("+0") else col, color=col, label=lab)
    ax.set_yscale("log"); ax.set_ylim(max(dens[ok].min() / 3, 1e-6), dens.max() * 3)
    ax.set_ylabel("1/N dN/dr"); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)
    ax.tick_params(labelbottom=False); ax.set_xlim(0, 2); rx.set_xlim(0, 2)
    band = err / np.maximum(dens, 1e-300)
    rx.fill_between(rc, -band, band, color="0.85", step="mid", lw=0)
    rx.axhline(0, color="k", lw=0.8); rx.set_ylim(-1, 1); rx.grid(alpha=0.3)
    rx.set_xlabel(r"$r = p_T^{\mathrm{rec}}/p_T^{\mathrm{gen}}$"); rx.set_ylabel("(data - fit)/fit", fontsize=8)
    zx.axhspan(-0.5, 0.5, color="0.92", lw=0); zx.axvspan(-2, 2, color="0.85", lw=0, alpha=0.6)
    zx.axhline(0, color="k", lw=0.6); zx.set_xlabel("Re z  (zeros of h)"); zx.set_ylabel("Im z")
    zx.set_title("zeros of h: shaded band |Im z| < 0.5, core |Re z| < 2", fontsize=9); zx.grid(alpha=0.3)
    zx.legend(fontsize=7)
    fig.suptitle("UL18 " + tag + ": Born fits with and without wide Gaussian tail components", fontsize=10)
    fig.savefig(os.path.join(a.outdir, "cell_pt%g-%g_eta%d.png" % (lo, hi, e)), dpi=120, bbox_inches="tight")
    plt.close(fig)
    for mspec, (pf, roots, mu, sig, tl) in curves.items():
        if tl:
            lines.append("    %-6s tails (eps, mean, width):  %s" % (mspec, ";  ".join("%.4f, %.3f, %.3f" % t for t in tl)))

head = ["# Born fits with and without wide Gaussian tail components, per cell (binned, in-sample).",
        "# neff*dlnL: against the Born fit with the network's J (positive: better; ~npar difference is",
        "# expected from the extra freedom alone).  eps: weight of the tails.  tail zeros: zeros of h with",
        "# |Re z| > 2 and |Im z| < 0.5.  maxima: secondary maxima of p (> 1 % in ln p).  bumps/contra: bumps",
        "# of the binned fit (> 5 %) / contradicted by the data (template fit, level free).  data/model:",
        "# probability in the r ranges (1 = right)."]
open(os.path.join(a.outdir, "summary.txt"), "w").write("\n".join(head + lines) + "\n")
print("\n".join(head + lines))
