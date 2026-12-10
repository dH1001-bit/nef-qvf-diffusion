"""Response of jernn networks against the data in (pt_gen, |eta|) cells, in the layout of
plot_response_all_bins.py: linear and log density, each with the relative residual below.

Two sources for the data and the model mixtures:

--rows (exact; on the cluster, where the export is): the rows are read as in quantiles_nn_global.py,
    by default the validation split of the FIRST --model (its files, cuts, weights, fraction, seed).
    The data histogram uses all rows of the cell; the model curve of every network is the mean of
    p(r | x_i) over up to --model-rows rows drawn proportional to |w| from the same cell, each at its
    own pt_gen and |eta|.  Networks trained on other rows (e.g. a full-data run next to 10 % runs)
    are evaluated on these rows too; for them the rows are not all held out.

--hist (approximate; runs locally): the data come from the histograms2d.npz of
    fit_response_global.py (sum w in 2 % pt bins x 0.002 r bins per coarse |eta| bin).  The model
    curve is the mixture over the cell's pt bins, weighted by their total weight, and over |eta|
    points spread uniformly inside the |eta| bin, since the histograms keep no finer |eta|
    (kinematically forbidden points, pt cosh|eta| > 6500 GeV, are left out).  The networks are
    compared with each other exactly, but against the data the curves can be visibly off where the
    response changes quickly with |eta| inside the bin (2.5-3 and 3-5): use --rows there.

    python3 scripts/plot_nn_cells.py --rows --model lam0=fig/nn_scan/J8/best.pt \
        lam100=fig/nn_scan/J8_lam100_p40/best.pt lam1000=fig/nn_scan/J8_lam1000_p40/best.pt \
        lam10000=fig/nn_scan/J8_lam10000_p40/best.pt full3=fig/nn_pt_eta_full3/best.pt --palette ordinal \
        --outdir fig/nn_lambda_cells
    python3 scripts/plot_nn_cells.py --hist fig/global_polynomial/histograms2d.npz --model ... (same)

Densities are 1/N dN/dr with N all jets of the cell (also outside 0 <= r < 2), so data and networks
are normalised the same way.  The inputs are only read.
"""
import argparse, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jernn.model import Predictor

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--rows", action="store_true", help="exact: read the rows of the export (cluster)")
src.add_argument("--hist", default=None, help="approximate: histograms2d.npz of fit_response_global.py (local)")
ap.add_argument("--model", nargs="+", required=True, help="label=path/best.pt (several; drawn in this order)")
ap.add_argument("--files", nargs="+", default=None, help="--rows: other files, all their rows (default: the "
                "first model's files, validation split)")
ap.add_argument("--model-rows", type=int, default=4000, help="--rows: rows per cell for the model curves")
ap.add_argument("--colors", nargs="*", default=None, help="one matplotlib colour per model (overrides --palette)")
ap.add_argument("--palette", choices=("categorical", "ordinal"), default="categorical",
                help="categorical: a distinct hue per model (default); ordinal: a blue ramp for ordered models "
                     "(e.g. increasing lambda)")
ap.add_argument("--pt-edges", nargs="+", type=float,
                default=[97, 140, 200, 280, 400, 550, 750, 1000, 1400, 2000, 3500])
ap.add_argument("--eta-edges", nargs="+", type=float, default=[0, 0.5, 1, 1.5, 2, 2.5, 3, 5],
                help="--rows only (--hist uses the histogram's |eta| bins)")
ap.add_argument("--nbins", type=int, default=100, help="plotted r bins over [0, 2)")
ap.add_argument("--eta-points", type=int, default=11, help="--hist: |eta| points per bin for the model mixture")
ap.add_argument("--min-neff", type=float, default=100.0)
ap.add_argument("--res-max", type=float, default=1.0, help="y range +-res-max of the residual panels")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--outdir", default="fig/nn_cells")
a = ap.parse_args()

# categorical (default): one distinct hue per model, in a fixed order (blue, orange, aqua, yellow,
# magenta, green, violet, red; a colour-blind-checked set), so different networks stay apart.
# ordinal: a light-to-dark blue ramp for models with an order (e.g. increasing lambda), then orange, ...
PALETTES = dict(categorical=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
                ordinal=["#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#f47230", "#008a17", "#6a4ce2"])
if a.colors:
    cols = a.colors
else:
    cols = PALETTES[a.palette]
    if len(a.model) > len(cols):
        print("note: %d models but %d colours in the %s palette; colours repeat" % (len(a.model), len(cols), a.palette))
models = []
for k, s in enumerate(a.model):
    lab, path = s.split("=", 1)
    models.append((lab, Predictor.load(path), cols[k % len(cols)]))
os.makedirs(a.outdir, exist_ok=True)
rng = np.random.default_rng(a.seed)

R_e = np.linspace(0.0, 2.0, a.nbins + 1)
R_c = 0.5 * (R_e[1:] + R_e[:-1]); dR = np.diff(R_e)
fine = np.linspace(0.0, 2.0, 4 * a.nbins + 1)             # smooth curves
fine_c = 0.5 * (fine[1:] + fine[:-1])                     # bin averages: 4 sub-intervals per plotted bin


def mixture(P, pt, eta, wts):
    """Weighted mean of p(r | pt, |eta|): on `fine`, and averaged over the plotted r bins."""
    X = P.make_X(genpt=pt, receta=eta)
    wts = np.asarray(wts, float) / np.sum(wts)
    curve = wts @ P.pdf_grid(X, fine)
    binned = (wts @ P.pdf_grid(X, fine_c)).reshape(a.nbins, 4).mean(1)
    return curve, binned


cells = []   # (pt index, eta lo, eta hi, eta index, dens, err, neff, [(lab, col, curve, binned)])
PT = a.pt_edges
if a.rows:
    from jernn import data as jd
    from jernn.features import Feature, Cut
    P0 = models[0][1]
    info, A = P0.info, P0.info["args"]
    D = jd.read(a.files or info["data"]["files"], P0.target, [Feature("genpt:log"), Feature("receta:abs")],
                [Cut(s) for s in info["cuts"]], weight=A["weight"], fraction=A["fraction"] if a.files is None else 1.0,
                max_rows=A["max_rows"] if a.files is None else None, seed=A["seed"])
    rows = jd.split(len(D["y"]), A["val_frac"], A["seed"])[1] if a.files is None else np.arange(len(D["y"]))
    y = D["y"][rows].astype(np.float64)
    pt_all, eta_all = np.exp(D["X"][rows, 0].astype(np.float64)), D["X"][rows, 1].astype(np.float64)
    w = D["w"][rows].astype(np.float64)
    del D
    print("%d rows, n_eff %.0f" % (len(y), jd.n_eff(w)), flush=True)
    ETA = np.asarray(a.eta_edges, float)
    ipt = np.searchsorted(PT, pt_all, side="right") - 1
    iet = np.searchsorted(ETA, eta_all, side="right") - 1
    for ip in range(len(PT) - 1):
        for e in range(len(ETA) - 1):
            m = np.flatnonzero((ipt == ip) & (iet == e))
            if len(m) == 0:
                continue
            ww = w[m]; Wt = ww.sum(); neff = Wt ** 2 / np.sum(ww ** 2)
            if neff < a.min_neff:
                continue
            s, _ = np.histogram(y[m], R_e, weights=ww)
            s2, _ = np.histogram(y[m], R_e, weights=ww ** 2)
            dens, err = s / (Wt * dR), np.sqrt(s2) / (Wt * dR)
            p = np.abs(ww) / np.abs(ww).sum()
            pick = rng.choice(m, min(a.model_rows, len(m)), replace=True, p=p)   # draws prop. to |w|: equal weights
            curves = [(lab, col) + mixture(P, pt_all[pick], eta_all[pick], np.ones(len(pick)))
                      for lab, P, col in models]
            cells.append((ip, ETA[e], ETA[e + 1], e, dens, err, neff, curves))
            print("pt %g-%g |eta| %g-%g n_eff %.0f" % (PT[ip], PT[ip + 1], ETA[e], ETA[e + 1], neff), flush=True)
else:
    H = np.load(a.hist)
    sw, sw2, W, W2, SP = H["sw"], H["sw2"], H["W"], H["W2"], H["SP"]
    lpt_e, r_e, ETA = H["lpt_edges"], H["r_edges"], H["eta_edges"]
    reb = (len(r_e) - 1) // a.nbins
    if reb * a.nbins != len(r_e) - 1:
        raise SystemExit("--nbins must divide the %d r bins of the histogram" % (len(r_e) - 1))
    pt_lo = np.exp(lpt_e[:-1])
    for ip in range(len(PT) - 1):
        jall = np.flatnonzero((pt_lo >= PT[ip] * 0.999) & (pt_lo < PT[ip + 1] * 0.999))
        for e in range(len(ETA) - 1):
            j = jall[W[e, jall] > 0]
            if len(j) == 0:
                continue
            Wt = W[e, j].sum(); neff = Wt ** 2 / W2[e, j].sum()
            if neff < a.min_neff:
                continue
            s = sw[e, j].sum(0).reshape(a.nbins, reb).sum(1)
            s2 = sw2[e, j].sum(0).reshape(a.nbins, reb).sum(1)
            dens, err = s / (Wt * dR), np.sqrt(s2) / (Wt * dR)
            etas = np.linspace(ETA[e], ETA[e + 1], a.eta_points + 1)
            etas = 0.5 * (etas[1:] + etas[:-1])
            pts, ets, wts = [], [], []
            for jj in j:
                pt = SP[e, jj] / W[e, jj]                 # mean pt of the bin
                ok = pt * np.cosh(etas) < 6500.0
                if not ok.any():
                    ok = etas == etas.min()
                pts.append(np.full(ok.sum(), pt)); ets.append(etas[ok]); wts.append(np.full(ok.sum(), W[e, jj] / ok.sum()))
            pts, ets, wts = map(np.concatenate, (pts, ets, wts))
            curves = [(lab, col) + mixture(P, pts, ets, wts) for lab, P, col in models]
            cells.append((ip, ETA[e], ETA[e + 1], e, dens, err, neff, curves))
            print("pt %g-%g |eta| %g-%g n_eff %.0f" % (PT[ip], PT[ip + 1], ETA[e], ETA[e + 1], neff), flush=True)

note = ("model: mean over the cell's rows" if a.rows
        else r"model: mixture over the cell's $p_T$ bins, $|\eta|$ uniform in the bin (approximate)")
for ip, elo, ehi, e, dens, err, neff, curves in cells:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex="col", gridspec_kw=dict(height_ratios=(3, 1)))
    ok = dens > 0
    ref = curves[0][3]
    band = np.where(ref > 0, err / np.where(ref > 0, ref, 1.0), np.nan)
    for ci, logy in enumerate((False, True)):
        ax, rx = axes[0, ci], axes[1, ci]
        for lab, col, curve, binned in curves:
            ax.plot(fine, curve, color=col, lw=1.6, label=lab)
            good = binned > 0
            rx.plot(R_c[good], (dens[good] - binned[good]) / binned[good], color=col, lw=1.2)
        ax.errorbar(R_c[ok], dens[ok], err[ok], fmt="o", ms=2.5, color="black", lw=0.8, label="jets (weighted)",
                    zorder=5)
        rx.fill_between(R_c, -band, band, color="0.8", step="mid", lw=0, zorder=0)
        rx.axhline(0, color="black", lw=0.8)
        rx.set_ylim(-a.res_max, a.res_max); rx.grid(alpha=0.3)
        rx.set_xlabel(r"$p_T^{\mathrm{rec}}/p_T^{\mathrm{gen}}$")
        rx.set_ylabel("(data - model) / model\n(grey: data stat.)", fontsize=7)
        ax.set_ylabel("1/N dN/dr"); ax.grid(alpha=0.3)
        if logy:
            ax.set_yscale("log"); ax.set_ylim(max(dens[ok].min() / 3, 1e-7), dens[ok].max() * 3)
        ax.legend(fontsize=8, loc="upper left" if logy else "center right")
    fig.suptitle(r"UL18, $%g \leq p_T^{\mathrm{gen}} < %g$ GeV, $%g \leq |\eta| < %g$;  $n_{\mathrm{eff}}$ = %.0f   (%s)"
                 % (PT[ip], PT[ip + 1], elo, ehi, neff, note), fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=0.92, hspace=0.06, wspace=0.22)
    name = "response_pt%02d_eta%02d__pt%g-%g_eta%g-%g.png" % (ip, e, PT[ip], PT[ip + 1], elo, ehi)
    fig.savefig(os.path.join(a.outdir, name), dpi=130)
    plt.close(fig)
print("%d plots in %s" % (len(cells), a.outdir))
