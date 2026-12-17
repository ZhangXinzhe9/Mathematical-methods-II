from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import qmc

# ---------------------------------------------------------------------------
# Part 1: computation
# ---------------------------------------------------------------------------
OUT = Path(__file__).resolve().parent
LO, HI = -2.0, 2.0
JITTER = 1e-8                      # tiny nugget, only for numerical stability (f has no noise)
METHODS = ("OLS", "UK-variogram", "UK-Gaussian")


def goldstein_price(x1, x2):
    a = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1 ** 2 - 14 * x2 + 6 * x1 * x2 + 3 * x2 ** 2)
    b = 30 + (2 * x1 - 3 * x2) ** 2 * (18 - 32 * x1 + 12 * x1 ** 2 + 48 * x2 - 36 * x1 * x2 + 27 * x2 ** 2)
    return a * b


def model_matrix(P):
    """Trend of Exercise 1: rows chi(x) = [1, x1, x2, x1*x2]."""
    return np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1], P[:, 0] * P[:, 1]])


def exercise1_design():
    """D-optimal design of Exercise 1: 25 points on the 4 corners (7 + 6 + 6 + 6)."""
    corners = [(-2, -2), (-2, 2), (2, -2), (2, 2)]
    counts = [7, 6, 6, 6]
    return np.array([c for c, n in zip(corners, counts) for _ in range(n)], float)


def lhs_design(n=25, seed=0):
    """Latin hypercube design in [-2, 2]^2."""
    return qmc.LatinHypercube(d=2, seed=seed).random(n) * (HI - LO) + LO


def distances(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


# --- (a) variogram ---
VARIOGRAM_MODELS = {
    "exponential": lambda h, c0, c, a: np.where(h > 0, c0 + c * (1 - np.exp(-h / a)), 0.0),
    "spherical": lambda h, c0, c, a: np.where(h > 0, np.where(h <= a, c0 + c * (1.5 * h / a - 0.5 * (h / a) ** 3), c0 + c), 0.0),
    "gaussian": lambda h, c0, c, a: np.where(h > 0, c0 + c * (1 - np.exp(-(h / a) ** 2)), 0.0),
}


def empirical_variogram(P, r, n_bins=8, max_frac=0.7):
    """gamma_hat(h) = 1 / (2 |N(h)|) * sum (r_i - r_j)^2 over the pairs in each distance bin."""
    d = distances(P, P)
    iu = np.triu_indices(len(P), 1)
    h, g = d[iu], 0.5 * (r[:, None] - r[None, :])[iu] ** 2
    edges = np.linspace(0, max_frac * h.max(), n_bins + 1)
    hc, gc, nc = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (h > lo) & (h <= hi)
        if m.sum() >= 3:
            hc.append(h[m].mean()); gc.append(g[m].mean()); nc.append(int(m.sum()))
    return np.array(hc), np.array(gc), np.array(nc)


def fit_variogram(hc, gc, nc, name):
    """Weighted least squares (weights = number of pairs) for one variogram model.
    The nugget is fixed to c0 = 0 because f has no measurement noise (kriging should interpolate).
    gamma is scaled to [0, 1] for the fit, and several starting values for the range are tried."""
    model = VARIOGRAM_MODELS[name]
    g_max = gc.max()
    best = None
    for a0 in (0.3, 0.7, 1.5, 3.0, 6.0):
        res = least_squares(lambda p: np.sqrt(nc) * (model(hc, 0.0, *p) - gc / g_max),
                            [1.0, a0], bounds=([1e-9, 1e-3], [np.inf, 20]))
        if best is None or res.cost < best.cost:
            best = res
    c, a = best.x
    params = np.array([0.0, c * g_max, a])
    wsse = float(np.sum((np.sqrt(nc) * (model(hc, *params) - gc)) ** 2))
    return params, wsse


def best_variogram(hc, gc, nc):
    fits = {name: fit_variogram(hc, gc, nc, name) for name in VARIOGRAM_MODELS}
    name = min(fits, key=lambda k: fits[k][1])
    return name, fits[name][0], fits


def cov_from_variogram(name, params):
    """C(h) = C(0) - gamma(h), with C(0) = c0 + c."""
    c0, c, a = params
    return lambda h: np.where(h > 0, (c0 + c) - VARIOGRAM_MODELS[name](h, c0, c, a), c0 + c)


# --- (b) Gaussian kernel ---
def nmll(log_theta, P, y, X):
    """NMLL for C(h) = sigma^2 exp(-h^2/theta^2) with beta (GLS) and sigma^2 profiled out."""
    theta = np.exp(log_theta)
    R = np.exp(-distances(P, P) ** 2 / theta ** 2) + JITTER * np.eye(len(P))
    Ri = np.linalg.inv(R)
    beta = np.linalg.solve(X.T @ Ri @ X, X.T @ Ri @ y)
    r = y - X @ beta
    n = len(y)
    sigma2 = r @ Ri @ r / n
    value = 0.5 * (n * np.log(sigma2) + np.linalg.slogdet(R)[1] + n * (1 + np.log(2 * np.pi)))
    return value, sigma2


def fit_gaussian_kernel(P, y, X):
    starts = (0.2, 0.5, 1.0, 2.0, 4.0)
    fits = [minimize(lambda z: nmll(z[0], P, y, X)[0], [np.log(t0)], bounds=[(np.log(0.05), np.log(10))])
            for t0 in starts]
    best = min(fits, key=lambda r: r.fun)
    theta = float(np.exp(best.x[0]))
    return theta, float(nmll(best.x[0], P, y, X)[1])


# --- UK predictor ---
def uk_predict(P, y, cov, P0, nugget):
    X, X0 = model_matrix(P), model_matrix(P0)
    V = cov(distances(P, P)) + nugget * np.eye(len(P))
    Vi = np.linalg.inv(V)
    beta = np.linalg.solve(X.T @ Vi @ X, X.T @ Vi @ y)
    c0 = cov(distances(P0, P))
    return X0 @ beta + c0 @ Vi @ (y - X @ beta), beta


def ols_predict(P, y, P0):
    beta, *_ = np.linalg.lstsq(model_matrix(P), y, rcond=None)
    return model_matrix(P0) @ beta, beta


def test_grid(n=101):
    t = np.linspace(LO, HI, n)
    G1, G2 = np.meshgrid(t, t)
    PT = np.column_stack([G1.ravel(), G2.ravel()])
    return G1, G2, PT, goldstein_price(PT[:, 0], PT[:, 1])


def analyse_design(P, grid):
    """Fit OLS, UK-variogram and UK-Gaussian on design P; errors on the test grid and leave-one-out."""
    G1, G2, PT, FT = grid
    P = np.unique(np.round(P, 10), axis=0)          # repeated points carry the same value (f has no noise)
    y = goldstein_price(P[:, 0], P[:, 1])
    X = model_matrix(P)
    out = dict(P=P, y=y, n=len(P), rank=int(np.linalg.matrix_rank(X)))

    pred = {}
    pred["OLS"], beta_ols = ols_predict(P, y, PT)
    r_ols = y - X @ beta_ols
    out["beta_ols"], out["max_abs_resid_ols"] = beta_ols, float(np.abs(r_ols).max())
    hc, gc, nc = empirical_variogram(P, r_ols)
    out["vario_emp"] = (hc, gc, nc)
    out["n_pairs"], out["max_dist"] = int(nc.sum()), float(distances(P, P).max())
    out["max_pair_semivariance"] = float(np.max(0.5 * (r_ols[:, None] - r_ols[None, :]) ** 2))

    if out["max_abs_resid_ols"] < 1e-6 * np.abs(y).max():
        # residuals are zero: the variogram is zero and the kriging correction c0^T V^-1 (y - X beta) vanishes.
        # Any valid covariance gives the same predictor; two examples are used as a check.
        out["degenerate"] = True
        cov_v = lambda h: np.exp(-h / 2.0)
        cov_g = lambda h: np.exp(-h ** 2 / 2.0 ** 2)
        pred["UK-variogram"], _ = uk_predict(P, y, cov_v, PT, JITTER)
        pred["UK-Gaussian"], beta_gls = uk_predict(P, y, cov_g, PT, JITTER)
        out["beta_gls"] = beta_gls
    else:
        out["degenerate"] = False
        name, pv, fits = best_variogram(hc, gc, nc)
        cov_v = cov_from_variogram(name, pv)
        sill = pv[0] + pv[1]
        theta, sigma2 = fit_gaussian_kernel(P, y, X)
        cov_g = lambda h: sigma2 * np.exp(-h ** 2 / theta ** 2)
        pred["UK-variogram"], _ = uk_predict(P, y, cov_v, PT, JITTER * sill)
        pred["UK-Gaussian"], _ = uk_predict(P, y, cov_g, PT, JITTER * sigma2)
        out.update(vario_name=name, vario_params=pv, vario_fits=fits, theta=theta, sigma2=sigma2)

        loo = {m: np.empty(len(P)) for m in METHODS}       # leave-one-out residuals
        for i in range(len(P)):
            keep = np.arange(len(P)) != i
            loo["OLS"][i] = y[i] - ols_predict(P[keep], y[keep], P[i:i + 1])[0][0]
            loo["UK-variogram"][i] = y[i] - uk_predict(P[keep], y[keep], cov_v, P[i:i + 1], JITTER * sill)[0][0]
            loo["UK-Gaussian"][i] = y[i] - uk_predict(P[keep], y[keep], cov_g, P[i:i + 1], JITTER * sigma2)[0][0]
        out["loo"] = loo

    k_min = int(np.argmin(FT))
    out["pred"] = pred
    out["metrics"] = {m: dict(rmse=float(np.sqrt(np.mean((FT - pred[m]) ** 2))),
                              mae=float(np.mean(np.abs(FT - pred[m]))),
                              max=float(np.max(np.abs(FT - pred[m]))),
                              max_at=tuple(float(v) for v in PT[np.argmax(np.abs(FT - pred[m]))]),
                              loo_rmse=float(np.sqrt(np.mean(out["loo"][m] ** 2))) if "loo" in out else np.nan,
                              at_min=float(pred[m][k_min]))
                      for m in METHODS}
    return out


def seed_check(grid, n_seeds=10):
    """Test RMSE of the three methods for several Latin hypercube designs."""
    return np.array([[analyse_design(lhs_design(seed=s), grid)["metrics"][m]["rmse"] for m in METHODS]
                     for s in range(n_seeds)])


def run_computation():
    grid = test_grid()
    ex1 = analyse_design(exercise1_design(), grid)
    lhs = analyse_design(lhs_design(seed=0), grid)
    seeds = seed_check(grid)

    print("Exercise 1 design: {} distinct points, rank of X = {}".format(ex1["n"], ex1["rank"]))
    print("  max |OLS residual| = {:.1e}  -> largest 0.5*(r_i - r_j)^2 over all pairs = {:.1e}".format(
        ex1["max_abs_resid_ols"], ex1["max_pair_semivariance"]))
    print("  max |beta_GLS - beta_OLS| = {:.1e}".format(np.abs(ex1["beta_gls"] - ex1["beta_ols"]).max()))
    print("  max |UK - OLS| on the grid = {:.1e}".format(np.abs(ex1["pred"]["UK-Gaussian"] - ex1["pred"]["OLS"]).max()))
    print("  largest grid error at ({:.2f}, {:.2f})".format(*ex1["metrics"]["OLS"]["max_at"]))
    print("\nLatin hypercube design (25 points, seed 0):")
    print("  {} point pairs in the variogram bins, largest distance between points = {:.2f}".format(
        lhs["n_pairs"], lhs["max_dist"]))
    print("  variogram model: {}  c0 = {:.3g}, c = {:.3g}, a = {:.3g}".format(lhs["vario_name"], *lhs["vario_params"]))
    for name, (p, s) in lhs["vario_fits"].items():
        print("    {:11s} c0 = {:.3g}  c = {:.3g}  a = {:.3g}  weighted SSE = {:.3g}".format(name, *p, s))
    print("  Gaussian kernel: theta = {:.3f}, sigma^2 = {:.3g}".format(lhs["theta"], lhs["sigma2"]))

    print("\n{:24s} {:>12s} {:>12s} {:>12s} {:>12s} {:>14s}".format("design / method", "test RMSE", "test MAE", "max error", "LOO RMSE", "pred. (0,-1)"))
    for label, res in (("Exercise 1", ex1), ("LHS", lhs)):
        for m in METHODS:
            v = res["metrics"][m]
            print("{:24s} {:12.0f} {:12.0f} {:12.0f} {:12.0f} {:14.0f}".format(
                label + " / " + m, v["rmse"], v["mae"], v["max"], v["loo_rmse"], v["at_min"]))
    print("\n10 LHS seeds: median test RMSE  OLS {:.0f}, UK-variogram {:.0f}, UK-Gaussian {:.0f}".format(*np.median(seeds, axis=0)))
    print("  UK-variogram < OLS in {}/10, UK-Gaussian < OLS in {}/10, UK-Gaussian < UK-variogram in {}/10".format(
        int(np.sum(seeds[:, 1] < seeds[:, 0])), int(np.sum(seeds[:, 2] < seeds[:, 0])), int(np.sum(seeds[:, 2] < seeds[:, 1]))))

    with open(OUT / "q4_metrics.csv", "w", encoding="utf-8") as fh:
        fh.write("design,method,test_rmse,test_mae,max_error,loo_rmse,prediction_at_0_-1\n")
        for label, res in (("exercise1", ex1), ("lhs_seed0", lhs)):
            for m in METHODS:
                v = res["metrics"][m]
                fh.write("{},{},{:.1f},{:.1f},{:.1f},{:.1f},{:.1f}\n".format(label, m, v["rmse"], v["mae"], v["max"], v["loo_rmse"], v["at_min"]))
    np.savez(OUT / "q4_results.npz", seed_rmse=seeds)
    return dict(grid=grid, ex1=ex1, lhs=lhs, seeds=seeds)


# ---------------------------------------------------------------------------
# Part 2: figures
# ---------------------------------------------------------------------------
# Plot settings (text sizes 9 / 8 / 7 pt at a final width of about 16 cm)
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})

COLORS = {"exponential": "#2166ac", "spherical": "#e66101", "gaussian": "#5e3c99"}
C_KERNEL = "0.2"
SCALE = 1e10                     # semivariances and covariances are shown in units of 1e10


def letter(ax, s, dx=-0.12):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom",
            fontsize=plt.rcParams["axes.titlesize"])


def figure_variogram(lhs):
    hc, gc, nc = lhs["vario_emp"]
    h = np.linspace(0, 1.05 * max(hc.max(), 4), 300)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.6), layout="constrained")

    for name, (p, _) in lhs["vario_fits"].items():
        chosen = name == lhs["vario_name"]
        a1.plot(h, VARIOGRAM_MODELS[name](h, *p) / SCALE, color=COLORS[name],
                lw=1.8 if chosen else 1.0, ls="-" if chosen else "--",
                label=name.capitalize() + (" (chosen)" if chosen else ""))
    a1.scatter(hc, gc / SCALE, s=12 + nc, color="black", zorder=3, label="empirical (size = pairs)")
    a1.set_xlim(0, h.max())
    a1.set_ylim(0, None)
    a1.set_xlabel("distance $h$")
    a1.set_ylabel("semivariance $\\gamma(h)$ ($\\times10^{10}$)")
    a1.set_title("Variogram of the OLS residuals")
    a1.legend(loc="upper left", fontsize=7, handlelength=1.6)
    letter(a1, "a")

    name, p = lhs["vario_name"], lhs["vario_params"]
    cov_v = cov_from_variogram(name, p)
    a2.plot(h, cov_v(h) / SCALE, color=COLORS[name], lw=1.8,
            label="from variogram: $C(0)-\\gamma(h)$")
    a2.plot(h, lhs["sigma2"] * np.exp(-h ** 2 / lhs["theta"] ** 2) / SCALE, color=C_KERNEL, lw=1.8, ls="-.",
            label="Gaussian kernel, $\\theta$ = {:.2f}".format(lhs["theta"]))
    a2.set_xlim(0, h.max())
    a2.set_ylim(0, None)
    a2.set_xlabel("distance $h$")
    a2.set_ylabel("covariance $C(h)$ ($\\times10^{10}$)")
    a2.set_title("Covariance functions used for kriging")
    a2.legend(loc="upper right", fontsize=7, handlelength=1.6)
    letter(a2, "b")
    return fig


def figure_errors(grid, ex1, lhs):
    G1, G2, PT, FT = grid
    fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.5), sharex=True, sharey=True, layout="constrained")
    titles = {"OLS": "OLS", "UK-variogram": "UK, variogram", "UK-Gaussian": "UK, Gaussian kernel"}
    levels = np.linspace(0, 6, 25)
    for row, (res, label) in enumerate([(ex1, "Exercise 1 design"), (lhs, "Latin hypercube")]):
        for col, m in enumerate(METHODS):
            ax = axes[row, col]
            err = np.log10(np.maximum(np.abs(FT - res["pred"][m]), 1.0)).reshape(G1.shape)
            cs = ax.contourf(G1, G2, err, levels=levels, cmap="magma_r", extend="max")
            ax.scatter(res["P"][:, 0], res["P"][:, 1], s=10, facecolor="white", edgecolor="black",
                       lw=0.6, zorder=3, clip_on=False)
            ax.scatter(0, -1, marker="*", s=60, facecolor="#4dac26", edgecolor="black", lw=0.5, zorder=4)
            ax.set_aspect("equal")
            ax.set_xlim(-2.15, 2.15)
            ax.set_ylim(-2.15, 2.15)
            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
            rmse = "RMSE {:,.0f}".format(res["metrics"][m]["rmse"])
            ax.set_title(titles[m] + "\n" + rmse if row == 0 else rmse)
            letter(ax, "abcdef"[3 * row + col], dx=-0.08)
        axes[row, 0].set_ylabel("{}\n$x_2$".format(label))
    for ax in axes[1]:
        ax.set_xlabel("$x_1$")
    cb = fig.colorbar(cs, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("$\\log_{10}|f-\\hat f|$")
    cb.set_ticks([0, 1, 2, 3, 4, 5, 6])
    return fig


# ---------------------------------------------------------------------------
# Main: computation, then figures
# ---------------------------------------------------------------------------
def main():
    res = run_computation()
    grid, ex1, lhs = res["grid"], res["ex1"], res["lhs"]

    fig1 = figure_variogram(lhs)
    # Figure 6 of the report
    fig1.savefig(OUT / "q4_variogram.png")
    plt.close(fig1)

    fig2 = figure_errors(grid, ex1, lhs)
    # Figure 7 of the report
    fig2.savefig(OUT / "q4_errors.png")
    plt.close(fig2)
    print("\nsaved q4_variogram.png and q4_errors.png in", OUT)
    return res


if __name__ == "__main__":
    RESULTS = main()
