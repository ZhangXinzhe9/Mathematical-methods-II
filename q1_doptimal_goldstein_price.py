from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Part 1: computation
# ---------------------------------------------------------------------------
OUT = Path(__file__).resolve().parent
LO, HI = -2.0, 2.0


def goldstein_price(x1, x2):
    a = 1 + (x1 + x2 + 1) ** 2 * (19 - 14 * x1 + 3 * x1 ** 2 - 14 * x2 + 6 * x1 * x2 + 3 * x2 ** 2)
    b = 30 + (2 * x1 - 3 * x2) ** 2 * (18 - 32 * x1 + 12 * x1 ** 2 + 48 * x2 - 36 * x1 * x2 + 27 * x2 ** 2)
    return a * b


def model_matrix(D):
    """Rows chi_i = [1, x1, x2, x1*x2] of the interaction model."""
    x1, x2 = D[:, 0], D[:, 1]
    return np.column_stack([np.ones(len(D)), x1, x2, x1 * x2])


def log_det_info(D):
    """log det(X^T X); -inf if the information matrix is singular."""
    X = model_matrix(D)
    sign, ld = np.linalg.slogdet(X.T @ X)
    return ld if sign > 0 else -np.inf


def coordinate_exchange(n_runs=25, n_levels=41, tries=10, seed=1):
    """Coordinate exchange: change one coordinate of one point at a time and keep
    the level with the largest det(X^T X). Repeat until nothing changes.
    Several random starts ("tries"); keep the best design."""
    levels = np.linspace(LO, HI, n_levels)
    rng = np.random.default_rng(seed)
    best_D, best_ld = None, -np.inf
    for _ in range(tries):
        D = rng.choice(levels, size=(n_runs, 2))
        cur = log_det_info(D)
        changed = True
        while changed:
            changed = False
            for i in range(n_runs):
                for j in range(2):
                    old = D[i, j]
                    scores = np.empty(n_levels)
                    for k, v in enumerate(levels):
                        D[i, j] = v
                        scores[k] = log_det_info(D)
                    k_best = int(np.argmax(scores))
                    if scores[k_best] > cur + 1e-10:
                        D[i, j], cur, changed = levels[k_best], scores[k_best], True
                    else:
                        D[i, j] = old
        if cur > best_ld:
            best_D, best_ld = D.copy(), cur
    return best_D, best_ld


def compute(grid_n=401):
    """Run steps 1-5 and return all results in a dictionary."""
    R = {}
    # 1-2) D-optimal design
    D, ld = coordinate_exchange()
    R["D"], R["det"] = D, float(np.exp(ld))
    R["points"], R["counts"] = np.unique(np.round(D, 6), axis=0, return_counts=True)

    # compare det(X^T X) with two other 25-point designs
    g = np.linspace(LO, HI, 5)
    grid25 = np.array([(a, b) for a in g for b in g])
    rng = np.random.default_rng(0)
    rand_dets = [np.exp(log_det_info(rng.uniform(LO, HI, (25, 2)))) for _ in range(1000)]
    R["det_grid"] = float(np.exp(log_det_info(grid25)))
    R["det_random_median"] = float(np.median(rand_dets))

    # 3) run the experiments
    R["y"] = y = goldstein_price(D[:, 0], D[:, 1])

    # 4) least-squares fit (fitlm)
    X = model_matrix(D)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    R["beta"] = beta
    R["max_abs_residual"] = float(np.max(np.abs(y - X @ beta)))

    def fhat(x1, x2):
        return beta[0] + beta[1] * x1 + beta[2] * x2 + beta[3] * x1 * x2
    R["fhat"] = fhat

    # 5) minimum of the metamodel (grid search) and stationary point
    t = np.linspace(LO, HI, grid_n)
    G1, G2 = np.meshgrid(t, t)
    FH, F = fhat(G1, G2), goldstein_price(G1, G2)
    R["G1"], R["G2"], R["FH"], R["F"] = G1, G2, FH, F
    k = int(np.argmin(FH))
    R["meta_min_x"] = (float(G1.flat[k]), float(G2.flat[k]))
    R["meta_min"] = float(FH.flat[k])
    R["saddle_x"] = (float(-beta[2] / beta[3]), float(-beta[1] / beta[3]))
    R["saddle_val"] = float(fhat(*R["saddle_x"]))

    # true minimum: best grid point, then local search from 21 starts
    k2 = int(np.argmin(F))
    starts = [(G1.flat[k2], G2.flat[k2])] + [tuple(p) for p in np.random.default_rng(3).uniform(LO, HI, (20, 2))]
    best = min((minimize(lambda z: goldstein_price(*z), x0=s, method="L-BFGS-B",
                         bounds=[(LO, HI), (LO, HI)]) for s in starts), key=lambda r: r.fun)
    R["true_min_x"] = (float(best.x[0]), float(best.x[1]))
    R["true_min"] = float(best.fun)
    R["fhat_at_true_min"] = float(fhat(*R["true_min_x"]))
    R["F_max"] = float(F.max())
    return R


def run_computation():
    R = compute()
    D, y = R["D"], R["y"]
    np.savetxt(OUT / "q1_design_points.csv", np.column_stack([np.arange(1, len(D) + 1), D, y]),
               delimiter=",", header="run,x1,x2,f", comments="", fmt=["%d", "%.4f", "%.4f", "%.6g"])
    print("D-optimal design: det(X^T X) = {:.6g}".format(R["det"]))
    for p, n in zip(R["points"], R["counts"]):
        print("  point ({:+.0f}, {:+.0f}) used {} times".format(p[0], p[1], n))
    print("det for 5x5 grid = {:.6g}, median det for random designs = {:.6g}".format(
        R["det_grid"], R["det_random_median"]))
    print("beta =", np.round(R["beta"], 4), " max |residual| =", R["max_abs_residual"])
    print("metamodel minimum: f_hat = {:.6g} at {}".format(R["meta_min"], R["meta_min_x"]))
    print("stationary point of f_hat (saddle): ({:.4f}, {:.4f}), value {:.6g}".format(*R["saddle_x"], R["saddle_val"]))
    print("true minimum: f = {:.6f} at ({:.6f}, {:.6f})".format(R["true_min"], *R["true_min_x"]))
    print("f_hat at true minimum = {:.6g};  max f on grid = {:.6g}".format(R["fhat_at_true_min"], R["F_max"]))
    return R


# ---------------------------------------------------------------------------
# Part 2: figure
# ---------------------------------------------------------------------------
# Plot settings (text sizes 9 / 8 / 7 pt at a final width of about 16 cm)
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def make_figure(R):
    G1, G2, F, FH = R["G1"], R["G2"], R["F"], R["FH"]
    pts, counts = R["points"], R["counts"]
    small = plt.rcParams["legend.fontsize"]

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), sharey=True, layout="constrained")
    zlo = np.floor(np.log10(F.min()) * 2) / 2
    zhi = np.ceil(np.log10(max(F.max(), FH.max())) * 2) / 2
    zlevels = np.linspace(zlo, zhi, 25)
    titles = ["True function: min $f=3$ at $(0,-1)$",
              "Metamodel: min $\\hat f$ = {:,.0f} at $({:g},{:g})$".format(R["meta_min"], *R["meta_min_x"])]

    for ax, Z, title, letter in zip(axes, [F, FH], titles, "ab"):
        cs = ax.contourf(G1, G2, np.log10(Z), levels=zlevels, cmap="viridis")
        ax.plot([LO, HI, HI, LO, LO], [LO, LO, HI, HI, LO], color="black", lw=0.8)   # the box
        ax.scatter(pts[:, 0], pts[:, 1], s=34, facecolor="white", edgecolor="black",
                   lw=0.8, zorder=3, clip_on=False)                                   # design points
        ax.scatter(*R["true_min_x"], marker="*", s=110, facecolor="white",
                   edgecolor="black", lw=0.7, zorder=4)                               # true minimum
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-2.4, 2.4)
        ax.set_aspect("equal")
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_xlabel("$x_1$")
        ax.set_title(title)
        ax.text(-0.16, 1.0, letter, transform=ax.transAxes, fontweight="bold",
                va="bottom", ha="right", fontsize=plt.rcParams["axes.titlesize"])
    axes[0].set_ylabel("$x_2$")

    # panel a: number of points at each corner, label of the true minimum
    for p, n in zip(pts, counts):
        off = (-8 * np.sign(p[0]), -8 * np.sign(p[1]))
        axes[0].annotate("×{}".format(n), p, xytext=off, textcoords="offset points",
                         ha="left" if p[0] < 0 else "right", va="bottom" if p[1] < 0 else "top",
                         fontsize=small,
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    axes[0].annotate("true min", R["true_min_x"], xytext=(7, -2), textcoords="offset points",
                     ha="left", va="top", color="white", fontsize=small)

    # panel b: metamodel minimum and true minimum
    mx, my = R["meta_min_x"]
    axes[1].scatter(mx, my, marker="D", s=60, facecolor="#e66101", edgecolor="black",
                    lw=0.7, zorder=5, clip_on=False)
    axes[1].annotate("metamodel min", (mx, my), xytext=(-8 * np.sign(mx), -9 * np.sign(my)),
                     textcoords="offset points", ha="left" if mx < 0 else "right",
                     va="bottom" if my < 0 else "top", fontsize=small,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    axes[1].annotate("true min", R["true_min_x"], xytext=(7, -2), textcoords="offset points",
                     ha="left", va="top", color="black", fontsize=small)

    cb = fig.colorbar(cs, ax=axes, shrink=0.82, pad=0.02)
    cb.set_label("$\\log_{10}$ of function value")
    cb.set_ticks(np.arange(np.ceil(zlo), zhi + 0.01, 1))
    return fig


# ---------------------------------------------------------------------------
# Main: computation, then figure
# ---------------------------------------------------------------------------
def main():
    R = run_computation()
    fig = make_figure(R)
    # Figure 1 of the report
    fig.savefig(OUT / "q1_goldstein_price_doptimal.png")
    plt.close(fig)
    print("saved", OUT / "q1_goldstein_price_doptimal.png")
    return R


if __name__ == "__main__":
    RESULTS = main()
