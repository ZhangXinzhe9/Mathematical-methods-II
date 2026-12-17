import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------------------
# Part 1: computation
# ---------------------------------------------------------------------------
OUT = Path(__file__).resolve().parent
LO, HI = 0.0, 20.0
N0, N_ITER = 5, 45                                 # 5 initial points + 45 sequential points
X_CAND = np.linspace(LO, HI, 4001)                 # candidate points (step 0.005)
EI_TOL = 1e-3                                      # "EI is zero everywhere" if max EI < EI_TOL


def f(x):
    return 25 * np.cos(0.5 * x ** 2) + 10 * np.sin(4 * x)


def true_minimum():
    """Global minimum of f on [0, 20]: dense grid, then a local search at every grid minimum."""
    xd = np.linspace(LO, HI, 2_000_001)
    fd = f(xd)
    idx = np.where((fd[1:-1] < fd[:-2]) & (fd[1:-1] < fd[2:]))[0] + 1
    best = min((minimize_scalar(f, bounds=(xd[i - 1], xd[i + 1]), method="bounded",
                                options=dict(xatol=1e-10)) for i in idx), key=lambda r: r.fun)
    return float(best.x), float(best.fun), len(idx)


def lowest_minima(k=3):
    """The k lowest local minima of f on [0, 20], found in the same way as in true_minimum()."""
    xd = np.linspace(LO, HI, 2_000_001)
    fd = f(xd)
    idx = np.where((fd[1:-1] < fd[:-2]) & (fd[1:-1] < fd[2:]))[0] + 1
    mins = [minimize_scalar(f, bounds=(xd[i - 1], xd[i + 1]), method="bounded", options=dict(xatol=1e-10))
            for i in idx]
    mins.sort(key=lambda r: r.fun)
    return [(float(r.x), float(r.fun)) for r in mins[:k]]


def fit_gp(X, y):
    """Zero-mean GP, kernel sigma^2 * exp(-(x-x')^2 / theta^2); hyperparameters by NMLL.
    (sklearn's RBF is exp(-d^2 / (2 l^2)), so theta^2 = 2 l^2.)"""
    kernel = C(1.0, (1e-3, 1e4)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, n_restarts_optimizer=10, random_state=0)
    return gp.fit(np.asarray(X).reshape(-1, 1), y)


def ei_lecture(mu, s, f_star):
    """Expected improvement as defined in the lecture (Lecture 1, Bayesian optimisation)."""
    return np.maximum(f_star - (mu - s), 0.0)


def ei_standard(mu, s, f_star):
    """Standard (Gaussian) expected improvement, used only for comparison."""
    s = np.maximum(s, 1e-12)
    z = (f_star - mu) / s
    return (f_star - mu) * norm.cdf(z) + s * norm.pdf(z)


def next_point(gp, X, y, rule="lecture"):
    """Return the next sample point, the type of the step, mu, s and EI on the candidates."""
    mu, s = gp.predict(X_CAND.reshape(-1, 1), return_std=True)
    if rule == "lecture":
        f_star = gp.predict(np.asarray(X).reshape(-1, 1)).min()
        ei = ei_lecture(mu, s, f_star)
        if ei.max() >= EI_TOL:
            return X_CAND[np.argmax(ei)], "EI", mu, s, ei
        return X_CAND[np.argmax(s)], "explore", mu, s, ei      # Lecture 1: argmax sigma(x)
    ei = ei_standard(mu, s, y.min())
    return X_CAND[np.argmax(ei)], "EI", mu, s, ei


def sequential_sampling(seed=0, rule="lecture", n0=N0, n_iter=N_ITER):
    rng = np.random.default_rng(seed)
    X = rng.uniform(LO, HI, n0)
    y = f(X)
    steps, max_ei, theta2, sigma2 = ["initial"] * n0, [np.nan] * n0, [np.nan] * n0, [np.nan] * n0
    for _ in range(n_iter):
        gp = fit_gp(X, y)
        x_new, step, mu, s, ei = next_point(gp, X, y, rule)
        X, y = np.append(X, x_new), np.append(y, f(x_new))
        steps.append(step)
        max_ei.append(float(ei.max()))
        theta2.append(float(2 * gp.kernel_.k2.length_scale ** 2))
        sigma2.append(float(gp.kernel_.k1.constant_value))
    return dict(X=X, y=y, step=np.array(steps), max_ei=np.array(max_ei),
                theta2=np.array(theta2), sigma2=np.array(sigma2))


def random_sampling(seed=0, n=N0 + N_ITER):
    rng = np.random.default_rng(seed)
    X = rng.uniform(LO, HI, n)
    return dict(X=X, y=f(X))


def compare_methods(n_seeds=20):
    """Best-so-far value after each evaluation, for n_seeds different random starts."""
    curves = {"lecture": [], "standard": [], "random": []}
    best_x = {"lecture": [], "standard": [], "random": []}
    for seed in range(n_seeds):
        runs = {"lecture": sequential_sampling(seed, "lecture"),
                "standard": sequential_sampling(seed, "standard"),
                "random": random_sampling(seed)}
        for name, r in runs.items():
            curves[name].append(np.minimum.accumulate(r["y"]))
            best_x[name].append(r["X"][np.argmin(r["y"])])
        print("  seed {:2d}: best f  lecture {:8.3f}  standard {:8.3f}  random {:8.3f}".format(
            seed, *(curves[k][-1][-1] for k in ("lecture", "standard", "random"))))
    return {k: np.array(v) for k, v in curves.items()}, {k: np.array(v) for k, v in best_x.items()}


def run_computation(n_seeds=20):
    x_min, f_min, n_loc = true_minimum()
    print("True minimum: f = {:.4f} at x = {:.4f}  ({} local minima in [0, 20])".format(f_min, x_min, n_loc))
    print("Three lowest local minima:", ", ".join(
        "f = {:.3f} at x = {:.3f}".format(fv, xv) for xv, fv in lowest_minima()))

    # one run of the algorithm (seed 0)
    run = sequential_sampling(seed=0, rule="lecture")
    X, y = run["X"], run["y"]
    best_so_far = np.minimum.accumulate(y)
    np.savetxt(OUT / "q2_history.csv",
               np.column_stack([np.arange(1, len(X) + 1), X, y, best_so_far]),
               delimiter=",", header="evaluation,x,f(x),best_so_far", comments="", fmt=["%d", "%.4f", "%.4f", "%.4f"])
    print("\nRun with seed 0 (lecture EI):")
    for i, (xi, yi, st, mei, b) in enumerate(zip(X, y, run["step"], run["max_ei"], best_so_far), 1):
        print("  {:2d}  x = {:7.3f}  f = {:8.3f}  {:8s}  max EI = {:7.3f}  best = {:8.3f}".format(i, xi, yi, st, mei, b))
    k = int(np.argmin(y))
    print("Best point found: f = {:.4f} at x = {:.4f} (evaluation {})".format(y[k], X[k], k + 1))
    print("EI steps: {}, exploration steps: {}".format(np.sum(run["step"] == "EI"), np.sum(run["step"] == "explore")))
    print("Final GP: sigma^2 = {:.1f}, theta^2 = {:.4f}".format(run["sigma2"][-1], run["theta2"][-1]))

    # comparison over several random starts
    print("\nComparison over {} random starts (50 evaluations each):".format(n_seeds))
    curves, best_x = compare_methods(n_seeds)
    for name in ("lecture", "standard", "random"):
        final = curves[name][:, -1]
        gap = final - f_min
        print("  {:8s}: median best f = {:8.3f}, best f within 0.1 of f_min in {:2d}/{} runs, "
              "best x within 0.05 of x_min in {:2d}/{} runs".format(
                  name, np.median(final), int(np.sum(gap < 0.1)), n_seeds,
                  int(np.sum(np.abs(best_x[name] - x_min) < 0.05)), n_seeds))
    np.savez(OUT / "q2_results.npz", x_min=x_min, f_min=f_min, **{"run_" + k: v for k, v in run.items()},
             **{"curve_" + k: v for k, v in curves.items()}, **{"bestx_" + k: v for k, v in best_x.items()})
    return dict(x_min=x_min, f_min=f_min, run=run, curves=curves, best_x=best_x)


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

C_TRUE = "0.6"        # true function
C_GP = "#2166ac"      # GP mean (and the lecture method in panel b)
C_BAND = "#92c5de"    # GP mean +- 2 std
C_EI = "#e66101"      # EI steps
C_EXP = "#5e3c99"     # exploration steps
C_STD = "0.15"        # standard EI (comparison)
C_RAND = "0.6"        # random sampling (comparison)


def panel_letter(ax, letter):
    ax.text(-0.07, 1.0, letter, transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="right", fontsize=plt.rcParams["axes.titlesize"])


def figure_one_step(run):
    """GP on the 5 initial points (top) and the lecture EI with its maximum (bottom)."""
    xc = X_CAND
    X0, y0 = run["X"][:N0], run["y"][:N0]
    gp = fit_gp(X0, y0)
    x_new, _, mu, s, ei = next_point(gp, X0, y0, "lecture")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 4.0), sharex=True,
                                 height_ratios=[2, 1], layout="constrained")
    a1.fill_between(xc, mu - 2 * s, mu + 2 * s, color=C_BAND, alpha=0.45, lw=0,
                    label="GP mean $\\pm$ 2 std")
    a1.plot(xc, f(xc), color=C_TRUE, lw=0.6, label="true $f(x)$")
    a1.plot(xc, mu, color=C_GP, lw=1.4, label="GP mean $\\mu(x)$")
    a1.scatter(X0, y0, s=30, facecolor="white", edgecolor="black", lw=0.8, zorder=4,
               label="5 initial points")
    a1.axvline(x_new, color=C_EI, lw=0.9, ls="--")
    a1.scatter([x_new], [f(x_new)], s=34, color=C_EI, edgecolor="black", lw=0.6, zorder=5,
               label="next point")
    a1.set_ylim(-70, 95)
    a1.set_ylabel("$f(x)$")
    a1.set_title("Step 1: GP fitted on the 5 random starting points")
    a1.legend(loc="upper center", ncol=5, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    panel_letter(a1, "a")

    a2.fill_between(xc, 0, ei, color=C_EI, alpha=0.25, lw=0)
    a2.plot(xc, ei, color=C_EI, lw=1.2)
    a2.axvline(x_new, color=C_EI, lw=0.9, ls="--")
    a2.set_xlim(LO, HI)
    a2.set_ylim(0, ei.max() * 1.15)
    a2.set_xlabel("$x$")
    a2.set_ylabel("EI$(x)$")
    a2.set_title("Expected improvement (lecture definition): largest at $x$ = {:.2f}".format(x_new))
    panel_letter(a2, "b")
    return fig


def figure_result(run, curves, x_min, f_min):
    """(a) GP after all evaluations with the sample points, (b) best-so-far curves."""
    xc = X_CAND
    X, y, step = run["X"], run["y"], run["step"]
    gp = fit_gp(X, y)
    mu, s = gp.predict(xc.reshape(-1, 1), return_std=True)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 5.2), height_ratios=[1.25, 1],
                                 layout="constrained")
    a1.fill_between(xc, mu - 2 * s, mu + 2 * s, color=C_BAND, alpha=0.45, lw=0,
                    label="GP mean $\\pm$ 2 std")
    a1.plot(xc, f(xc), color=C_TRUE, lw=0.6, label="true $f(x)$")
    a1.plot(xc, mu, color=C_GP, lw=1.0, label="GP mean")
    for name, marker, color, label in [("initial", "o", "white", "initial point"),
                                       ("EI", "o", C_EI, "EI step"),
                                       ("explore", "^", C_EXP, "exploration step")]:
        m = step == name
        a1.scatter(X[m], y[m], marker=marker, s=24, facecolor=color, edgecolor="black",
                   lw=0.6, zorder=4, label="{} ({})".format(label, int(m.sum())))
    k = int(np.argmin(y))
    a1.scatter(X[k], y[k], marker="*", s=150, facecolor="#ffd92f", edgecolor="black", lw=0.7,
               zorder=6, label="best found")
    a1.scatter(x_min, f_min, marker="D", s=40, facecolor="none", edgecolor="black", lw=1.0,
               zorder=6, label="true minimum")
    a1.set_xlim(LO, HI)
    a1.set_ylim(-60, 92)
    a1.set_xlabel("$x$")
    a1.set_ylabel("$f(x)$")
    a1.set_title("After 50 evaluations: best $f$ = {:.3f} at $x$ = {:.3f}".format(y[k], X[k]))
    a1.legend(loc="upper center", ncol=4, handlelength=1.4, columnspacing=0.9, borderaxespad=0.2)
    panel_letter(a1, "a")

    n = np.arange(1, curves["lecture"].shape[1] + 1)
    for name, color, ls, label in [("random", C_RAND, "-", "random sampling"),
                                   ("standard", C_STD, "--", "GP + standard EI"),
                                   ("lecture", C_GP, "-", "GP + lecture EI (this answer)")]:
        c = curves[name]
        q25, med, q75 = np.percentile(c, [25, 50, 75], axis=0)
        if name != "standard":
            a2.fill_between(n, q25, q75, color=color, alpha=0.18, lw=0)
        a2.plot(n, med, color=color, ls=ls, lw=1.6 if name == "lecture" else 1.2, label=label)
    a2.axhline(f_min, color="black", lw=0.8, ls=":")
    a2.text(N0 + 0.8, f_min + 0.4, "true minimum {:.2f}".format(f_min), ha="left", va="bottom",
            fontsize=plt.rcParams["legend.fontsize"])
    # the first N0 points are random for every method, so the plot starts at evaluation N0
    top = max(np.percentile(curves[k][:, N0 - 1], 75) for k in curves) + 2
    a2.set_xlim(N0, n[-1])
    a2.set_ylim(f_min - 1.5, top)
    a2.set_xlabel("number of function evaluations")
    a2.set_ylabel("best $f$ found so far")
    a2.set_title("Median of {} random starts (band: 25–75 %); evaluations 1–{} are random".format(
        curves["lecture"].shape[0], N0))
    a2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86))
    panel_letter(a2, "b")
    return fig


# ---------------------------------------------------------------------------
# Main: computation, then figures
# ---------------------------------------------------------------------------
def main(n_seeds=20):
    results = run_computation(n_seeds)
    run, curves = results["run"], results["curves"]

    fig1 = figure_one_step(run)
    # Figure 2 of the report
    fig1.savefig(OUT / "q2_one_step.png")

    fig2 = figure_result(run, curves, results["x_min"], results["f_min"])
    # Figure 3 of the report
    fig2.savefig(OUT / "q2_result.png")
    print("saved", OUT / "q2_one_step.png", "and", OUT / "q2_result.png")
    return results, fig1, fig2


if __name__ == "__main__":
    RESULTS, FIG1, FIG2 = main()
