from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Part 1: computation
# ---------------------------------------------------------------------------
OUT = Path(__file__).resolve().parent
ALPHA = 0.05

# factor name, unit, level values
FACTORS = {
    "A": ("Heat-treatment temp.", "°C", [820, 860, 900]),
    "B": ("Holding time", "min", [20, 40, 60]),
    "C": ("Quench-bath temp.", "°C", [20, 40, 60]),
    "D": ("Tempering time", "min", [30, 60, 90]),
}

# L9(3^4) orthogonal array: columns A, B, C, D (levels 1, 2, 3)
L9 = np.array([
    [1, 1, 1, 1],
    [1, 2, 2, 2],
    [1, 3, 3, 3],
    [2, 1, 2, 3],
    [2, 2, 3, 1],
    [2, 3, 1, 2],
    [3, 1, 3, 2],
    [3, 2, 1, 3],
    [3, 3, 2, 1],
])

# tensile strength (MPa): one row per setting, columns = ingot 1, 2, 3
Y = np.array([
    [378.5, 380.2, 373.3],
    [424.4, 417.8, 420.6],
    [392.1, 399.0, 406.6],
    [432.6, 420.8, 416.0],
    [429.0, 426.6, 421.6],
    [417.3, 419.2, 410.5],
    [419.7, 429.2, 427.6],
    [447.4, 434.2, 444.0],
    [457.7, 449.1, 452.9],
])


def compute():
    n_set, n_rep = Y.shape
    N = Y.size                                  # 27 observations
    k = len(FACTORS)                            # 4 factors
    q = 3                                       # levels per factor

    # (a) number of settings
    R = dict(n_L9=n_set, n_full=q ** k, n_rep=n_rep, N=N, N_full=q ** k * n_rep)

    # (b) grand mean and level means (each level: 3 settings x 3 repeats = 9 values)
    grand = Y.mean()
    level_means = {f: np.array([Y[L9[:, j] == lev].mean() for lev in (1, 2, 3)])
                   for j, f in enumerate(FACTORS)}
    n_level = N // q                            # 9 observations per level
    R.update(grand=grand, level_means=level_means, setting_means=Y.mean(axis=1), n_level=n_level)

    # (c) additive ANOVA
    SS = {f: n_level * np.sum((level_means[f] - grand) ** 2) for f in FACTORS}
    SS_T = np.sum((Y - grand) ** 2)
    SS_E = SS_T - sum(SS.values())
    df = {f: q - 1 for f in FACTORS}
    df_T = N - 1
    df_E = df_T - sum(df.values())
    MS = {f: SS[f] / df[f] for f in FACTORS}
    MS_E = SS_E / df_E
    F = {f: MS[f] / MS_E for f in FACTORS}
    p = {f: stats.f.sf(F[f], df[f], df_E) for f in FACTORS}
    F_crit = stats.f.ppf(1 - ALPHA, q - 1, df_E)
    contrib = {f: 100 * SS[f] / SS_T for f in FACTORS}
    SS_within = np.sum((Y - Y.mean(axis=1, keepdims=True)) ** 2)   # variation between repeats
    R.update(SS=SS, SS_T=SS_T, SS_E=SS_E, SS_within=SS_within, df=df, df_T=df_T, df_E=df_E,
             MS=MS, MS_E=MS_E, F=F, p=p, F_crit=F_crit, contrib=contrib,
             contrib_E=100 * SS_E / SS_T,
             ranking=sorted(FACTORS, key=lambda f: -contrib[f]))

    # (d) best levels and additive prediction (Lecture 2: y_hat = y_bar + sum(level mean - y_bar))
    best = {f: int(np.argmax(level_means[f])) + 1 for f in FACTORS}
    y_hat = grand + sum(level_means[f][best[f] - 1] - grand for f in FACTORS)
    signif = [f for f in FACTORS if p[f] < ALPHA]
    y_hat_signif = grand + sum(level_means[f][best[f] - 1] - grand for f in signif)
    best_row = np.array([best[f] for f in FACTORS])
    in_L9 = bool(np.any(np.all(L9 == best_row, axis=1)))
    R.update(best=best, y_hat=y_hat, signif=signif, y_hat_signif=y_hat_signif, best_in_L9=in_L9,
             best_setting_observed=int(np.argmax(Y.mean(axis=1))) + 1)

    # check with the larger-is-better S/N ratio of each setting: -10 log10(mean(1 / y^2))
    sn = -10 * np.log10(np.mean(1.0 / Y ** 2, axis=1))
    sn_level_means = {f: np.array([sn[L9[:, j] == lev].mean() for lev in (1, 2, 3)])
                      for j, f in enumerate(FACTORS)}
    R.update(sn=sn, sn_level_means=sn_level_means,
             sn_best={f: int(np.argmax(sn_level_means[f])) + 1 for f in FACTORS})
    return R


def run_computation():
    R = compute()
    names = list(FACTORS)

    print("(a) L9 settings: {}   full factorial 3^4: {}   ratio {:.1f} %".format(
        R["n_L9"], R["n_full"], 100 * R["n_L9"] / R["n_full"]))
    print("    with {} repeats: {} runs instead of {}".format(R["n_rep"], R["N"], R["N_full"]))

    print("\n(b) grand mean = {:.3f} MPa".format(R["grand"]))
    print("    setting means:", np.round(R["setting_means"], 3))
    print("    level means (MPa):")
    for f in names:
        print("      {}: {}".format(f, "  ".join("{:.3f}".format(v) for v in R["level_means"][f])))

    print("\n(c) ANOVA table (alpha = {}, F_crit(2, {}) = {:.3f})".format(ALPHA, R["df_E"], R["F_crit"]))
    print("    {:7s} {:>10s} {:>4s} {:>10s} {:>8s} {:>10s} {:>9s}".format("Source", "SS", "df", "MS", "F", "p", "contr.%"))
    for f in names:
        print("    {:7s} {:10.3f} {:4d} {:10.3f} {:8.2f} {:10.2e} {:9.2f}".format(
            f, R["SS"][f], R["df"][f], R["MS"][f], R["F"][f], R["p"][f], R["contrib"][f]))
    print("    {:7s} {:10.3f} {:4d} {:10.3f} {:>8s} {:>10s} {:9.2f}".format(
        "Error", R["SS_E"], R["df_E"], R["MS_E"], "", "", R["contrib_E"]))
    print("    {:7s} {:10.3f} {:4d}".format("Total", R["SS_T"], R["df_T"]))
    print("    SS_error = SS between repeats inside the settings: {:.3f}".format(R["SS_within"]))
    print("    significant factors (p < {}): {}".format(ALPHA, ", ".join(R["signif"])))
    print("    ranking by contribution:", " > ".join(R["ranking"]))

    print("\n(d) best levels:", "".join("{}{}".format(f, R["best"][f]) for f in names),
          "=", ", ".join("{} {} {}".format(FACTORS[f][0], FACTORS[f][2][R["best"][f] - 1], FACTORS[f][1]) for f in names))
    print("    predicted mean strength (all 4 factors) = {:.3f} MPa".format(R["y_hat"]))
    print("    predicted mean strength (significant factors only) = {:.3f} MPa".format(R["y_hat_signif"]))
    print("    best combination is in the L9: {};  best observed setting: {} ({:.3f} MPa)".format(
        R["best_in_L9"], R["best_setting_observed"], R["setting_means"].max()))
    print("    S/N ratio (larger is better) of the settings:", np.round(R["sn"], 3))
    print("    best levels by S/N ratio:", "".join("{}{}".format(f, R["sn_best"][f]) for f in names))

    # tables as CSV
    with open(OUT / "q3_level_means.csv", "w", encoding="utf-8") as fh:
        fh.write("factor,variable,level_1,level_2,level_3,mean_1,mean_2,mean_3,best_level\n")
        for f in names:
            v = FACTORS[f][2]
            m = R["level_means"][f]
            fh.write("{},{} ({}),{},{},{},{:.3f},{:.3f},{:.3f},{}\n".format(
                f, FACTORS[f][0], FACTORS[f][1], *v, *m, R["best"][f]))
    with open(OUT / "q3_anova_table.csv", "w", encoding="utf-8") as fh:
        fh.write("source,SS,df,MS,F,p,contribution_percent\n")
        for f in names:
            fh.write("{},{:.4f},{},{:.4f},{:.4f},{:.4g},{:.3f}\n".format(
                f, R["SS"][f], R["df"][f], R["MS"][f], R["F"][f], R["p"][f], R["contrib"][f]))
        fh.write("Error,{:.4f},{},{:.4f},,,{:.3f}\n".format(R["SS_E"], R["df_E"], R["MS_E"], R["contrib_E"]))
        fh.write("Total,{:.4f},{},,,,100\n".format(R["SS_T"], R["df_T"]))
    return R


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

C_LINE = "#2166ac"    # level means
C_BEST = "#e66101"    # best level
C_NS = "0.6"          # not significant factor
C_ERR = "0.82"        # error


def p_text(p):
    return "p < 0.001" if p < 0.001 else "p = {:.2f}".format(p)


def figure_main_effects(R):
    """Level means of each factor with 95 % confidence intervals (from MS_error)."""
    half = stats.t.ppf(0.975, R["df_E"]) * np.sqrt(R["MS_E"] / R["n_level"])
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.4), sharey=True, layout="constrained")
    for ax, f, letter in zip(axes.ravel(), FACTORS, "abcd"):
        name, unit, values = FACTORS[f]
        m = R["level_means"][f]
        x = np.arange(1, 4)
        signif = R["p"][f] < ALPHA
        color = C_LINE if signif else C_NS
        ax.axhline(R["grand"], color="0.4", lw=0.8, ls="--", zorder=1)
        ax.errorbar(x, m, yerr=half, color=color, lw=1.4, marker="o", ms=5, capsize=3,
                    mfc="white", mec=color, zorder=3)
        b = R["best"][f]
        ax.plot(b, m[b - 1], "o", ms=7, color=C_BEST, mec="black", mew=0.6, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(["{}\n(level {})".format(v, i) for i, v in enumerate(values, 1)])
        ax.set_xlim(0.6, 3.4)
        ax.set_xlabel("{} ({})".format(name, unit))
        ax.set_title("{}: F = {:.2f}, {}".format(f, R["F"][f], p_text(R["p"][f])))
        ax.text(-0.1, 1.02, letter, transform=ax.transAxes, fontweight="bold",
                ha="right", va="bottom", fontsize=plt.rcParams["axes.titlesize"])
    for ax in axes[:, 0]:
        ax.set_ylabel("mean strength (MPa)")
    axes[0, 0].text(0.65, R["grand"] + 1.0, "grand mean {:.1f}".format(R["grand"]), ha="left",
                    va="bottom", fontsize=plt.rcParams["legend.fontsize"], color="0.3")
    return fig


def figure_contributions(R):
    """Percentage contribution SS / SS_total for each factor and the error."""
    names = R["ranking"] + ["Error"]
    vals = [R["contrib"][f] for f in R["ranking"]] + [R["contrib_E"]]
    colors = [C_LINE if R["p"][f] < ALPHA else C_NS for f in R["ranking"]] + [C_ERR]
    labels = ["{} ({})".format(f, FACTORS[f][0].lower()) for f in R["ranking"]] + ["Error"]
    fig, ax = plt.subplots(figsize=(6.2, 2.1), layout="constrained")
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.8, yi, "{:.1f} %".format(v), va="center", fontsize=plt.rcParams["legend.fontsize"])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("contribution to total variation, SS / SS$_{total}$ (%)")
    ax.set_title("A dominates; B and C are similar; D is negligible (grey: not significant)")
    return fig


# ---------------------------------------------------------------------------
# Main: computation, then figures
# ---------------------------------------------------------------------------
def main():
    R = run_computation()

    fig1 = figure_main_effects(R)
    # Figure 4 of the report
    fig1.savefig(OUT / "q3_main_effects.png")

    fig2 = figure_contributions(R)
    # Figure 5 of the report
    fig2.savefig(OUT / "q3_contributions.png")
    print("saved", OUT / "q3_main_effects.png", "and", OUT / "q3_contributions.png")
    return R, fig1, fig2


if __name__ == "__main__":
    RESULTS, FIG1, FIG2 = main()
