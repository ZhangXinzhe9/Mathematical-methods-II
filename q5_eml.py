from decimal import Decimal, getcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Patch

# ---------------------------------------------------------------------------
# Part 1: computation
# ---------------------------------------------------------------------------
OUT = Path(__file__).resolve().parent
ONE, X = "1", "x"                       # the two kinds of leaves


# --- the EML function and the tree ---
def eml(a, b):
    """E(a, b) = exp(a) - ln(b)  (works for real and complex numpy values)."""
    return np.exp(a) - np.log(b)


def E(a, b):
    """An EML node of the expression tree: (first argument, second argument)."""
    return ("E", a, b)


def exp_tree(t):
    """e^t = E(t, 1)."""
    return E(t, ONE)


def ln_tree(t):
    """ln t = E(1, E(E(1, t), 1))."""
    return E(ONE, E(E(ONE, t), ONE))


STEP1 = exp_tree(X)                     # e^x
STEP2 = E(STEP1, X)                     # z = e^(e^x) - ln x
F_TREE = ln_tree(STEP2)                 # f(x) = ln z


def to_string(t):
    return t if isinstance(t, str) else "E({},{})".format(to_string(t[1]), to_string(t[2]))


def to_postfix(t):
    return [t] if isinstance(t, str) else to_postfix(t[1]) + to_postfix(t[2]) + ["E"]


def evaluate(t, x):
    if t == ONE:
        return np.ones_like(x)
    if t == X:
        return x
    return eml(evaluate(t[1], x), evaluate(t[2], x))


def count(t):
    """(number of E nodes, number of leaves, depth in E nodes)."""
    if isinstance(t, str):
        return 0, 1, 0
    n1, l1, d1 = count(t[1])
    n2, l2, d2 = count(t[2])
    return n1 + n2 + 1, l1 + l2, max(d1, d2) + 1


# The five E nodes from the bottom (closest to x) to the root, with what each one computes
NODES = [
    ("N1", STEP1, "E(x,1)", "e^x"),
    ("N2", STEP2, "E(N1,x)", "z = e^(e^x) - ln x"),
    ("N3", F_TREE[2][1], "E(1,N2)", "e - ln z"),
    ("N4", F_TREE[2], "E(N3,1)", "e^e / z"),
    ("N5", F_TREE, "E(1,N4)", "ln z = f(x)"),
]


# --- reference values ---
def f_direct(x):
    return np.log(np.exp(np.exp(x)) - np.log(x))


def f_reference(x, digits=50):
    """f(x) with 50 significant digits (module decimal), for the error check."""
    getcontext().prec = digits
    d = Decimal(float(x))
    return float((d.exp().exp() - d.ln()).ln())


def compute(x_sample=0.5, x_max=6.5, n_check=400):
    nodes, leaves, depth = count(F_TREE)
    xs = np.array([x_sample])
    node_values = [(name, form, meaning, float(evaluate(sub, xs)[0])) for name, sub, form, meaning in NODES]

    x = np.linspace(0.01, x_max, n_check)
    f_eml = evaluate(F_TREE, x)
    f_dir = f_direct(x)
    f_ref = np.array([f_reference(v) for v in x])
    f_cplx = evaluate(F_TREE, x.astype(complex))           # the lecture defines E on the complex numbers
    return dict(string=to_string(F_TREE), postfix=to_postfix(F_TREE), nodes=nodes, leaves=leaves, depth=depth,
                x_sample=x_sample, node_values=node_values, f_sample=float(f_direct(xs)[0]),
                x=x, f_eml=f_eml, f_dir=f_dir, f_ref=f_ref,
                rel_eml=np.abs(f_eml - f_ref) / np.abs(f_ref), rel_dir=np.abs(f_dir - f_ref) / np.abs(f_ref),
                max_imag=float(np.abs(f_cplx.imag).max()),
                x_overflow=float(np.log(np.log(np.finfo(float).max))))


def run_computation():
    r = compute()
    print("f(x) = " + r["string"])
    print("postfix: " + " ".join(r["postfix"]) + "   ({} symbols)".format(len(r["postfix"])))
    print("E nodes: {}, leaves: {}, depth: {}".format(r["nodes"], r["leaves"], r["depth"]))

    print("\nnode values at x = {}".format(r["x_sample"]))
    for name, form, meaning, value in r["node_values"]:
        print("  {:3s} {:9s} {:22s} {: .6f}".format(name, form, meaning, value))
    print("  direct formula f({}) = {:.6f}".format(r["x_sample"], r["f_sample"]))

    print("\ncheck on {} points in [{:.2f}, {:.2f}]:".format(len(r["x"]), r["x"][0], r["x"][-1]))
    print("  max relative error, EML tree vs 50-digit reference: {:.1e}".format(r["rel_eml"].max()))
    print("  max relative error, direct formula vs reference:    {:.1e}".format(r["rel_dir"].max()))
    print("  max |imaginary part| with complex arithmetic:       {:.1e}".format(r["max_imag"]))
    print("  e^(e^x) overflows in double precision for x > {:.3f}".format(r["x_overflow"]))

    np.savetxt(OUT / "q5_check.csv", np.column_stack([r["x"], r["f_eml"], r["f_dir"], r["f_ref"], r["rel_eml"]]),
               delimiter=",", header="x,f_eml_tree,f_direct,f_reference_50digits,relative_error_eml",
               comments="", fmt="%.17g")
    return r


# ---------------------------------------------------------------------------
# Part 2: figures
# ---------------------------------------------------------------------------
# Plot settings (text sizes 9 / 8 / 7 pt at a final width of about 12 cm)
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})

Z_FILL, Z_EDGE = "#c6dbef", "#2166ac"       # nodes of z = E(E(x,1),x)
L_FILL, L_EDGE = "#fdd0a2", "#d94801"       # nodes of the ln block E(1,E(E(1,.),1))
LEAF_EDGE = "0.35"
R_NODE, R_LEAF = 0.27, 0.22

# what each E node computes, and on which side of the node the text goes
ANNOTATION = {
    "N1": (r"N1: $e^{x}$", "left"),
    "N2": (r"N2: $z=e^{e^{x}}-\ln x$", "right"),
    "N3": (r"N3: $e-\ln z$", "left"),
    "N4": (r"N4: $e^{e}/z$", "right"),
    "N5": (r"N5: $\ln z=f(x)$", "right"),
}


def layout(tree, x=0.0, depth=0, out=None):
    """Positions of all nodes: the first argument goes one step left, the second one step right."""
    out = [] if out is None else out
    out.append((tree, x, depth))
    if not isinstance(tree, str):
        layout(tree[1], x - 1, depth + 1, out)
        layout(tree[2], x + 1, depth + 1, out)
    return out


def node_names():
    """Map id(subtree) -> 'N1'..'N5' (from NODES)."""
    return {id(sub): name for name, sub, _, _ in NODES}


def figure_tree():
    pos = layout(F_TREE)
    names = node_names()
    fig, ax = plt.subplots(figsize=(4.6, 3.7), layout="constrained")

    # edges from the border of a node to the border of its child (all edges are at 45 degrees)
    s = 0.5 ** 0.5
    for t, x, d in pos:
        if isinstance(t, str):
            continue
        for child, dx in ((t[1], -1), (t[2], +1)):
            r_child = 1.3 * R_LEAF if isinstance(child, str) else R_NODE
            ax.plot([x + dx * R_NODE * s, x + dx * (1 - r_child * s)], [d + R_NODE * s, d + 1 - r_child * s],
                    color="0.45", lw=1.0, zorder=1)

    for t, x, d in pos:
        if isinstance(t, str):
            box = FancyBboxPatch((x - R_LEAF, d - R_LEAF), 2 * R_LEAF, 2 * R_LEAF,
                                 boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=LEAF_EDGE, lw=0.9, zorder=2)
            ax.add_patch(box)
            ax.text(x, d, "$x$" if t == X else "1", ha="center", va="center", zorder=3)
            continue
        name = names[id(t)]
        fill, edge = (Z_FILL, Z_EDGE) if name in ("N1", "N2") else (L_FILL, L_EDGE)
        ax.add_patch(Circle((x, d), R_NODE, fc=fill, ec=edge, lw=1.2, zorder=2))
        ax.text(x, d, "E", ha="center", va="center", fontweight="bold", zorder=3)
        text, side = ANNOTATION[name]
        off = R_NODE + 0.1
        ax.text(x + off if side == "right" else x - off, d, text, ha="left" if side == "right" else "right",
                va="center", fontsize=plt.rcParams["legend.fontsize"], color=edge, zorder=3)

    ax.legend(handles=[Patch(fc=Z_FILL, ec=Z_EDGE, label=r"$z=E(E(x,1),\,x)$"),
                       Patch(fc=L_FILL, ec=L_EDGE, label=r"$\ln z=E(1,E(E(1,z),1))$")],
              loc="lower right", handlelength=1.2)
    ax.set_xlim(-2.9, 4.6)
    ax.set_ylim(5.45, -0.45)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


# ---------------------------------------------------------------------------
# Main: computation, then figures
# ---------------------------------------------------------------------------
def main():
    res = run_computation()
    fig = figure_tree()
    # Figure 8 of the report
    fig.savefig(OUT / "q5_eml_tree.png")
    plt.close(fig)
    print("\nsaved q5_eml_tree.png in", OUT)
    return res


if __name__ == "__main__":
    RESULTS = main()
