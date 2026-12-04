"""Eigenstate lower bound for Strang splitting (lower_bound_notes.pdf) on Heisenberg chains vs. exact error.

Usage: python lower_bound_sim.py [--n N] [--outer {A,B}]
  --n      chain length (default 8)
  --outer  which part takes the two half steps (default B):
           B -> S_h = e^{-ihB/2} e^{-ihA} e^{-ihB/2}   (as in the notes)
           A -> S_h = e^{-ihA/2} e^{-ihB} e^{-ihA/2}   (as in main.py's S_2(tau))
Plot labels follow main.py (t = T, tau = h).
A = odd bonds (1,2),(3,4),...; B = even bonds (2,3),(4,5),...
"""
import os, sys, argparse; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.linalg import expm, eigh, norm
from main import build_heisenberg_even_odd, MODELS
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def analyze(inner, outer, E, V, T, r):
    """Strang step S = e^{-ih outer/2} e^{-ih inner} e^{-ih outer/2}; (E, V) eigenpairs of H = inner + outer."""
    H = inner + outer; h = T / r
    S = expm(-0.5j*h*outer) @ expm(-1j*h*inner) @ expm(-0.5j*h*outer)
    Sr = np.linalg.matrix_power(S, r); UT = expm(-1j*T*H)
    true_err = norm(Sr - UT, 2)
    SV = S @ V; SrV = Sr @ V
    a1 = np.exp(1j*h*E) * np.einsum("ij,ij->j", V.conj(), SV)          # e^{ihE_j}<psi_j|S psi_j>
    lb = np.maximum(0, r*np.abs(a1-1) - r*(r-1)*(1-a1.real))           # boxed bound, per eigenstate
    state_err = norm(SrV - V*np.exp(-1j*T*E), axis=0)                  # ||(S^r-U)psi_j||, exact
    j = np.argmax(lb)
    return true_err, state_err.max(), lb[j], j, lb, state_err

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--outer", choices=["A", "B"], default="B")
args = ap.parse_args()
n, T, outer_name = args.n, 1.0, args.outer
inner_name = "B" if outer_name == "A" else "A"
suffix = "" if (n, outer_name) == (8, "B") else f"_n{n}_{outer_name}outer"
plots = os.path.join(HERE, "..", "Plots")
# Labels follow main.py's plots (t, tau, S_2(tau)). main.py's S_2 has A outside; flag the other order in titles.
order_note = "" if outer_name == "A" else ", $B$ outside"

# Curve styles: red dashed stays reserved for the Childs upper bound in main.py's plots.
STYLES = {"exact": ("k-", "Exact Spectral Error"),
          "eig":   ("b:", "Max Eigenstate Error"),
          "lb":    ("g-.", r"Eigenstate Lower Bound (best $\psi_j$)")}

def style_axis(ax, title, xlabel):
    ax.set_title(title or "", fontsize=11)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.grid(True, which="both", ls="--", alpha=0.5)

def split_parts(J):
    A, B = build_heisenberg_even_odd(n, *J)
    return (B, A) if outer_name == "B" else (A, B)      # (inner, outer)

print(f"n={n}, t={T}, outer={outer_name}")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for ax, (name, J) in zip(axes, MODELS.items()):
    inner, outer = split_parts(J)
    E, V = eigh(inner + outer)
    rs = np.unique(np.logspace(0, 2.5, 20).astype(int))
    rows = [analyze(inner, outer, E, V, T, r) for r in rs]
    curves = {"exact": [x[0] for x in rows], "eig": [x[1] for x in rows],
              "lb": np.where(np.array([x[2] for x in rows]) > 0, [x[2] for x in rows], np.nan)}
    print(f"\n{name}\n{'r':>5} {'||S^r-U||':>11} {'max_j state':>12} {'best LB':>11} {'LB/true':>8} {'j*':>4}")
    for r, x in zip(rs, rows):
        print(f"{r:5d} {x[0]:11.3e} {x[1]:12.3e} {x[2]:11.3e} {x[2]/x[0]:8.3f} {x[3]:4d}")
    for key, (fmt, label) in STYLES.items():
        ax.plot(rs, curves[key], fmt, lw=2, label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    style_axis(ax, name, "Number of Trotter Steps ($r$)")
axes[0].set_ylabel(r"Spectral Norm Error $\|e^{-iHt} - S_2(\tau)^r\|_2$", fontsize=11)
axes[0].legend(fontsize=9.5, loc="lower left")
fig.suptitle(f"Second-Order Trotter Lower Bound vs. Step Count (n={n}, t={T}{order_note})", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(plots, f"lower_bound_vs_r{suffix}.png"), dpi=300); plt.close(fig)

# t sweep at fixed tau = 0.1, XXX
tau = 0.1
xxx_name = list(MODELS)[0]
inner, outer = split_parts(MODELS[xxx_name])
E, V = eigh(inner + outer)
rs_T = [1, 2, 5, 10, 20, 50, 100, 200]
print(f"\nXXX, fixed tau={tau}, sweep t")
print(f"{'t':>5} {'r':>4} {'true':>10} {'LB':>10} {'ratio':>6}")
res = []
for r in rs_T:
    x = analyze(inner, outer, E, V, tau*r, r); res.append(x)
    print(f"{tau*r:5.1f} {r:4d} {x[0]:10.3e} {x[2]:10.3e} {x[2]/x[0]:6.3f}")
ts = tau*np.array(rs_T)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
for key, vals in (("exact", [x[0] for x in res]), ("lb", [x[2] for x in res])):
    fmt, label = STYLES[key]
    a1.plot(ts, vals, fmt, lw=2, label=label)
a1.set_xscale("log"); a1.set_yscale("log")
style_axis(a1, xxx_name, "Evolution Time ($t$)")
a1.set_ylabel("Spectral Norm Error", fontsize=11); a1.legend(fontsize=9.5)
a2.plot(ts, [x[2]/x[0] for x in res], STYLES["lb"][0], lw=2)
a2.set_xscale("log"); a2.set_ylim(0, 1)
style_axis(a2, xxx_name, "Evolution Time ($t$)")
a2.set_ylabel("Lower Bound / Exact Spectral Error", fontsize=11)
fig.suptitle(f"Lower Bound vs. Time at Fixed Step Size (n={n}, $\\tau$={tau}{order_note})", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(plots, f"lower_bound_vs_T{suffix}.png"), dpi=300); plt.close(fig)
