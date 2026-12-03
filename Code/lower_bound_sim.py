"""Eigenstate lower bound for Strang splitting (lower_bound_notes.pdf) on 8-site Heisenberg chains vs. exact error."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy.linalg import expm, eigh, norm
from main import build_heisenberg_even_odd, MODELS
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def analyze(A, B, T, r):
    H = A + B; E, V = eigh(H); h = T / r
    S = expm(-0.5j*h*B) @ expm(-1j*h*A) @ expm(-0.5j*h*B)
    Sr = np.linalg.matrix_power(S, r); UT = expm(-1j*T*H)
    true_err = norm(Sr - UT, 2)
    SV = S @ V; SrV = Sr @ V
    a1 = np.exp(1j*h*E) * np.einsum("ij,ij->j", V.conj(), SV)          # e^{ihE_j}<psi_j|S psi_j>
    delta2 = 2 - 2*a1.real
    lb = np.maximum(0, r*np.abs(a1-1) - r*(r-1)*(1-a1.real))           # boxed bound, per eigenstate
    state_err = norm(SrV - V*np.exp(-1j*T*E), axis=0)                  # ||(S^r-U)psi_j||, exact
    j = np.argmax(lb)
    return true_err, state_err.max(), lb[j], j, lb, state_err

n, T = 8, 1.0
print(f"n={n}, T={T}")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, (name, J) in zip(axes, MODELS.items()):
    A, B = build_heisenberg_even_odd(n, *J)
    rs = np.unique(np.logspace(0, 2.5, 20).astype(int))
    rows = [analyze(A, B, T, r) for r in rs]
    tru = [x[0] for x in rows]; se = [x[1] for x in rows]; lb = [x[2] for x in rows]
    print(f"\n{name}\n{'r':>5} {'||S^r-U||':>11} {'max_j state':>12} {'best LB':>11} {'LB/true':>8} {'j*':>4}")
    for r, x in zip(rs, rows):
        print(f"{r:5d} {x[0]:11.3e} {x[1]:12.3e} {x[2]:11.3e} {x[2]/x[0]:8.3f} {x[3]:4d}")
    ax.loglog(rs, tru, "k-", label=r"exact $\|S_h^r-U(T)\|$")
    ax.loglog(rs, se, "b--", label=r"$\max_j \|(S_h^r-U)\psi_j\|$")
    ax.loglog(rs, np.where(np.array(lb) > 0, lb, np.nan), "ro-", ms=3, label="lower bound (best eigenstate)")
    ax.set_title(name, fontsize=9); ax.set_xlabel("r"); ax.grid(alpha=.3, which="both")
axes[0].set_ylabel(f"error (n={n}, T={T})"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "..", "Plots", "lower_bound_vs_r.png"), dpi=130)

# T sweep at fixed h, XXX
A, B = build_heisenberg_even_odd(n, *MODELS[list(MODELS)[0]])
print("\nXXX, fixed h=0.1, sweep T")
print(f"{'T':>5} {'r':>4} {'true':>10} {'LB':>10} {'ratio':>6}")
for r in [1, 2, 5, 10, 20, 50, 100, 200]:
    x = analyze(A, B, 0.1*r, r); print(f"{0.1*r:5.1f} {r:4d} {x[0]:10.3e} {x[2]:10.3e} {x[2]/x[0]:6.3f}")
