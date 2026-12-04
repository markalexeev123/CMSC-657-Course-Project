"""Which energy eigenstate maximizes the Strang lower bound (lower_bound_notes.pdf), across n, model, T, r; compares with |<psi|C_3|psi>|."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.linalg import expm, eigh
from main import build_heisenberg_even_odd, MODELS, two_site_operator, Z, I
from functools import reduce

def Sz_tot(n):
    return sum(reduce(np.kron, [Z if k == j else I for k in range(n)]) for j in range(n)) / 2

def bounds(A, B, E, V, T, r):
    h = T / r
    S = expm(-0.5j*h*B) @ expm(-1j*h*A) @ expm(-0.5j*h*B)
    a1 = np.exp(1j*h*E) * np.einsum("ij,ij->j", V.conj(), S @ V)
    return np.maximum(0, r*np.abs(a1-1) - r*(r-1)*(1-a1.real))

def C3(A, B):
    c = lambda X, Y: X@Y - Y@X
    return -c(A, c(A, B))/24 + c(B, c(B, A))/12

for n in (6, 8, 10):
    Sz = Sz_tot(n)
    for name, J in MODELS.items():
        A, B = build_heisenberg_even_odd(n, *J); H = A + B
        # resolve degeneracies with Sz (tiny symmetry-breaking tag, removed from energies)
        E, V = eigh(H + 1e-9*Sz); E = np.real(np.einsum("ij,ij->j", V.conj(), H @ V))
        sz = np.real(np.einsum("ij,ij->j", V.conj(), Sz @ V))
        c3 = np.abs(np.einsum("ij,ij->j", V.conj(), C3(A, B) @ V))
        levels = np.round(E, 8); d = len(E)
        print(f"\n== n={n} {name.split()[0]}  E0={E[0]:.4f} (deg {np.sum(levels==levels[0])}), Emax={E[-1]:.4f} (deg {np.sum(levels==levels[-1])})")
        print(f"   argmax |<C3>| over eigenstates: j={np.argmax(c3)} (E={E[np.argmax(c3)]:.3f}); ground |<C3>|={c3[0]:.3f}, max={c3.max():.3f}")
        for T, r in [(1, 2), (1, 4), (1, 8), (1, 30), (1, 200), (5, 50), (10, 100)]:
            lb = bounds(A, B, E, V, T, r); o = np.argsort(-lb)
            j, j2 = o[0], o[1]
            tag = "GROUND" if j == 0 else ("TOP" if j == d-1 else f"rank {j}/{d-1}")
            print(f"   T={T:<3} r={r:<4} j*={j:<5} {tag:<13} E={E[j]:8.3f} Sz={sz[j]:+.0f} deg={np.sum(levels==levels[j])}"
                  f"  LB={lb[j]:.3e}  runner-up j={j2} (E={E[j2]:.3f}) LB2/LB={lb[j2]/lb[j] if lb[j] else 0:.3f}")
