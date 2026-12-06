"""
Numerical solution of the Kompaneets equation
=============================================
Photon occupation number n(E,t) in a homogeneous plasma, general form
(sum over scattering species i, E in keV):

  dn/dt = (c/E^2) d/dE [ E^4 * SUM_i a_i * ( kT_i dn/dE + n + n^2 ) ]
  a_i   = n_i * sigma_i / (m_i c^2)           [cm^-1 keV^-1]

For electrons alone this is the textbook form
  dn/dt = (n_e sigma c)(kTe/mec^2) x^-2 d/dx[ x^4 (dn/dx + n + n^2) ],  x = E/kTe

Scheme: conservative finite-volume on a geometric energy grid, backward Euler
in time (unconditionally stable), n^2 term lagged one step.  Zero-flux
boundaries => photon number  N = INT E^2 n dE  is conserved to round-off.

Parts of the assignment
  1. evolution of a mono-energetic line (E0 = 1 keV) at t = 1e7, 1e8, 1e9 yr
  2. scattering time and Compton-y compared with those times
  3. diagnostics: broadening, mean photon energy, Bose-Einstein/Wien
     comparison, photon number conservation
  4. add a heavy species X (m=1 MeV, n=1000 cm^-3, T=1e6 K) and repeat

NOTE: the PDF text is shifted by one character and exponent signs were lost
in extraction.  The values below are my best decoding -- edit the PARAMETERS
block if your handout differs.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- constants
C_LIGHT = 2.99792458e10        # cm/s
KB_KEV = 8.617333e-8           # keV/K
MEC2 = 511.0                   # keV
YR = 3.15576e7                 # s


class Species:
    def __init__(self, name, n, sigma, T, mc2):
        self.name, self.n, self.sigma, self.T, self.mc2 = name, n, sigma, T, mc2
        self.kT = KB_KEV * T                       # keV
        self.a = n * sigma / mc2                   # cm^-1 keV^-1


# -------------------------------------------------------------- PARAMETERS
ELECTRON = Species("e-", n=1.0, sigma=1e-24, T=1e7, mc2=MEC2)      # (decoded)
SIGMA_X_CASES = [1e-30, 1e-28]                                      # cm^2 (decoded, ambiguous)
def make_X(sigma):
    return Species("X", n=1e3, sigma=sigma, T=1e6, mc2=1e3)         # m_X = 1 MeV
E0, SIG_E, N_PEAK = 1.0, 0.03, 1e-3     # initial line: centre, width (keV), peak occupation
T_OUT_YR = [1e7, 1e8, 1e9]


# ------------------------------------------------------------------- solver
def make_grid(emin=1e-3, emax=60.0, N=3000):
    edges = np.geomspace(emin, emax, N + 1)
    ec = 0.5 * (edges[:-1] + edges[1:])
    return edges, ec


def implicit_step(n_old, dt, edges, ec, species):
    """One backward-Euler step; returns n at t+dt."""
    N = len(ec)
    dE = np.diff(edges)
    V = ec ** 2 * dE                               # E^2 dE  (cell weight)
    Ef = edges[1:-1]                               # interior faces
    h = ec[1:] - ec[:-1]
    S = sum(s.a for s in species)                  # multiplies (n + n^2)
    Tm = sum(s.a * s.kT for s in species)          # multiplies dn/dE
    nf_old = 0.5 * (n_old[1:] + n_old[:-1])
    g = 0.5 * S * (1.0 + nf_old)
    alpha = C_LIGHT * Ef ** 4 * (Tm / h + g)       # coeff of n_{j+1} in flux
    beta = C_LIGHT * Ef ** 4 * (-Tm / h + g)       # coeff of n_j     in flux
    Lmain = np.zeros(N)
    Lmain[:-1] += beta
    Lmain[1:] -= alpha
    ab = np.zeros((3, N))
    ab[0, 1:] = -alpha                             # upper
    ab[1, :] = V / dt - Lmain                      # diagonal
    ab[2, :-1] = beta                              # lower
    return solve_banded((1, 1), ab, V / dt * n_old)


def evolve(species, n0, edges, ec, t_out_yr, growth=0.01, dt_min_yr=2e4):
    t_out = sorted(t_out_yr)
    n, t, i = n0.copy(), 0.0, 0
    snaps, hist = {}, []
    while i < len(t_out):
        target = t_out[i] * YR
        dt = min(max(growth * t, dt_min_yr * YR), target - t)
        n = implicit_step(n, dt * 1.0, edges, ec, species)
        t += dt
        N_, U_ = moments(n, edges, ec)
        hist.append((t / YR, N_, U_ / N_))
        if t >= target * (1 - 1e-12):
            snaps[t_out[i]] = n.copy()
            i += 1
    return snaps, np.array(hist)


def moments(n, edges, ec):
    dE = np.diff(edges)
    return np.sum(ec ** 2 * n * dE), np.sum(ec ** 3 * n * dE)   # N, U


def gaussian_line(ec):
    return N_PEAK * np.exp(-0.5 * ((ec - E0) / SIG_E) ** 2)


# ---------------------------------------------------- equilibrium comparisons
def wien(ec, edges, N, kT):
    A = N / (2.0 * kT ** 3)                        # INT E^2 e^{-E/kT} dE = 2 kT^3
    return A * np.exp(-ec / kT)


def bose_einstein(ec, edges, N, kT):
    """n = 1/(exp(E/kT + mu) - 1) with mu fixed by photon number N."""
    dE = np.diff(edges)
    f = lambda mu: np.sum(ec ** 2 / np.expm1(ec / kT + mu) * dE) - N
    mu = brentq(f, 1e-8, 60.0)
    return 1.0 / np.expm1(ec / kT + mu), mu


# --------------------------------------------------------------- main script
def main():
    edges, ec = make_grid()
    n0 = gaussian_line(ec)
    N0, U0 = moments(n0, edges, ec)
    kTe = ELECTRON.kT

    # ---- Part 2: time scales
    t_sc = 1.0 / (ELECTRON.n * ELECTRON.sigma * C_LIGHT)           # s
    print(f"kTe = {kTe:.4f} keV   (kTe/mec^2 = {kTe/MEC2:.3e})")
    print(f"scattering time t_sc = 1/(ne sigma c) = {t_sc:.3e} s = {t_sc/YR:.3e} yr")
    print(f"energy-exchange (Compton) time = t_sc*mec2/kTe = {t_sc*MEC2/kTe/YR:.3e} yr")
    for ty in T_OUT_YR:
        y = kTe / MEC2 * ty * YR / t_sc
        print(f"  t = {ty:.0e} yr : t/t_sc = {ty*YR/t_sc:9.1f}   Compton y = {y:.3f}")

    # ---- Part 1 & 3: electrons only
    snaps_e, hist_e = evolve([ELECTRON], n0, edges, ec, T_OUT_YR)
    print("\nElectrons only")
    print(f"  initial: N = {N0:.4e}, <E> = {U0/N0:.4f} keV  (Wien limit 3kTe = {3*kTe:.3f} keV)")
    for ty in T_OUT_YR:
        N_, U_ = moments(snaps_e[ty], edges, ec)
        print(f"  t={ty:.0e} yr: N/N0 = {N_/N0:.12f}  <E> = {U_/N_:.4f} keV")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    norm = n0.max() * E0 ** 3
    ax[0].loglog(ec, ec ** 3 * n0 / norm, "k--", label="t = 0")
    for ty in T_OUT_YR:
        ax[0].loglog(ec, ec ** 3 * snaps_e[ty] / norm, label=f"t = {ty:.0e} yr")
    nW = wien(ec, edges, N0, kTe)
    ax[0].loglog(ec, ec ** 3 * nW / norm, "r:", label="Wien, same N, T=Te")
    ax[0].set(xlabel="E [keV]", ylabel=r"$E^3 n$ (arb.)", xlim=(0.05, 30),
              ylim=(1e-8, 5), title="Comptonised spectrum (electrons)")
    ax[0].legend()
    ax[1].semilogx(hist_e[:, 0], hist_e[:, 2], label="<E> (numerical)")
    ax[1].axhline(3 * kTe, color="r", ls=":", label="3 kTe (Wien)")
    ax[1].axhline(4 * kTe, color="g", ls=":", label="4 kTe (zero energy exchange)")
    ax[1].set(xlabel="t [yr]", ylabel="<E> [keV]", title="Mean photon energy")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig("kompaneets_electrons.png", dpi=150)

    # ---- Bose-Einstein / chemical potential comparison at last time
    nBE, mu = bose_einstein(ec, edges, N0, kTe)
    nlast = snaps_e[T_OUT_YR[-1]]
    mask = (ec > 0.2) & (ec < 8)
    print(f"\nBE with same N: mu = {mu:.3f}; max |n/nBE - 1| (0.2-8 keV) at "
          f"{T_OUT_YR[-1]:.0e} yr = {np.max(np.abs(nlast[mask]/nBE[mask]-1)):.3f}")

    # ---- Part 4: add heavy species X
    print("\nElectrons + X (m=1 MeV, n=1e3 cm^-3, T=1e6 K)")
    fig2, ax2 = plt.subplots(1, len(SIGMA_X_CASES), figsize=(6 * len(SIGMA_X_CASES), 4.5))
    ax2 = np.atleast_1d(ax2)
    for k, sx in enumerate(SIGMA_X_CASES):
        X = make_X(sx)
        print(f"  sigma_X = {sx:.0e} cm^2: a_X/a_e = {X.a/ELECTRON.a:.2e}, "
              f"(a kT)_X/(a kT)_e = {X.a*X.kT/(ELECTRON.a*kTe):.2e}")
        snaps_x, hist_x = evolve([ELECTRON, X], n0, edges, ec, T_OUT_YR)
        for ty in T_OUT_YR:
            N_, U_ = moments(snaps_x[ty], edges, ec)
            Ue = moments(snaps_e[ty], edges, ec)[1] / moments(snaps_e[ty], edges, ec)[0]
            print(f"    t={ty:.0e}: <E> = {U_/N_:.4f} keV  (e only {Ue:.4f}),  N/N0 = {N_/N0:.12f}")
            ax2[k].loglog(ec, ec ** 3 * snaps_x[ty] / norm, label=f"e+X, {ty:.0e} yr")
            ax2[k].loglog(ec, ec ** 3 * snaps_e[ty] / norm, "--", color="gray")
        ax2[k].set(xlabel="E [keV]", ylabel=r"$E^3 n$ (arb.)", xlim=(0.05, 30),
                   ylim=(1e-8, 5), title=rf"$\sigma_{{\gamma X}}$ = {sx:.0e} cm$^2$ (dashed: e only)")
        ax2[k].legend()
    fig2.tight_layout()
    fig2.savefig("kompaneets_with_X.png", dpi=150)
    print("\nSaved kompaneets_electrons.png, kompaneets_with_X.png")


if __name__ == "__main__":
    main()