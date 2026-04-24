"""
run_all.py - Regenerate all figures/tables for the v5 manuscript/SI.

Usage:
  python run_all.py --outdir ../

Outputs:
  figures/*.pdf, figures/*.png
  data/*.csv
"""
from __future__ import annotations

import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from multijunction_models import SpectralModel, dp_optimize, optimize_chain, mpp_from_Jsc_J0, q, kB

# --------------------------
# Helper utilities
# --------------------------
def save_fig(fig, path_base: str):
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=300)
    fig.savefig(path_base + ".pdf")
    plt.close(fig)

def ensure_dirs(outdir: str):
    os.makedirs(os.path.join(outdir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "data"), exist_ok=True)

# --------------------------
# Main generation
# --------------------------
def main(outdir: str):
    ensure_dirs(outdir)
    figdir = os.path.join(outdir, "figures")
    datadir = os.path.join(outdir, "data")

    spec = SpectralModel(Ts=5778.0, Tc=300.0, Emin_eV=0.01, Emax_eV=10.0, dE_eV=0.002)
    C1 = 1.0
    Cmax = spec.Cmax
    Pin1 = spec.sun_power_interval(spec.Emin_eV, spec.Emax_eV, C=C1)
    PinC = spec.sun_power_interval(spec.Emin_eV, spec.Emax_eV, C=Cmax)

    Eg_grid_tmd = np.arange(1.0, 2.1 + 1e-9, 0.01)
    Eg_grid_ideal = np.arange(0.01, 8.0 + 1e-9, 0.02)

    # DP curves
    res = {}
    for label, Eg_grid in [("ideal", Eg_grid_ideal), ("tmd", Eg_grid_tmd)]:
        for scen, C in [("1sun", C1), ("full", Cmax)]:
            Eg_all, Pstar, bestP, lad = dp_optimize(spec, Eg_grid, Nmax=50, C=C, Omega_emit=2*math.pi, ERE=1.0)
            Pin = spec.sun_power_interval(spec.Emin_eV, spec.Emax_eV, C=C)
            res[(label, scen)] = dict(bestP=bestP, eta=bestP/Pin*100, lad=lad, Pin=Pin)

    # --- Fig2 ---
    Ns = np.arange(1, 51)
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 7.5), sharex=True)
    axs[0].plot(Ns, res[("ideal","1sun")]["eta"][1:51])
    axs[0].plot(Ns, res[("tmd","1sun")]["eta"][1:51])
    axs[0].set_ylabel("Efficiency (%)")
    axs[0].set_title("(a) 1 sun")
    axs[0].legend(["Unconstrained $E_g$","TMD window (1.0-2.1 eV)"], loc="lower right", frameon=True)
    axs[0].grid(True, alpha=0.3)

    axs[1].plot(Ns, res[("ideal","full")]["eta"][1:51])
    axs[1].plot(Ns, res[("tmd","full")]["eta"][1:51])
    axs[1].set_xlabel("Number of junctions, $N$")
    axs[1].set_ylabel("Efficiency (%)")
    axs[1].set_title("(b) Full concentration ($C=C_{\\max}$)")
    axs[1].legend(["Unconstrained $E_g$","TMD window (1.0-2.1 eV)"], loc="lower right", frameon=True)
    axs[1].grid(True, alpha=0.3)
    save_fig(fig, os.path.join(figdir,"Fig2_efficiency_vs_N"))

    # Fig10 uses chain optimization (ideal nonreciprocal + reciprocal no-mirror)
    eta_ind = {}
    plum_ind = {}
    eta_nr = {}
    plum_nr = {}
    eta_nom_tmd = []
    for label in ["ideal","tmd"]:
        eta_ind[label] = []
        plum_ind[label] = []
        eta_nr[label] = []
        plum_nr[label] = []
        for N in Ns:
            ladder = res[(label,"full")]["lad"](N)[:N]      # bottom->top
            Eg_desc = list(reversed(ladder))               # top->bottom

            # independent (reciprocal ideal optics)
            # (computed via DP already; for upward luminescence we approximate using MPP voltages per cell)
            # We re-use chain model with no coupling by selecting n_grid small? (left to SI)
            # Here, we use optimize_chain(mode="nonreciprocal_ideal") and "reciprocal_no_mirrors" explicitly.

            # ideal nonreciprocal model
            nr = optimize_chain(spec, Eg_desc, C=Cmax, ERE=1.0, mode="nonreciprocal_ideal", n_grid=60, iters=10)
            eta_nr[label].append(nr["P"]/PinC*100)
            plum_nr[label].append(nr["Plum_up"]/PinC*100)

        # reciprocal upward luminescence from independent split-spectrum DP:
        eta_ind[label] = list(res[(label,"full")]["eta"][1:51])

    # no intermediate mirrors markers (TMD only)
    for N in range(1,11):
        ladder = res[("tmd","full")]["lad"](N)[:N]
        Eg_desc = list(reversed(ladder))
        nom = optimize_chain(spec, Eg_desc, C=Cmax, ERE=1.0, mode="reciprocal_no_mirrors", n_grid=80, iters=12)
        eta_nom_tmd.append(nom["P"]/PinC*100)

    # --- Fig10 (top panel only in this script; bottom panel computed in SI script) ---
    fig, ax = plt.subplots(figsize=(7.0,4.6))
    ax.plot(Ns, eta_ind["ideal"], label="Reciprocal, ideal $E_g$")
    ax.plot(Ns, eta_ind["tmd"], label="Reciprocal, TMD window 1.0-2.1 eV")
    ax.plot(Ns, eta_nr["ideal"], label="Nonreciprocal (ideal model) on ideal ladder")
    ax.plot(Ns, eta_nr["tmd"], label="Nonreciprocal (ideal model) on TMD ladder")
    ax.plot(np.arange(1,11), eta_nom_tmd, marker='o', linestyle='None', label="Reciprocal, no intermediate mirrors (N<=10)")
    ax.axhline(86.8, linestyle='--', alpha=0.7, label="Multicolor limit (literature)")
    ax.axhline(93.3, linestyle=':', alpha=0.9, label="Landsberg limit (literature)")
    ax.set_xlabel("Number of junctions $N$")
    ax.set_ylabel("Efficiency (%) (full concentration)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, frameon=True, loc="lower right")
    save_fig(fig, os.path.join(figdir,"Fig10_headroom_top_only"))

    # Save a few tables
    def ladder_table(label, scen, maxN=10):
        rows=[]
        for N in range(1,maxN+1):
            ladder = res[(label,scen)]["lad"](N)[:N]
            Eg_desc = list(reversed(ladder))
            row={"N":N,"eta_pct":float(res[(label,scen)]["eta"][N])}
            for i,Eg in enumerate(Eg_desc, start=1):
                row[f"Eg{i}_eV"]=Eg
            rows.append(row)
        return pd.DataFrame(rows)

    ladder_table("tmd","full").to_csv(os.path.join(datadir,"table_ladders_tmd_full_N10.csv"), index=False)
    ladder_table("ideal","full").to_csv(os.path.join(datadir,"table_ladders_ideal_full_N10.csv"), index=False)

if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__),".."))
    args=ap.parse_args()
    main(args.outdir)
