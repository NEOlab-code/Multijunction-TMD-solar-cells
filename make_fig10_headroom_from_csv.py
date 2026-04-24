"""make_fig10_headroom_from_csv.py

Regenerate Fig. 10 (reciprocal vs nonreciprocal headroom) from CSV outputs.

Why CSV? The v5 manuscript uses Fig. 10 as a *comparison* plot: it overlays
multiple curves (reciprocal one-sided, reciprocal no-mirror stack, and an
idealized nonreciprocal model) that are also referenced in the SI and the
reproducibility tables. To avoid any ambiguity, the efficiency and
upward-luminescence curves are read from ``../data/fig10_headroom_curves.csv``
which stores the exact values used in the manuscript.

The only quantity recomputed here is the set of filled markers for the
"reciprocal, no intermediate mirrors" stack (N<=10). These points depend on a
coupled-chain MPP optimization (see ``multijunction_models.optimize_chain``),
and are computed from the already-exported DP-optimized TMD ladders in
``../data/table_ladders_tmd_full_N10.csv``.

Outputs are written to ``../figures`` with the filename used by the manuscript:

  Fig10_reciprocal_vs_nonreciprocal_headroom.(pdf|png)

Usage:
  python make_fig10_headroom_from_csv.py --outdir ..
"""

from __future__ import annotations

import os
import argparse
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from multijunction_models import SpectralModel, optimize_chain


def _save(fig, path_base: str):
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=300)
    fig.savefig(path_base + ".pdf")
    plt.close(fig)


def _extract_ladder_row(row: pd.Series, N: int) -> list[float]:
    """Return Eg ladder in *descending* order (top->bottom) for a given N."""
    Eg_desc = []
    for j in range(1, N + 1):
        key = f"Eg{j}_eV"
        if key not in row:
            break
        val = row[key]
        if pd.isna(val):
            break
        Eg_desc.append(float(val))
    return Eg_desc


def main(outdir: str):
    outdir = os.path.abspath(outdir)
    figdir = os.path.join(outdir, "figures")
    datadir = os.path.join(outdir, "data")
    os.makedirs(figdir, exist_ok=True)

    df = pd.read_csv(os.path.join(datadir, "fig10_headroom_curves.csv"))
    N = df["N"].to_numpy(dtype=int)

    # --- Curves already exported for reproducibility ---
    eta_rec_ideal = df["eta_rec_ideal"].to_numpy(float)
    eta_rec_tmd = df["eta_rec_tmd"].to_numpy(float)
    eta_nonrec_ideal = df["eta_nonrec_ideal"].to_numpy(float)
    eta_nonrec_tmd = df["eta_nonrec_tmd"].to_numpy(float)

    plum_rec_ideal = df["plum_up_rec_ideal_pct"].to_numpy(float)
    plum_rec_tmd = df["plum_up_rec_tmd_pct"].to_numpy(float)
    plum_nonrec_ideal = df["plum_up_nonrec_ideal_pct"].to_numpy(float)
    plum_nonrec_tmd = df["plum_up_nonrec_tmd_pct"].to_numpy(float)

    # --- Filled markers: reciprocal stack without intermediate mirrors (N<=10, TMD ladder) ---
    ladders = pd.read_csv(os.path.join(datadir, "table_ladders_tmd_full_N10.csv"))

    spec = SpectralModel(Ts=5778.0, Tc=300.0, Emin_eV=0.01, Emax_eV=10.0, dE_eV=0.002)
    Cmax = spec.Cmax
    PinC = spec.sun_power_interval(spec.Emin_eV, spec.Emax_eV, C=Cmax)

    Ns_no = []
    eta_no = []
    for _, row in ladders.iterrows():
        Ni = int(row["N"])
        Eg_desc = _extract_ladder_row(row, Ni)
        if len(Eg_desc) != Ni:
            # Skip malformed rows.
            continue
        nom = optimize_chain(
            spec,
            Eg_desc,
            C=Cmax,
            ERE=1.0,
            mode="reciprocal_no_mirrors",
            n_grid=90,
            iters=14,
        )
        Ns_no.append(Ni)
        eta_no.append(nom["P"] / PinC * 100.0)

    Ns_no = np.array(Ns_no, dtype=int)
    eta_no = np.array(eta_no, dtype=float)

    # Literature guide lines (full concentration, Ts~5778 K)
    multicolor_limit = 86.8
    landsberg_limit = 93.3

    # --- Plot ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 7.6), sharex=True)

    # (a) Efficiency headroom
    ax1.plot(N, eta_rec_ideal, label="Reciprocal, ideal optics\n(one-sided emission)", linewidth=2.2)
    ax1.plot(N, eta_rec_tmd, label="Reciprocal, TMD bandgap window\n(1.0--2.1 eV)", linewidth=2.2)
    ax1.plot(N, eta_nonrec_ideal, label="Nonreciprocal (ideal model)\non ideal ladder", linestyle='-.', linewidth=2.2)
    ax1.plot(N, eta_nonrec_tmd, label="Nonreciprocal (ideal model)\non TMD ladder", linestyle='-.', linewidth=2.2)
    ax1.plot(Ns_no, eta_no, marker='o', linestyle='None', markersize=7.5,
             label="Reciprocal, no intermediate mirrors\n($N \leq 10$)")

    ax1.axhline(multicolor_limit, linestyle='--', alpha=0.8,
                label="Multicolor limit\n(reciprocal, $N \to \infty$)")
    ax1.axhline(landsberg_limit, linestyle=':', alpha=0.95,
                label="Landsberg limit\n(nonreciprocal)")

    ax1.set_ylabel("Efficiency (%)")
    ax1.set_ylim(0, 100)
    ax1.grid(True, alpha=0.3)
    # Panel labels: keep consistent with the manuscript style (no boldface).
    ax1.text(0.02, 0.93, "(a)", transform=ax1.transAxes, fontsize=12, fontweight='normal')

    # Place legend in the low-efficiency region to avoid masking data.
    ax1.legend(
        fontsize=8.8,
        frameon=True,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=2,
        columnspacing=1.2,
        handlelength=2.0,
    )

    # (b) Upward luminescence (entropy proxy)
    ax2.plot(N, plum_rec_ideal, label="Reciprocal, ideal $E_g$", linewidth=2.2)
    ax2.plot(N, plum_rec_tmd, label="Reciprocal, TMD window", linewidth=2.2)
    ax2.plot(N, plum_nonrec_ideal, label="Nonreciprocal, ideal $E_g$", linestyle='-.', linewidth=2.2, zorder=5)
    ax2.plot(N, plum_nonrec_tmd, label="Nonreciprocal, TMD window", linestyle='-.', linewidth=2.2, zorder=5)

    ymax = 1.05 * float(max(np.max(plum_rec_ideal), np.max(plum_rec_tmd)))
    ax2.set_ylim(-0.05, ymax)
    # Keep ticks non-negative while allowing a small negative padding to reveal y=0 curves.
    ax2.set_yticks(np.arange(0.0, max(2.6, ymax + 0.1), 0.5))

    ax2.set_ylabel("Upward luminescence power\n(relative to incident solar power, %)")
    ax2.set_xlabel("Number of junctions, $N$")
    ax2.grid(True, alpha=0.3)
    ax2.text(0.02, 0.93, "(b)", transform=ax2.transAxes, fontsize=12, fontweight='normal')
    ax2.legend(frameon=True, fontsize=9.2, loc="upper right")

    _save(fig, os.path.join(figdir, "Fig10_reciprocal_vs_nonreciprocal_headroom"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), ".."))
    args = ap.parse_args()
    main(args.outdir)
