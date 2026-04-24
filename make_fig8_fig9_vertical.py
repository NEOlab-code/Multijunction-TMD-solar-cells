"""make_fig8_fig9_vertical.py

Regenerate Fig. 8 and Fig. 9 with a vertical (3-row) layout so that each panel
is larger and more readable.

- Fig. 8: proxy plots for nanophotonic bounds and a broadband path-length
  enhancement proxy F(t), consistent with the qualitative behavior discussed in
  Yu/Raman/Fan (PNAS 2010) and Miller (Science 2023).

- Fig. 9: plotted from CSVs (fig9a/fig9b/fig9c) in ../data to preserve the
  exact numeric values used in the manuscript.

Outputs are written to ../figures with the SAME filenames used by the
manuscript: 
  Fig8_nanophotonic_bounds_and_proxy.(pdf|png)
  Fig9_coupling_and_power_budget.(pdf|png)

Usage:
  python make_fig8_fig9_vertical.py --outdir ..
"""

from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _save(fig, path_base: str):
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=300)
    fig.savefig(path_base + ".pdf")
    plt.close(fig)


def make_fig8(figdir: str):
    # -----------------------------
    # (a) Channel-counting proxy
    # -----------------------------
    x = np.linspace(0.1, 8.0, 1200)
    # A simple decaying-oscillation + resonance spike proxy (illustrative).
    y = 1.0
    y += 0.18 * np.sin(6.0 * np.pi * x) * np.exp(-0.45 * x)
    y += 2.2 * np.exp(-((x - 1.0) / 0.10) ** 2)

    # -----------------------------
    # (b) Single-mode thin-film scaling
    # -----------------------------
    tau = np.logspace(-1, np.log10(4.0), 600)
    Ms = [1, 2, 3]

    # -----------------------------
    # (c) Broadband proxy F(t)
    # -----------------------------
    t = np.linspace(0.0, 400.0, 600)
    # A saturating form: approaches 1 in thick limit, suppressed when thin.
    # Timescale chosen to match the qualitative rise in the existing manuscript.
    ratio = 1.0 - np.exp(-t / 200.0)

    fig, axs = plt.subplots(3, 1, figsize=(6.8, 9.2))

    ax = axs[0]
    ax.plot(x, y)
    ax.axhline(1.0, linestyle='--', alpha=0.7)
    ax.set_xlim(0, 8.0)
    ax.set_ylim(0.0, max(3.4, float(np.max(y)) + 0.1))
    ax.set_xlabel(r"$L/\lambda$")
    ax.set_ylabel(r"$F_{\max}/(4n^2)$")
    ax.set_title("(a) Channel-counting proxy")
    ax.grid(True, alpha=0.3)

    ax = axs[1]
    for M in Ms:
        ax.plot(tau, M / tau, label=fr"$n_{{wg}}V/n={M}$")
    ax.axhline(1.0, linestyle='--', alpha=0.7)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"Normalized thickness $\tau=d/(\lambda/2n)$")
    ax.set_ylabel(r"$F_{\max}/(4n^2)$")
    ax.set_title("(b) Single-mode scaling")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, which='both', alpha=0.25)

    ax = axs[2]
    ax.plot(t, ratio)
    ax.set_xlim(0, 400.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"Thickness $t$ (nm)")
    ax.set_ylabel(r"$F(t)/(4n^2)$")
    ax.set_title("(c) Broadband proxy $F(t)$ used in Fig. 7")
    ax.grid(True, alpha=0.3)

    _save(fig, os.path.join(figdir, "Fig8_nanophotonic_bounds_and_proxy"))


def make_fig9(figdir: str, datadir: str):
    # (a) coupling vs concentration
    df_a = pd.read_csv(os.path.join(datadir, "fig9a_coupling_vs_C.csv"))
    # (b) coupling ratio vs Eg2
    df_b = pd.read_csv(os.path.join(datadir, "fig9b_coupling_ratio_vs_Eg2.csv"))
    # (c) power budget
    df_c = pd.read_csv(os.path.join(datadir, "fig9c_power_budget.csv"))

    fig, axs = plt.subplots(3, 1, figsize=(6.8, 9.6))

    ax = axs[0]
    ax.plot(df_a["C"], df_a["JLC_ERE1"], label="ERE=1")
    ax.plot(df_a["C"], df_a["JLC_ERE01"], label="ERE=0.1")
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r"Optical concentration $C$")
    ax.set_ylabel(r"$J_{LC}$ at MPP (A m$^{-2}$)")
    ax.set_title("(a) Coupling grows with $C$")
    ax.legend(frameon=True)
    ax.grid(True, which='both', alpha=0.25)

    ax = axs[1]
    ax.plot(df_b["Eg2"], df_b["gamma_ERE1"], label="ERE=1")
    ax.plot(df_b["Eg2"], df_b["gamma_ERE01"], label="ERE=0.1")
    ax.set_yscale('log')
    ax.set_xlabel(r"Bottom-cell bandgap $E_{g,2}$ (eV) (top fixed at 2.0 eV)")
    ax.set_ylabel(r"Coupling ratio $\gamma = J_{LC}/J_{\odot,2}$ at MPP")
    ax.set_title(r"(b) Coupling grows for small $\Delta E_g$")
    ax.legend(frameon=True)
    ax.grid(True, which='both', alpha=0.25)

    ax = axs[2]
    # Stacked bars
    x = np.arange(len(df_c))
    labels = list(df_c["scenario"])
    P_elec = df_c["P_elec_percent"].values
    P_up = df_c["P_up_percent"].values
    P_th = df_c["P_therm_percent"].values

    ax.bar(x, P_elec, label="Electrical output")
    ax.bar(x, P_up, bottom=P_elec, label="Upward luminescence\n(entropy proxy)")
    ax.bar(x, P_th, bottom=P_elec + P_up, label="Coupling thermalization\n(power not convertible)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Fraction of $P_{in}$ (%)")
    ax.set_title("(c) N=5 power budget (full conc.)")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)

    _save(fig, os.path.join(figdir, "Fig9_coupling_and_power_budget"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(__file__), ".."))
    args = ap.parse_args()

    outdir = os.path.abspath(args.outdir)
    figdir = os.path.join(outdir, "figures")
    datadir = os.path.join(outdir, "data")
    os.makedirs(figdir, exist_ok=True)

    make_fig8(figdir)
    make_fig9(figdir, datadir)


if __name__ == "__main__":
    main()
