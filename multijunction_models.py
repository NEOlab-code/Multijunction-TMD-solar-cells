"""
multijunction_models.py

Core detailed-balance and luminescent-coupling models used to reproduce the
figures and tables in the manuscript and Supporting Information.

Key assumptions (documented in the manuscript/SI):
- Blackbody sun at Ts and cell at Tc; optical concentration C implemented as flux scaling.
- Split-spectrum / multi-terminal multijunction: junction i absorbs a spectral window
  E in [Eg_i, Eg_{i-1}) with Eg_0 = Emax (numerical cutoff).
- Reciprocity: the same spectral absorptance determines both J_sc and the radiative dark current.
- External radiative efficiency (ERE) < 1 implemented via J0 = J0,rad / ERE.
- Reciprocal stack without intermediate mirrors: two-sided emission (up+down hemispheres)
  and downward luminescent coupling.
- Ideal nonreciprocal multijunction model: upward emission channels are suppressed while
  maintaining downward emission/coupling (thermodynamic idealization).

Author: Seungwoo Lee
"""
from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass
from scipy.special import lambertw

# Physical constants (SI)
q = 1.602176634e-19
h = 6.62607015e-34
c = 299792458.0
kB = 1.380649e-23


def planck_photon_flux_E(E_J: np.ndarray, T: float) -> np.ndarray:
    """Spectral photon flux per unit area per steradian per joule."""
    return 2 * E_J**2 / (h**3 * c**2) / np.expm1(E_J / (kB * T))


def cumtrapz_from_end(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """I[i] = ?_{x[i]}^{x[-1]} y(x) dx with trapezoid rule (stable for high-energy tails)."""
    I = np.zeros_like(y)
    for i in range(len(y) - 2, -1, -1):
        I[i] = I[i + 1] + (y[i] + y[i + 1]) * (x[i + 1] - x[i]) / 2
    return I


@dataclass
class SpectralModel:
    Ts: float = 5778.0
    Tc: float = 300.0
    Emin_eV: float = 0.01
    Emax_eV: float = 10.0
    dE_eV: float = 0.002
    theta_s_deg: float = 0.266  # solar half-angle

    def __post_init__(self):
        self.theta_s = self.theta_s_deg * math.pi / 180.0
        self.Omega_s = math.pi * math.sin(self.theta_s) ** 2
        self.Cmax = 1.0 / (math.sin(self.theta_s) ** 2)

        self.E_eV = np.arange(self.Emin_eV, self.Emax_eV + self.dE_eV, self.dE_eV)
        self.E_J = self.E_eV * q

        phi_sun_sr = planck_photon_flux_E(self.E_J, self.Ts)
        phi_cell_sr = planck_photon_flux_E(self.E_J, self.Tc)

        self.sun_phi_C1 = phi_sun_sr * self.Omega_s  # C=1 scaling
        self.sun_power_C1 = self.sun_phi_C1 * self.E_J

        self.cell_phi_2pi = phi_cell_sr * (2 * math.pi)
        self.cell_phi_4pi = phi_cell_sr * (4 * math.pi)

        self.I_sun_photon_hi = cumtrapz_from_end(self.sun_phi_C1, self.E_J)
        self.I_sun_power_hi = cumtrapz_from_end(self.sun_power_C1, self.E_J)
        self.I_cell_photon_2pi_hi = cumtrapz_from_end(self.cell_phi_2pi, self.E_J)
        self.I_cell_power_2pi_hi = cumtrapz_from_end(self.cell_phi_2pi * self.E_J, self.E_J)
        self.I_cell_photon_4pi_hi = cumtrapz_from_end(self.cell_phi_4pi, self.E_J)
        self.I_cell_power_4pi_hi = cumtrapz_from_end(self.cell_phi_4pi * self.E_J, self.E_J)

    def _interval_hi(self, I_hi: np.ndarray, E1_eV: float, E2_eV: float) -> float:
        """Integral over [E1, E2] using high-to-low cumulative integrals."""
        E1_J = E1_eV * q
        E2_J = E2_eV * q
        v1 = np.interp(E1_J, self.E_J, I_hi)
        v2 = np.interp(E2_J, self.E_J, I_hi)
        return float(v1 - v2)

    def sun_photon_interval(self, E1_eV: float, E2_eV: float, C: float) -> float:
        return C * self._interval_hi(self.I_sun_photon_hi, E1_eV, E2_eV)

    def sun_power_interval(self, E1_eV: float, E2_eV: float, C: float) -> float:
        return C * self._interval_hi(self.I_sun_power_hi, E1_eV, E2_eV)

    def cell_photon_interval(self, E1_eV: float, E2_eV: float, Omega: float) -> float:
        if abs(Omega - 2 * math.pi) < 1e-9:
            return self._interval_hi(self.I_cell_photon_2pi_hi, E1_eV, E2_eV)
        return self._interval_hi(self.I_cell_photon_4pi_hi, E1_eV, E2_eV)

    def cell_power_interval(self, E1_eV: float, E2_eV: float, Omega: float) -> float:
        if abs(Omega - 2 * math.pi) < 1e-9:
            return self._interval_hi(self.I_cell_power_2pi_hi, E1_eV, E2_eV)
        return self._interval_hi(self.I_cell_power_4pi_hi, E1_eV, E2_eV)


def mpp_from_Jsc_J0(Jsc: float, J0: float, Tc: float = 300.0) -> tuple[float, float, float]:
    """Analytic MPP from Lambert-W: vmpp = W(e(1+Jsc/J0)) - 1."""
    r = Jsc / J0
    vmpp = lambertw(np.e * (1 + r)).real - 1
    V = float(vmpp * (kB * Tc) / q)
    J = float(Jsc - J0 * np.expm1(vmpp))
    P = V * J
    return V, J, P


def pstar_step_window(spec: SpectralModel, Eg_low: float, Eg_high: float, C: float,
                      Omega_emit: float = 2 * math.pi, ERE: float = 1.0) -> float:
    """Max power density for a step absorber in [Eg_low, Eg_high)."""
    if Eg_high <= Eg_low:
        return 0.0
    Jsc = q * spec.sun_photon_interval(Eg_low, Eg_high, C=C)
    J0rad = q * spec.cell_photon_interval(Eg_low, Eg_high, Omega=Omega_emit)
    J0 = J0rad / ERE
    _, _, P = mpp_from_Jsc_J0(Jsc, J0, Tc=spec.Tc)
    return P


def dp_optimize(spec: SpectralModel, Eg_grid: np.ndarray, Nmax: int, C: float,
                Omega_emit: float = 2 * math.pi, ERE: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, callable]:
    """
    Dynamic-programming optimization for split-spectrum multijunction:
    maximize sum_i P*(Eg_i, Eg_{i-1}) with Eg_0 = Emax.
    """
    Eg_grid = np.array(sorted(Eg_grid))
    Eg_all = np.concatenate([Eg_grid, [spec.Emax_eV]])
    K = len(Eg_all)
    Pstar = np.zeros((K, K))
    for k in range(K - 1):
        for j in range(k + 1, K):
            Pstar[k, j] = pstar_step_window(spec, Eg_all[k], Eg_all[j], C=C, Omega_emit=Omega_emit, ERE=ERE)

    F = -np.inf * np.ones((Nmax + 1, K))
    nxt = -np.ones((Nmax + 1, K), dtype=int)
    for k in range(K - 1):
        F[1, k] = Pstar[k, K - 1]
        nxt[1, k] = K - 1

    for n in range(2, Nmax + 1):
        for k in range(K - 1):
            best = -np.inf
            bestj = -1
            for j in range(k + 1, K - 1):
                val = F[n - 1, j] + Pstar[k, j]
                if val > best:
                    best = val
                    bestj = j
            if bestj != -1:
                F[n, k] = best
                nxt[n, k] = bestj

    bestP = np.zeros(Nmax + 1)
    bestk = np.zeros(Nmax + 1, dtype=int)
    for n in range(1, Nmax + 1):
        k = int(np.argmax(F[n, :K - 1]))
        bestP[n] = F[n, k]
        bestk[n] = k

    def ladder_for(n: int) -> list[float]:
        k = int(bestk[n])
        ladder = []
        curr = k
        for m in range(n, 0, -1):
            ladder.append(float(Eg_all[curr]))  # bottom->top ascending
            curr = int(nxt[m, curr])
        return ladder

    return Eg_all, Pstar, bestP, ladder_for


def windows_from_ladder(Eg_desc: list[float], Emax: float) -> list[tuple[float, float]]:
    """(Eg_low, Eg_high) windows for descending ladder (top->bottom)."""
    Eg_highs = [Emax] + Eg_desc[:-1]
    return list(zip(Eg_desc, Eg_highs))


def chain_power(spec: SpectralModel, Vs: np.ndarray, Jsun: np.ndarray, J0_up: np.ndarray, J0_down: np.ndarray, ERE: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Total power, currents, and downward radiative currents for a luminescent-coupling chain."""
    v = q * Vs / (kB * spec.Tc)
    expm1v = np.expm1(v)
    Jrad_down = J0_down * expm1v
    Jrec = (J0_up + J0_down) / ERE * expm1v

    Js_eff = Jsun.copy()
    Js_eff[1:] += Jrad_down[:-1]
    J = Js_eff - Jrec
    P = float(np.sum(Vs * J))
    return P, J, Jrad_down


def optimize_chain(spec: SpectralModel, Eg_desc: list[float], C: float, ERE: float,
                   mode: str = "reciprocal_no_mirrors", n_grid: int = 80, iters: int = 12) -> dict:
    """
    Coordinate-ascent MPP optimization for a coupled multijunction chain.
    mode:
      - "reciprocal_no_mirrors": two-sided emission + downward coupling
      - "nonreciprocal_ideal": suppress upward emission, keep downward coupling
    """
    windows = windows_from_ladder(Eg_desc, Emax=spec.Emax_eV)
    Jsun = np.array([q * spec.sun_photon_interval(Eg, EgH, C=C) for (Eg, EgH) in windows], dtype=float)
    J0_hemi = np.array([q * spec.cell_photon_interval(Eg, EgH, Omega=2 * math.pi) for (Eg, EgH) in windows], dtype=float)

    if mode == "reciprocal_no_mirrors":
        J0_up = J0_hemi.copy()
        J0_down = J0_hemi.copy()
    elif mode == "nonreciprocal_ideal":
        J0_up = np.zeros_like(J0_hemi)
        J0_down = J0_hemi.copy()
    else:
        raise ValueError("Unknown mode")

    # Initialize with independent-cell MPP voltages using J0_total
    Vs = []
    for i, (Eg, EgH) in enumerate(windows):
        Jsc = Jsun[i]
        J0 = (J0_up[i] + J0_down[i]) / ERE
        V, _, _ = mpp_from_Jsc_J0(Jsc, J0, Tc=spec.Tc)
        Vs.append(min(V, Eg * 0.999))
    Vs = np.array(Vs, dtype=float)

    # Coordinate ascent
    for _ in range(iters):
        P0, _, _ = chain_power(spec, Vs, Jsun, J0_up, J0_down, ERE=ERE)
        for i, (Eg, _) in enumerate(windows):
            grid = np.linspace(0, Eg * 0.999, n_grid)
            bestP = -1e99
            bestV = Vs[i]
            for Vcand in grid:
                Vs_tmp = Vs.copy()
                Vs_tmp[i] = Vcand
                P, _, _ = chain_power(spec, Vs_tmp, Jsun, J0_up, J0_down, ERE=ERE)
                if P > bestP:
                    bestP = P
                    bestV = Vcand
            Vs[i] = bestV
        P1, _, _ = chain_power(spec, Vs, Jsun, J0_up, J0_down, ERE=ERE)
        if abs(P1 - P0) / max(1e-9, abs(P0)) < 1e-7:
            break

    P, J, Jrad_down = chain_power(spec, Vs, Jsun, J0_up, J0_down, ERE=ERE)

    # Upward luminescence power (entropy-loss proxy)
    v = q * Vs / (kB * spec.Tc)
    expm1v = np.expm1(v)
    P0_hemi = np.array([spec.cell_power_interval(Eg, EgH, Omega=2 * math.pi) for (Eg, EgH) in windows], dtype=float)

    if mode == "reciprocal_no_mirrors":
        Plum_up = float(np.sum(P0_hemi * expm1v))
        Plum_down = float(np.sum(P0_hemi * expm1v))
    else:
        Plum_up = 0.0
        Plum_down = float(np.sum(P0_hemi * expm1v))

    # Coupling thermalization proxy: (downward radiative power) - V_{i+1} * J_LC,i
    Pdown_each = P0_hemi * expm1v
    therm = 0.0
    for i in range(len(Eg_desc) - 1):
        therm += Pdown_each[i] - Vs[i + 1] * Jrad_down[i]

    return dict(P=P, Vs=Vs, J=J, Jrad_down=Jrad_down, Plum_up=Plum_up, Plum_down=Plum_down, therm=float(therm))
