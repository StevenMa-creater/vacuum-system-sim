"""Conductance of orifices and round tubes, m^3/s.

Molecular flow   : C = W * A * v/4, with W the transmission probability.
Viscous flow     : Hagen-Poiseuille, C = pi D^4 Pbar / (128 mu L).
Transitional     : Knudsen's semi-empirical interpolation between both limits.
"""
from __future__ import annotations

import math

from .gas import Gas, N2, T_REF


def orifice_molecular(D: float, gas: Gas = N2, T: float = T_REF) -> float:
    """Molecular-flow conductance of a thin circular orifice of diameter D."""
    return gas.mean_speed(T) / 4.0 * math.pi * D ** 2 / 4.0


def tube_transmission_santeler(L: float, R: float) -> float:
    """Transmission probability of a round tube (Santeler 1986, error < 0.7 %)."""
    if L <= 0:
        return 1.0
    Lp = L * (1.0 + 1.0 / (3.0 + 3.0 * L / (7.0 * R)))
    return 1.0 / (1.0 + 3.0 * Lp / (8.0 * R))


def tube_molecular(D: float, L: float, gas: Gas = N2, T: float = T_REF) -> float:
    """Molecular-flow conductance of a round tube including the entrance effect."""
    return tube_transmission_santeler(L, D / 2.0) * orifice_molecular(D, gas, T)


def tube_viscous(D: float, L: float, P_mean: float, gas: Gas = N2) -> float:
    """Hagen-Poiseuille conductance of a long round tube (laminar, viscous)."""
    return math.pi * D ** 4 * P_mean / (128.0 * gas.viscosity * L)


def tube_conductance(D: float, L: float, P_mean: float, gas: Gas = N2,
                     T: float = T_REF) -> float:
    """Conductance valid in all regimes (Knudsen interpolation).

    C = C_visc + C_mol * (1 + 2.507 r/lambda) / (1 + 3.095 r/lambda)
    which tends to C_mol for lambda >> r and to C_visc for lambda << r.
    """
    r = D / 2.0
    lam = gas.mean_free_path(P_mean, T)
    x = r / lam
    c_mol = tube_molecular(D, L, gas, T)
    c_vis = tube_viscous(D, L, P_mean, gas)
    return c_vis + c_mol * (1.0 + 2.507 * x) / (1.0 + 3.095 * x)


def series(*C: float) -> float:
    """Series combination 1/C = sum(1/Ci) (conservative for molecular flow)."""
    return 1.0 / sum(1.0 / c for c in C)


def parallel(*C: float) -> float:
    return sum(C)


def effective_speed(S: float, C: float) -> float:
    """Effective pumping speed at the chamber: 1/S_eff = 1/S + 1/C."""
    return S * C / (S + C)


def oatley_combine(*W: float) -> float:
    """Combine transmission/capture probabilities of elements in series (Oatley).

    1/W_tot - 1 = sum(1/W_i - 1). Avoids double-counting entrance conductance,
    unlike the simple 1/C series rule.
    """
    return 1.0 / (1.0 + sum(1.0 / w - 1.0 for w in W))
