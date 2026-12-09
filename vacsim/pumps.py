"""Pumping-speed curves S(P) in m^3/s."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DryPump:
    """Dry roughing pump: S(P) = S0 * (1 - P_ult / P), zero at the ultimate pressure."""
    S0: float            # nominal speed, m^3/s
    P_ult: float = 2.0   # ultimate pressure, Pa
    name: str = "dry pump"

    def speed(self, P: float) -> float:
        return max(self.S0 * (1.0 - self.P_ult / P), 0.0)


@dataclass
class TurboPump:
    """Turbomolecular pump: full speed in molecular flow, roll-off above P_knee.

    S(P) = S0 / (1 + P / P_knee). Requires a backing pump; foreline tolerance
    P_fore_max is checked separately.
    """
    S0: float                 # nominal N2 speed, m^3/s
    inlet_D: float = 0.200    # inlet flange inner diameter, m (DN200)
    P_knee: float = 0.5       # Pa
    P_fore_max: float = 500.0 # maximum backing pressure, Pa
    name: str = "turbo pump"

    def speed(self, P: float) -> float:
        return self.S0 / (1.0 + P / self.P_knee)


def m3h(x: float) -> float:
    """m^3/h -> m^3/s"""
    return x / 3600.0


def ls(x: float) -> float:
    """L/s -> m^3/s"""
    return x / 1000.0
