"""Transient pump-down of a vacuum chamber.

Mass balance (isothermal, well-mixed chamber):

    V dP/dt = -S_eff(P) * P + Q_gas(t)

Q_gas = wall outgassing q(t) * A + leak. Outgassing of unbaked metals follows
q(t) = q_1h * (3600 s / t)^n with n ~ 1. The ODE is integrated in ln(P), which
keeps the stiff 9-decade pressure range well conditioned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np
from scipy.integrate import solve_ivp

from .conductance import effective_speed, tube_conductance
from .gas import ATM, Gas, N2


@dataclass
class Chamber:
    V: float                  # volume, m^3
    A_wall: float             # internal surface area, m^2
    q_1h: float = 3.0e-6      # outgassing rate after 1 h, Pa m^3 / (s m^2)
    n: float = 1.0            # outgassing decay exponent
    Q_leak: float = 1.0e-9    # real leak, Pa m^3/s
    t_min: float = 10.0       # s, regularises q(t) at t -> 0

    def gas_load(self, t: float) -> float:
        q = self.q_1h * (3600.0 / max(t, self.t_min)) ** self.n
        return q * self.A_wall + self.Q_leak


@dataclass
class Stage:
    """One pumping stage: a pump connected through a round line (D, L)."""
    name: str
    speed: Callable[[float], float]   # S(P), m^3/s
    line_D: Optional[float]           # None: speed() is already the effective speed
    line_L: Optional[float]
    P_end: float                      # stop this stage when P <= P_end, Pa
    gas: Gas = N2

    def S_eff(self, P: float) -> float:
        if self.line_D is None:
            return self.speed(P)
        C = tube_conductance(self.line_D, self.line_L, P, self.gas)
        return effective_speed(self.speed(P), C)


@dataclass
class PumpdownResult:
    t: np.ndarray
    P: np.ndarray
    stage: np.ndarray
    stage_end_times: List[float] = field(default_factory=list)

    def time_to(self, P_target: float) -> Optional[float]:
        idx = np.nonzero(self.P <= P_target)[0]
        if idx.size == 0:
            return None
        i = idx[0]
        if i == 0:
            return float(self.t[0])
        # log-linear interpolation between samples
        p0, p1 = math.log(self.P[i - 1]), math.log(self.P[i])
        f = (math.log(P_target) - p0) / (p1 - p0)
        return float(self.t[i - 1] + f * (self.t[i] - self.t[i - 1]))


def simulate(chamber: Chamber, stages: List[Stage], t_end: float,
             P0: float = ATM, n_points: int = 400) -> PumpdownResult:
    """Run the stages in sequence until each reaches its P_end, or until t_end."""
    t0, y0 = 0.0, math.log(P0)
    ts, Ps, ks, ends = [], [], [], []
    for k, st in enumerate(stages):
        def rhs(t, y, st=st):
            P = math.exp(y[0])
            return [(chamber.gas_load(t) - st.S_eff(P) * P) / (chamber.V * P)]

        def hit(t, y, st=st):
            return y[0] - math.log(st.P_end)
        hit.terminal, hit.direction = True, -1

        grid = np.geomspace(max(t0, 1e-2), t_end, n_points)
        t_eval = np.concatenate([[t0], grid[grid > t0]])
        sol = solve_ivp(rhs, (t0, t_end), [y0], method="LSODA", t_eval=t_eval,
                        events=hit, rtol=1e-8, atol=1e-10)
        if not sol.success:
            raise RuntimeError(sol.message)
        tt, yy = list(sol.t), list(sol.y[0])
        if sol.t_events[0].size:
            tt.append(float(sol.t_events[0][0]))
            yy.append(float(sol.y_events[0][0][0]))
        ts += tt
        Ps += [math.exp(v) for v in yy]
        ks += [k] * len(tt)
        t0, y0 = tt[-1], yy[-1]
        ends.append(t0)
        if t0 >= t_end:
            break
    return PumpdownResult(np.array(ts), np.array(Ps), np.array(ks), ends)


def analytic_constant_speed(t, P0: float, S: float, V: float, Q: float = 0.0):
    """Exact solution for constant S and constant Q: P = Q/S + (P0 - Q/S) e^(-St/V)."""
    t = np.asarray(t, dtype=float)
    return Q / S + (P0 - Q / S) * np.exp(-S * t / V)
