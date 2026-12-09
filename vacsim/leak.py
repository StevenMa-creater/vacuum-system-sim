"""Rate-of-rise (pressure-rise) leak test.

With the chamber valved off, V dP/dt = Q_leak + Q_outgas(t).
 * A real leak gives a constant slope (linear rise) until P approaches ~atm.
 * Outgassing / desorption gives a rise that saturates toward an equilibrium
   vapour pressure (slope decays with time).
Fitting P(t) = P0 + a t + b (1 - exp(-t/tau)) separates the two contributions:
the leak rate is Q_leak = V * a.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


def _model(t, P0, a, b, tau):
    return P0 + a * t + b * (1.0 - np.exp(-t / tau))


@dataclass
class RorResult:
    leak_rate: float          # Pa m^3/s
    leak_rate_mbarls: float   # mbar L/s (common industry unit)
    outgas_amplitude: float   # Pa
    tau: float                # s
    slope_ratio: float        # late slope / early slope (1 -> pure leak, <<1 -> outgassing)
    verdict: str


def analyse_rate_of_rise(t, P, V: float, spec_mbarls: float = 1e-6) -> RorResult:
    t, P = np.asarray(t, float), np.asarray(P, float)
    n = len(t)
    early = np.polyfit(t[: n // 4], P[: n // 4], 1)[0]
    late = np.polyfit(t[-n // 4:], P[-n // 4:], 1)[0]
    p0 = [P[0], max(late, 1e-15), max(P[-1] - P[0], 1e-12), (t[-1] - t[0]) / 5]
    popt, _ = curve_fit(_model, t, P, p0=p0,
                        bounds=([0, 0, 0, 1e-3], [np.inf, np.inf, np.inf, np.inf]),
                        maxfev=20000)
    Q = V * popt[1]
    Q_mbarls = Q * 10.0  # 1 Pa m^3/s = 10 mbar L/s
    verdict = "PASS" if Q_mbarls <= spec_mbarls else "FAIL: real leak above spec"
    return RorResult(Q, Q_mbarls, popt[2], popt[3], late / early if early else np.nan, verdict)
