"""Validation of every model against closed-form results or literature values."""
import math

import numpy as np
import pytest

from vacsim import conductance as C
from vacsim.gas import AIR, N2, flow_regime
from vacsim.leak import analyse_rate_of_rise
from vacsim.pumpdown import Chamber, Stage, analytic_constant_speed, simulate
from vacsim.tpmc import BoxChamber, tube_transmission


def test_mean_speed_and_mfp():
    assert N2.mean_speed() == pytest.approx(470.6, rel=2e-3)
    # textbook: lambda * P ~ 6.6e-3 Pa m for air at 20 C
    assert AIR.mean_free_path(1.0) == pytest.approx(6.6e-3, rel=0.05)
    assert flow_regime(N2.knudsen(1e5, 0.04)) == "viscous"
    assert flow_regime(N2.knudsen(1e-3, 0.04)) == "molecular"


def test_orifice_conductance_textbook():
    # classic value: 11.6 L/s per cm^2 for air at 20 C
    D = 2 * math.sqrt(1e-4 / math.pi)
    assert C.orifice_molecular(D, AIR) * 1e3 == pytest.approx(11.6, rel=0.01)


@pytest.mark.parametrize("L_over_R,clausing", [(0.5, 0.8013), (1.0, 0.6720),
                                                (2.0, 0.5136), (10.0, 0.1909)])
def test_santeler_vs_clausing(L_over_R, clausing):
    assert C.tube_transmission_santeler(L_over_R, 1.0) == pytest.approx(clausing, rel=0.01)


@pytest.mark.parametrize("L_over_R", [1.0, 4.0])
def test_tpmc_tube_matches_santeler(L_over_R):
    W, se, _ = tube_transmission(L_over_R, 1.0, n_particles=100_000, seed=3)
    ref = C.tube_transmission_santeler(L_over_R, 1.0)
    assert abs(W - ref) < max(4 * se, 0.008)


def test_knudsen_interpolation_limits():
    D, L = 0.025, 1.0
    assert C.tube_conductance(D, L, 1e4) == pytest.approx(C.tube_viscous(D, L, 1e4), rel=0.02)
    assert C.tube_conductance(D, L, 1e-4) == pytest.approx(C.tube_molecular(D, L), rel=0.02)


def test_pumpdown_matches_analytic():
    V, S, Q = 0.05, 0.01, 1e-3
    ch = Chamber(V=V, A_wall=1.0, q_1h=0.0, Q_leak=Q)
    st = Stage("const", lambda P: S, line_D=10.0, line_L=1e-6, P_end=1e-30)
    res = simulate(ch, [st], t_end=60.0)
    ref = analytic_constant_speed(res.t, 101325.0, S * (1 - 1e-6), V, Q)
    # huge line => S_eff ~= S
    assert np.allclose(res.P, ref, rtol=2e-3)


def test_box_tpmc_isotropic_limit():
    """Small port in a cube: P must approach Q / (alpha * A_port * v/4)."""
    ch = BoxChamber(0.4, 0.4, 0.4, "z1", (0.2, 0.2), 0.04, alpha=0.5, bins=10)
    Q = 1e-4
    res = ch.run(Q, n_particles=20_000, seed=5)
    S_port = 0.5 * math.pi * 0.04 ** 2 / 4 * N2.mean_speed() / 4
    assert res.mean_wall_pressure() == pytest.approx(Q / S_port, rel=0.03)


def test_rate_of_rise_separates_leak_and_outgassing():
    V = 0.0625
    t = np.linspace(0, 600, 300)
    Q_leak = 2e-8  # Pa m3/s
    P = 1e-4 + Q_leak / V * t + 3e-3 * (1 - np.exp(-t / 80))
    P += np.random.default_rng(0).normal(0, 2e-6, t.size)
    r = analyse_rate_of_rise(t, P, V, spec_mbarls=1e-6)
    assert r.leak_rate == pytest.approx(Q_leak, rel=0.1)
    assert r.verdict == "PASS"
