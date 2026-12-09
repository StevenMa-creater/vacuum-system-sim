"""Design study: high-vacuum pumping system for a 300 mm wafer process chamber.

Run:  python examples/design_study.py      (about 2 minutes)
Outputs figures to docs/figures/ and a results summary to docs/results.md.
"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vacsim import conductance as C                       # noqa: E402
from vacsim.gas import N2                                  # noqa: E402
from vacsim.leak import analyse_rate_of_rise               # noqa: E402
from vacsim.pumpdown import Chamber, Stage, simulate       # noqa: E402
from vacsim.pumps import DryPump, TurboPump, m3h, ls       # noqa: E402
from vacsim.tpmc import BoxChamber, tube_transmission      # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
R = {}

# ----------------------------------------------------------------- design basis
LX, LY, LZ = 0.50, 0.50, 0.25          # chamber inner dimensions, m
V = LX * LY * LZ                       # 62.5 L
A_BOX = 2 * (LX * LY + LX * LZ + LY * LZ)
A_WALL = 1.5                           # incl. chuck, shields, fixtures, m^2
Q1H = 3.0e-6                           # unbaked, cleaned stainless, Pa m^3/(s m^2) @ 1 h
P_CROSS = 10.0                         # roughing -> turbo crossover, Pa
SPOOL_D, SPOOL_L = 0.20, 0.25          # DN200 gate valve + spool to the turbo
T_END = 4 * 3600.0
R["design_basis"] = dict(V_L=V * 1e3, A_wall_m2=A_WALL, q_1h=Q1H, P_cross_Pa=P_CROSS)

W_SPOOL = C.tube_transmission_santeler(SPOOL_L, SPOOL_D / 2)
A_INLET = math.pi * SPOOL_D ** 2 / 4
S_ENTRANCE = A_INLET * N2.mean_speed() / 4                # ideal aperture speed


def turbo_effective(turbo: TurboPump):
    """Effective speed at the chamber, combining spool and pump by Oatley's rule."""
    def s(P):
        alpha = min(turbo.speed(P) / S_ENTRANCE, 1.0)
        return C.oatley_combine(W_SPOOL, alpha) * S_ENTRANCE
    return s


def run(dry_m3h=40.0, rough_D=0.024, rough_L=2.0, turbo_ls=1200.0, q1h=Q1H):
    ch = Chamber(V=V, A_wall=A_WALL, q_1h=q1h, Q_leak=1e-9)
    dry = DryPump(m3h(dry_m3h), P_ult=2.0)
    turbo = TurboPump(ls(turbo_ls), inlet_D=SPOOL_D)
    st = [Stage("roughing", dry.speed, rough_D, rough_L, P_CROSS),
          Stage("turbo", turbo_effective(turbo), None, None, 1e-30)]
    return simulate(ch, st, T_END), dry, turbo


# ------------------------------------------------------------ 1 baseline pumpdown
base, dry, turbo = run()
t_cross = base.stage_end_times[0]
targets = [1e-3, 1e-4, 1e-5]
R["baseline"] = dict(
    t_crossover_s=round(t_cross, 1),
    **{f"t_to_{p:.0e}_Pa_min": round(base.time_to(p) / 60, 1) for p in targets},
    P_at_1h_Pa=float(np.interp(3600, base.t, base.P)),
    P_at_4h_Pa=float(base.P[-1]),
    S_eff_turbo_Ls=round(turbo_effective(turbo)(1e-5) * 1e3, 0),
    W_spool=round(W_SPOOL, 3))

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for k, (lab, c) in enumerate([("roughing (dry pump)", "C1"), ("high vacuum (turbo)", "C0")]):
    m = base.stage == k
    ax.loglog(np.maximum(base.t[m], 0.1), base.P[m], c, lw=2, label=lab)
ax.axvline(t_cross, ls=":", c="gray")
ax.text(t_cross * 1.1, 3e3, f"crossover\n{t_cross:.0f} s", fontsize=8)
for p in targets:
    tt = base.time_to(p)
    ax.plot(tt, p, "ko", ms=3)
    ax.annotate(f"{p:.0e} Pa @ {tt/60:.1f} min", (tt, p), xytext=(6, 4),
                textcoords="offset points", fontsize=8)
ax.set_xlabel("time since start of pump-down [s]")
ax.set_ylabel("chamber pressure [Pa]")
ax.set_title("Pump-down of a 62.5 L wafer chamber (40 m3/h dry + 1200 L/s turbo)")
ax.set_xlim(0.1, T_END * 3); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(f"{FIG}/01_pumpdown.png"); plt.close(fig)

# ------------------------------------------------ 2 roughing line & dry pump sizing
lines = {"DN16 (16 mm)": 0.016, "DN25 (24 mm)": 0.024, "DN40 (40 mm)": 0.040}
pumps = [20.0, 40.0, 80.0]
tbl = {}
for ln, D in lines.items():
    tbl[ln] = [run(dry_m3h=s, rough_D=D)[0].stage_end_times[0] for s in pumps]
R["roughing_time_to_crossover_s"] = {k: dict(zip([f"{p:.0f} m3/h" for p in pumps],
                                              [round(v, 1) for v in vals]))
                                     for k, vals in tbl.items()}
fig, ax = plt.subplots(figsize=(6.0, 3.4))
w = 0.25
for i, (ln, vals) in enumerate(tbl.items()):
    ax.bar(np.arange(3) + (i - 1) * w, vals, w, label=ln)
    for j, v in enumerate(vals):
        ax.text(j + (i - 1) * w, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(range(3), [f"{p:.0f} m3/h dry pump" for p in pumps])
ax.set_ylabel(f"time to crossover ({P_CROSS:.0f} Pa) [s]")
ax.set_title("Roughing: line diameter matters as much as pump size (2 m line)")
ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/02_roughing_sizing.png"); plt.close(fig)

# --------------------------------------------- 3 turbo size vs outgassing control
cases = {}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for ls_, q, sty in [(700, Q1H, "C2--"), (1200, Q1H, "C0-"), (2000, Q1H, "C3--"),
                    (1200, Q1H / 5, "k-")]:
    r = run(turbo_ls=ls_, q1h=q)[0]
    lab = f"{ls_} L/s turbo" + (", outgassing /5 (clean+dry N2 vent)" if q != Q1H else "")
    m = r.t > 60
    ax.loglog(r.t[m] / 60, r.P[m], sty, label=lab)
    t5 = r.time_to(1e-5)
    cases[lab] = {"t_to_1e-5_Pa_min": None if t5 is None else round(t5 / 60, 1),
                      "P_at_4h_Pa": float(r.P[-1])}
R["turbo_vs_outgassing"] = cases
ax.axhline(1e-5, c="gray", ls=":")
ax.set_xlabel("time [min]"); ax.set_ylabel("chamber pressure [Pa]")
ax.set_title("High vacuum is outgassing-limited: bigger turbo, diminishing returns")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{FIG}/03_turbo_vs_outgassing.png")
plt.close(fig)

# ------------------------------------------------------------ 4 foreline check
Q_cross = P_CROSS * turbo_effective(turbo)(P_CROSS)
S_fore = C.effective_speed(dry.speed(50.0), C.tube_conductance(0.024, 2.0, 50.0))
P_fore = Q_cross / S_fore
R["foreline_check"] = dict(Q_at_crossover_Pa_m3s=round(Q_cross, 3),
                           foreline_pressure_Pa=round(P_fore, 1),
                           turbo_max_foreline_Pa=turbo.P_fore_max,
                           ok=bool(P_fore < turbo.P_fore_max))

# ------------------------------------------------------ 5 TPMC tube validation
LR = [0.5, 1, 2, 4, 10]
clausing = {0.5: 0.8013, 1: 0.6720, 2: 0.5136, 4: 0.3589, 10: 0.1909}
tp = [tube_transmission(x, 1.0, n_particles=200_000, seed=11)[:2] for x in LR]
R["tpmc_tube_validation"] = {f"L/R={x}": dict(TPMC=round(w, 4), se=round(s, 4),
                                              Clausing=clausing[x],
                                              err_pct=round(100 * (w / clausing[x] - 1), 2))
                             for x, (w, s) in zip(LR, tp)}
xs = np.geomspace(0.1, 30, 200)
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.semilogx(xs, [C.tube_transmission_santeler(x, 1) for x in xs], "k-", lw=1, label="Santeler formula")
ax.semilogx(list(clausing), list(clausing.values()), "s", mfc="none", c="C1", ms=8, label="Clausing table")
ax.errorbar(LR, [w for w, _ in tp], yerr=[3 * s for _, s in tp], fmt="o", c="C0", ms=4,
            label="this TPMC (200k particles)")
ax.set_xlabel("tube length / radius  L/R"); ax.set_ylabel("transmission probability W")
ax.set_title("TPMC validation: molecular-flow transmission of a round tube")
ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/04_tpmc_validation.png"); plt.close(fig)

# ------------------------------------------- 6 chamber pressure map, 2 port layouts
Q_box = Q1H * A_BOX                    # wall outgassing at t = 1 h
alpha_eff = C.oatley_combine(W_SPOOL, min(turbo.S0 / S_ENTRANCE, 1.0))
wafer_c, wafer_r = (LX / 2, LY / 2), 0.150
layouts = {
    "side port (wall x=0)": BoxChamber(LX, LY, LZ, "x0", (LY / 2, LZ / 2), SPOOL_D, alpha_eff, bins=20),
    "top port (lid centre)": BoxChamber(LX, LY, LZ, "z1", (LX / 2, LY / 2), SPOOL_D, alpha_eff, bins=20),
}
maps = {}
R["pressure_map"] = {}
for name, ch in layouts.items():
    res = ch.run(Q_box, n_particles=1_000_000, seed=7)
    wafer = res.region_stats("z0", wafer_c, wafer_r)
    gauge = res.point("y1", (LX * 0.8, LZ / 2), 0.03)      # gauge on side wall, far side
    S_sim = Q_box / res.mean_wall_pressure()
    R["pressure_map"][name] = dict(
        wafer_mean_Pa=float(wafer["mean"]),
        wafer_max_min_pct=round(100 * wafer["nonuniformity"], 2),
        wafer_physical_std_pct=round(100 * wafer["physical_cv"], 2),
        mc_noise_std_pct=round(100 * wafer["noise_cv"], 2),
        gauge_Pa=float(gauge), gauge_over_wafer=round(gauge / wafer["mean"], 3),
        S_eff_TPMC_Ls=round(S_sim * 1e3, 0), mean_bounces=round(res.mean_bounces, 0))
    maps[name] = res.P["z0"]
R["pressure_map"]["alpha_eff"] = round(alpha_eff, 3)
R["pressure_map"]["S_eff_analytic_Ls"] = round(alpha_eff * S_ENTRANCE * 1e3, 0)

vmin = min(m.min() for m in maps.values()); vmax = max(m.max() for m in maps.values())
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4))
for ax, (name, P) in zip(axs, maps.items()):
    im = ax.imshow(P.T * 1e6, origin="lower", extent=[0, LX * 1e3, 0, LY * 1e3],
                   vmin=vmin * 1e6, vmax=vmax * 1e6, cmap="viridis")
    ax.add_patch(plt.Circle((wafer_c[0] * 1e3, wafer_c[1] * 1e3), wafer_r * 1e3, fill=False,
                            ec="w", ls="--"))
    st = R["pressure_map"][name]
    ax.set_title(f"{name}\nwafer max-min {st['wafer_max_min_pct']} % (MC noise {st['mc_noise_std_pct']} %)", fontsize=8.5)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.grid(False)
fig.colorbar(im, ax=axs, label="floor (wafer-plane) pressure [uPa]")
fig.suptitle("TPMC pressure map on the wafer plane at t = 1 h (dashed: 300 mm wafer)", fontsize=9)
fig.savefig(f"{FIG}/05_pressure_map.png", bbox_inches="tight"); plt.close(fig)

# --------------------------------------------------------- 7 rate-of-rise leak test
rng = np.random.default_rng(2)
t = np.linspace(0, 900, 300)
fig, ax = plt.subplots(figsize=(5.8, 3.4))
R["rate_of_rise"] = {}
for lab, Ql, c in [("tight chamber (outgassing only)", 0.0, "C0"),
                   ("real leak 5e-7 mbar L/s", 5e-8, "C3")]:
    P = 2e-4 + Ql / V * t + 4e-3 * (1 - np.exp(-t / 120)) + rng.normal(0, 3e-6, t.size)
    r = analyse_rate_of_rise(t, P, V, spec_mbarls=1e-7)
    R["rate_of_rise"][lab] = dict(leak_mbarls=float(f"{r.leak_rate_mbarls:.3g}"),
                                  tau_s=round(r.tau, 0), verdict=r.verdict)
    ax.plot(t, P * 1e3, ".", ms=2, c=c, label=f"{lab}: fitted leak {r.leak_rate_mbarls:.1e} mbar L/s ({r.verdict.split(':')[0]})")
ax.set_xlabel("time after isolation [s]"); ax.set_ylabel("pressure [mPa]")
ax.set_title("Rate-of-rise test: separating a real leak from outgassing")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{FIG}/06_rate_of_rise.png"); plt.close(fig)

with open(os.path.join(ROOT, "docs", "results.json"), "w") as f:
    json.dump(R, f, indent=2, default=float)
print(json.dumps(R, indent=2, default=float))
