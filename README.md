# vacuum-system-sim

**Design and simulation of a high-vacuum pumping system for a 300 mm wafer process chamber** —
pump-down dynamics, conductance across flow regimes, pump selection, free-molecular pressure
distribution (Test-Particle Monte Carlo) and rate-of-rise leak testing, in pure Python.

English | [中文](README.zh-CN.md)

Every model is checked against a closed-form result or literature data (`pytest`, 12 tests).

## What it answers

| Engineering question | Module | Method |
|---|---|---|
| Which flow regime am I in? | `gas.py` | mean free path, Knudsen number |
| How much does a line / valve / spool throttle the pump? | `conductance.py` | molecular (Clausing/Santeler), viscous (Poiseuille), transitional (Knudsen interpolation), Oatley combination |
| How long to reach crossover and base pressure? | `pumpdown.py` | stiff ODE `V dP/dt = -S_eff(P)·P + Q(t)` with outgassing `q·(1h/t)^n`, two-stage dry→turbo sequence |
| Is the pressure on the wafer uniform? Where should the gauge go? | `tpmc.py` | Test-Particle Monte Carlo (Molflow-type), diffuse walls, absolute pressure maps |
| Is it a real leak or just outgassing? | `leak.py` | rate-of-rise curve fit `P0 + a·t + b(1-e^(-t/τ))`, `Q_leak = V·a` |

## Case study (`examples/design_study.py`)

Chamber 500 × 500 × 250 mm (62.5 L), 1.5 m² unbaked stainless surfaces, 40 m³/h dry pump on a
2 m DN25 line, 1200 L/s turbo behind a DN200 gate valve + spool, crossover at 10 Pa.

![pumpdown](docs/figures/01_pumpdown.png)

| Result | Value |
|---|---|
| Time to crossover (10 Pa) | **77 s** |
| Time to 1e-4 Pa / 1e-5 Pa | **3.1 min / 31 min** |
| Spool transmission W (L/R = 2.5) | 0.461 |
| Effective turbo speed at the chamber | **870 L/s** (of 1200 L/s nominal) — TPMC independently gives 867–871 L/s |
| Foreline pressure at crossover | 98.5 Pa < 500 Pa turbo limit ✔ |
| Pressure after 4 h | 1.3e-6 Pa |

**Design findings**

1. **Roughing line sizing matters as much as pump size.** With an 80 m³/h pump, a DN16 line
   needs 141 s to crossover versus 30 s with DN40 — the viscous conductance (∝ D⁴·P) collapses
   near 10 Pa. Upsizing the line is cheaper than upsizing the pump.
   ![roughing](docs/figures/02_roughing_sizing.png)
2. **High vacuum is outgassing-limited.** Going from 1200 to 2000 L/s cuts time to 1e-5 Pa from
   31 to 22 min; cutting outgassing by 5× (cleaning, dry-N₂ venting) cuts it to **6 min**.
   ![turbo](docs/figures/03_turbo_vs_outgassing.png)
3. **Pump-port layout and wafer uniformity.** In molecular flow the wafer-plane pressure is
   nearly uniform, but a side port leaves a measurable gradient (noise-corrected bin std 0.92 %,
   max–min 4.4 %) while a symmetric top port gives 0.33 %. A side-wall gauge reads within
   1.1–1.4 % of the wafer pressure, so it is a valid process reference here.
   ![map](docs/figures/05_pressure_map.png)
4. **Leak qualification.** The rate-of-rise fit separates a 5e-7 mbar·L/s real leak (linear
   term) from saturating desorption, which a single ΔP/Δt reading would confuse.
   ![ror](docs/figures/06_rate_of_rise.png)

## Validation

| Check | Reference | Result |
|---|---|---|
| Orifice conductance, air 20 °C | 11.6 L/(s·cm²) | 11.6 ✔ |
| Mean free path × P, air | 6.6e-3 Pa·m | within 5 % ✔ |
| Tube transmission, Santeler formula | Clausing table, L/R 0.5–10 | < 1 % ✔ |
| Tube transmission, TPMC | Clausing table | −0.7 … +0.1 % ✔ |
| Pump-down ODE | exact `P = Q/S + (P0−Q/S)e^(−St/V)` | rtol 2e-3 ✔ |
| Box TPMC, small port | isotropic limit `P = Q/(α·A·v̄/4)` | within 3 % ✔ |
| Box TPMC effective speed | Oatley analytic 870 L/s | 867–871 L/s ✔ |

![tpmc](docs/figures/04_tpmc_validation.png)

Self-checking found and fixed two TPMC bugs during development (particles prevented from
reaching the opposite wall; edge round-off) — both caught by the isotropic-limit test.

## Run

```bash
pip install -r requirements.txt
pytest -q                          # 12 validation tests
python examples/design_study.py    # ~2 min, writes docs/figures and docs/results.json
```

## Limitations

- Lumped (well-mixed) chamber in the pump-down model; TPMC covers the free-molecular regime only
  (no DSMC for the transitional regime).
- Pump curves are generic parametric models — replace with vendor curves for a real selection.
- Outgassing rate `q_1h = 3e-6 Pa·m³/(s·m²)` is an order-of-magnitude value for cleaned, unbaked
  stainless steel; literature values vary by ~10×, and water vapour is the dominant real gas load.
- Box geometry; a CAD-imported mesh (e.g. Molflow+, COMSOL Molecular Flow) would be the next step.

MIT License
