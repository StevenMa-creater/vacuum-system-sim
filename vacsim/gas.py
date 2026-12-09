"""Gas properties and kinetic-theory quantities (SI units throughout)."""
from __future__ import annotations

import math
from dataclasses import dataclass

K_B = 1.380649e-23        # Boltzmann constant, J/K
R_GAS = 8.314462618       # molar gas constant, J/(mol K)
N_A = 6.02214076e23       # Avogadro constant, 1/mol
T_REF = 293.15            # reference temperature, K
ATM = 101325.0            # Pa


@dataclass(frozen=True)
class Gas:
    name: str
    molar_mass: float     # kg/mol
    diameter: float       # kinetic (hard-sphere) diameter, m
    viscosity: float      # dynamic viscosity at ~293 K, Pa s

    @property
    def molecule_mass(self) -> float:
        return self.molar_mass / N_A

    def mean_speed(self, T: float = T_REF) -> float:
        """Mean thermal speed v = sqrt(8RT / (pi M)), m/s."""
        return math.sqrt(8.0 * R_GAS * T / (math.pi * self.molar_mass))

    def mean_free_path(self, P: float, T: float = T_REF) -> float:
        """Hard-sphere mean free path lambda = kT / (sqrt(2) pi d^2 P), m."""
        return K_B * T / (math.sqrt(2.0) * math.pi * self.diameter ** 2 * P)

    def knudsen(self, P: float, D: float, T: float = T_REF) -> float:
        """Knudsen number Kn = lambda / D for characteristic size D."""
        return self.mean_free_path(P, T) / D

    def impingement_pressure_factor(self, T: float = T_REF) -> float:
        """sqrt(2 pi m k T): converts wall impingement rate (1/m^2/s) to pressure (Pa)."""
        return math.sqrt(2.0 * math.pi * self.molecule_mass * K_B * T)


N2 = Gas("N2", 28.0134e-3, 3.75e-10, 1.76e-5)
AIR = Gas("air", 28.96e-3, 3.72e-10, 1.81e-5)
HE = Gas("He", 4.0026e-3, 2.19e-10, 1.96e-5)
H2 = Gas("H2", 2.016e-3, 2.75e-10, 0.88e-5)
H2O = Gas("H2O", 18.015e-3, 4.60e-10, 0.97e-5)

GASES = {g.name: g for g in (N2, AIR, HE, H2, H2O)}


def flow_regime(Kn: float) -> str:
    """Classify the flow regime from the Knudsen number."""
    if Kn < 0.01:
        return "viscous"
    if Kn > 0.5:
        return "molecular"
    return "transitional"
