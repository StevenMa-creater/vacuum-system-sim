"""Test-Particle Monte Carlo (TPMC) for free-molecular flow.

In the molecular regime (Kn > ~0.5) molecules do not collide with each other, so
the gas is simulated by tracing independent test particles between walls
(the method used by CERN's Molflow+). Walls re-emit diffusely (Knudsen cosine
law). Each particle carries an equal share of the gas throughput Q, so wall-hit
counts convert to an absolute pressure:

    impingement rate  G = hits * (Q / (N k T)) / A_bin       [1/(m^2 s)]
    pressure          P = G * sqrt(2 pi m k T)               [Pa]

Two geometries are provided:
 * tube_transmission : transmission probability of a round tube (validated
   against Santeler's formula / Clausing's tabulation),
 * BoxChamber        : rectangular process chamber with outgassing walls and a
   circular pump port of capture probability alpha; returns wall pressure maps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

from .gas import Gas, K_B, N2, T_REF


def _cosine_dirs(n_vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample Knudsen cosine-law directions about unit normals n_vec (N,3)."""
    N = n_vec.shape[0]
    u, v = rng.random(N), rng.random(N)
    cos_t = np.sqrt(1.0 - u)
    sin_t = np.sqrt(u)
    phi = 2.0 * np.pi * v
    # orthonormal tangents
    a = np.where(np.abs(n_vec[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n_vec, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n_vec, t1)
    return (cos_t[:, None] * n_vec + (sin_t * np.cos(phi))[:, None] * t1
            + (sin_t * np.sin(phi))[:, None] * t2)


# --------------------------------------------------------------------------- tube
def tube_transmission(L: float, R: float, n_particles: int = 200_000,
                      seed: int = 0, n_zbins: int = 0) -> Tuple[float, float, np.ndarray]:
    """Transmission probability of a round tube (radius R, length L) by TPMC.

    Particles enter at z = 0 with a cosine distribution; walls are diffuse.
    Returns (W, standard error, wall-hit histogram along z if n_zbins > 0).
    """
    rng = np.random.default_rng(seed)
    N = n_particles
    r = R * np.sqrt(rng.random(N))
    th = 2 * np.pi * rng.random(N)
    pos = np.column_stack([r * np.cos(th), r * np.sin(th), np.zeros(N)])
    d = _cosine_dirs(np.tile([0.0, 0.0, 1.0], (N, 1)), rng)
    transmitted = 0
    zhits = np.zeros(max(n_zbins, 1))
    while pos.shape[0]:
        # intersection with cylinder x^2 + y^2 = R^2
        a = d[:, 0] ** 2 + d[:, 1] ** 2
        b = 2 * (pos[:, 0] * d[:, 0] + pos[:, 1] * d[:, 1])
        c = pos[:, 0] ** 2 + pos[:, 1] ** 2 - R ** 2
        disc = np.maximum(b * b - 4 * a * c, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_cyl = np.where(a > 1e-15, (-b + np.sqrt(disc)) / (2 * a), np.inf)
            t_end = np.where(d[:, 2] > 0, (L - pos[:, 2]) / d[:, 2],
                             np.where(d[:, 2] < 0, -pos[:, 2] / d[:, 2], np.inf))
        exits = t_end <= t_cyl
        out_top = exits & (d[:, 2] > 0)
        transmitted += int(out_top.sum())
        keep = ~exits
        pos = pos[keep] + t_cyl[keep, None] * d[keep]
        if n_zbins and pos.shape[0]:
            zhits += np.histogram(pos[:, 2], bins=n_zbins, range=(0, L))[0]
        normal = np.column_stack([-pos[:, 0], -pos[:, 1], np.zeros(len(pos))])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        pos[:, :2] += normal[:, :2] * 1e-12 * R   # nudge inside to avoid re-hit
        d = _cosine_dirs(normal, rng)
    W = transmitted / N
    return W, float(np.sqrt(W * (1 - W) / N)), zhits


# --------------------------------------------------------------------------- box
FACES = ("x0", "x1", "y0", "y1", "z0", "z1")   # z0 = floor (wafer/chuck plane)


@dataclass
class BoxChamber:
    """Rectangular chamber [0,Lx]x[0,Ly]x[0,Lz] with one circular pump port."""
    Lx: float
    Ly: float
    Lz: float
    port_face: str           # one of FACES
    port_center: Tuple[float, float]  # in-plane coordinates of port centre
    port_D: float
    alpha: float             # capture probability of the port (pump + spool)
    bins: int = 40

    def _face_geom(self, f: str):
        ax = {"x": 0, "y": 1, "z": 2}[f[0]]
        side = int(f[1])
        L = (self.Lx, self.Ly, self.Lz)
        inplane = [i for i in range(3) if i != ax]
        return ax, side, L, inplane

    def face_area(self, f: str) -> float:
        ax, _, L, ip = self._face_geom(f)
        return L[ip[0]] * L[ip[1]]

    @property
    def wall_area(self) -> float:
        return sum(self.face_area(f) for f in FACES) - np.pi * self.port_D ** 2 / 4

    def _in_port(self, f_idx: np.ndarray, pos: np.ndarray) -> np.ndarray:
        pf = FACES.index(self.port_face)
        ax, _, _, ip = self._face_geom(self.port_face)
        on = f_idx == pf
        dx = pos[:, ip[0]] - self.port_center[0]
        dy = pos[:, ip[1]] - self.port_center[1]
        return on & (dx * dx + dy * dy <= (self.port_D / 2) ** 2)

    def run(self, Q: float, n_particles: int = 200_000, gas: Gas = N2,
            T: float = T_REF, seed: int = 1, max_bounces: int = 100_000) -> "BoxResult":
        """Uniform wall outgassing Q (Pa m^3/s) pumped by the port.

        Returns per-face pressure maps (Pa) on a bins x bins grid.
        """
        rng = np.random.default_rng(seed)
        L = np.array([self.Lx, self.Ly, self.Lz])
        eps = 1e-9 * L.min()
        areas = np.array([self.face_area(f) for f in FACES])

        # ---- emission points: area-weighted faces, reject points inside the port
        pos = np.empty((0, 3)); fidx = np.empty(0, int)
        while pos.shape[0] < n_particles:
            m = int((n_particles - pos.shape[0]) * 1.1) + 10
            fi = rng.choice(6, size=m, p=areas / areas.sum())
            p = rng.random((m, 3)) * L
            ax = fi // 2; side = fi % 2
            p[np.arange(m), ax] = side * L[ax]
            ok = ~self._in_port(fi, p)
            pos = np.vstack([pos, p[ok]]); fidx = np.concatenate([fidx, fi[ok]])
        pos, fidx = pos[:n_particles], fidx[:n_particles]

        hits = {f: np.zeros((self.bins, self.bins)) for f in FACES}
        bounces_total = 0
        for _ in range(max_bounces):
            if pos.shape[0] == 0:
                break
            ax = fidx // 2; side = fidx % 2
            normal = np.zeros_like(pos)
            normal[np.arange(len(pos)), ax] = np.where(side == 0, 1.0, -1.0)
            d = _cosine_dirs(normal, rng)
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = np.where(d > 0, (L - pos) / d, np.where(d < 0, -pos / d, np.inf))
            hit_ax = np.argmin(tt, axis=1)
            tmin = tt[np.arange(len(pos)), hit_ax]
            pos = pos + tmin[:, None] * d
            hit_side = (d[np.arange(len(pos)), hit_ax] > 0).astype(int)
            # keep in-plane coordinates strictly inside the face (round-off at
            # edges would otherwise give t <= 0 on the next flight), then snap
            # the hit coordinate exactly onto the wall
            pos = np.clip(pos, eps, L - eps)
            pos[np.arange(len(pos)), hit_ax] = hit_side * L[hit_ax]
            fidx = hit_ax * 2 + hit_side
            bounces_total += len(pos)

            inport = self._in_port(fidx, pos)
            captured = inport & (rng.random(len(pos)) < self.alpha)
            # record wall impingements (ports excluded from pressure maps)
            wall = ~inport
            for k, f in enumerate(FACES):
                sel = wall & (fidx == k)
                if sel.any():
                    _, _, Lf, ip = self._face_geom(f)
                    h, _, _ = np.histogram2d(pos[sel, ip[0]], pos[sel, ip[1]], bins=self.bins,
                                             range=[[0, Lf[ip[0]]], [0, Lf[ip[1]]]])
                    hits[f] += h
            keep = ~captured
            pos, fidx = pos[keep], fidx[keep]

        flux_per_particle = Q / (n_particles * K_B * T)     # molecules/s per test particle
        fac = gas.impingement_pressure_factor(T)
        P = {}
        for f in FACES:
            _, _, Lf, ip = self._face_geom(f)
            A_bin = Lf[ip[0]] * Lf[ip[1]] / self.bins ** 2
            P[f] = hits[f] * flux_per_particle / A_bin * fac
        return BoxResult(self, P, hits, bounces_total / n_particles, Q, gas, T)


@dataclass
class BoxResult:
    chamber: BoxChamber
    P: Dict[str, np.ndarray]
    hits: Dict[str, np.ndarray]
    mean_bounces: float
    Q: float
    gas: Gas
    T: float

    def mean_wall_pressure(self) -> float:
        tot_h = sum(h.sum() for h in self.hits.values())
        # area-weighted mean over walls (port bins contain no hits; use wall area)
        P_sum = sum((self.P[f] * self.chamber.face_area(f) / self.chamber.bins ** 2).sum()
                    for f in FACES)
        return P_sum / self.chamber.wall_area if tot_h else 0.0

    def region_stats(self, face: str, center: Tuple[float, float], radius: float):
        """Mean, min, max and non-uniformity (max-min)/mean inside a disc on a face."""
        ch = self.chamber
        _, _, Lf, ip = ch._face_geom(face)
        n = ch.bins
        xc = (np.arange(n) + 0.5) * Lf[ip[0]] / n
        yc = (np.arange(n) + 0.5) * Lf[ip[1]] / n
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        m = (X - center[0]) ** 2 + (Y - center[1]) ** 2 <= radius ** 2
        v = self.P[face][m]
        h = self.hits[face][m]
        cv = v.std() / v.mean()                       # observed bin-to-bin scatter
        noise_cv = float(np.mean(1.0 / np.sqrt(np.maximum(h, 1))))  # Poisson MC noise
        phys_cv = float(np.sqrt(max(cv ** 2 - noise_cv ** 2, 0.0)))   # noise-corrected
        return dict(mean=v.mean(), min=v.min(), max=v.max(),
                    nonuniformity=(v.max() - v.min()) / v.mean(),
                    cv=cv, noise_cv=noise_cv, physical_cv=phys_cv)

    def point(self, face: str, xy: Tuple[float, float], radius: float = 0.03) -> float:
        return self.region_stats(face, xy, radius)["mean"]
