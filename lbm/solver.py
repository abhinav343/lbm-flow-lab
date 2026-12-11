"""A small, tested 2D lattice Boltzmann solver (D2Q9, BGK collision).

Boundaries:
- periodic edges by default;
- solid obstacles and walls with half-way bounce-back (the wall sits half a cell from the fluid node);
- optional velocity inlet (Zou and He 1997) on the left and zero-gradient outlet on the right;
- optional uniform body force with the Guo et al. (2002) forcing term.

Collision: single-relaxation-time BGK, or two-relaxation-time TRT (Ginzburg et al. 2008).
TRT's "magic" parameter Lambda = (tau+ - 1/2)(tau- - 1/2) is 1/4 by default, the most stable
choice; Lambda = 3/16 puts the bounce-back wall exactly half way for every viscosity, so channel
flow comes out exact to round-off.

All quantities are in lattice units (dx = dt = 1).
"""
from __future__ import annotations

import numpy as np

from .lattice import C, OPP, W, equilibrium, moments, viscosity


class LBM:
    def __init__(self, nx: int, ny: int, tau: float, solid=None, force=(0.0, 0.0),
                 inlet_velocity: float | None = None, collision: str = "bgk", magic: float = 0.25):
        if tau <= 0.5:
            raise ValueError("tau must be above 0.5 (viscosity must be positive)")
        if collision not in ("bgk", "trt"):
            raise ValueError("collision must be 'bgk' or 'trt'")
        self.nx, self.ny, self.tau = nx, ny, tau
        self.collision = collision
        # TRT: tau_minus sets the antisymmetric relaxation through Lambda = (tau+ - 1/2)(tau- - 1/2)
        self.tau_minus = 0.5 + magic / (tau - 0.5) if collision == "trt" else tau
        self.nu = viscosity(tau)
        self.solid = np.zeros((nx, ny), bool) if solid is None else np.asarray(solid, bool)
        self.fluid = ~self.solid
        self.force = np.asarray(force, float)
        self.inlet_velocity = inlet_velocity
        # links from a fluid node into a solid node, per direction
        self._hits = [np.roll(self.solid, (-C[i, 0], -C[i, 1]), axis=(0, 1)) & self.fluid
                      for i in range(9)]
        self.f = equilibrium(np.ones((nx, ny)), np.zeros((nx, ny)), np.zeros((nx, ny)))
        self.time = 0
        self.last_force_on_solid = np.zeros(2)

    def set_state(self, rho, ux, uy):
        self.f = equilibrium(rho, ux, uy)

    def macroscopic(self):
        rho, ux, uy = moments(self.f, self.force)
        ux = np.where(self.solid, 0.0, ux)
        uy = np.where(self.solid, 0.0, uy)
        return rho, ux, uy

    def _source(self, ux, uy):
        """Guo forcing term S_i (split into even and odd parts for TRT)."""
        fx, fy = self.force
        S = np.empty_like(self.f)
        for i in range(9):
            cx, cy = C[i]
            cu = cx * ux + cy * uy
            S[i] = W[i] * (3.0 * ((cx - ux) * fx + (cy - uy) * fy) + 9.0 * cu * (cx * fx + cy * fy))
        even, odd = 0.5 * (S + S[OPP]), 0.5 * (S - S[OPP])
        return (1.0 - 0.5 / self.tau) * even + (1.0 - 0.5 / self.tau_minus) * odd

    def _collide(self, feq):
        if self.collision == "bgk":
            return self.f - (self.f - feq) / self.tau
        f, fo = self.f, self.f[OPP]
        qe, qo = feq, feq[OPP]
        even = 0.5 * (f + fo) - 0.5 * (qe + qo)
        odd = 0.5 * (f - fo) - 0.5 * (qe - qo)
        return f - even / self.tau - odd / self.tau_minus

    def step(self, n: int = 1):
        for _ in range(n):
            self._step()

    def _step(self):
        rho, ux, uy = moments(self.f, self.force)
        feq = equilibrium(rho, ux, uy)
        fpost = self._collide(feq)
        if self.force.any():
            fpost += self._source(ux, uy)
        # streaming
        fnew = np.empty_like(fpost)
        for i in range(9):
            fnew[i] = np.roll(fpost[i], (C[i, 0], C[i, 1]), axis=(0, 1))
        # half-way bounce-back; momentum exchange gives the force on the solid
        fx = fy = 0.0
        for i in range(1, 9):
            hit = self._hits[i]
            if hit.any():
                out = fpost[i][hit]
                fnew[OPP[i]][hit] = out
                fx += 2.0 * C[i, 0] * out.sum()
                fy += 2.0 * C[i, 1] * out.sum()
        self.last_force_on_solid = np.array([fx, fy])
        if self.inlet_velocity is not None:
            self._zou_he_inlet(fnew, self.inlet_velocity)
            # zero-gradient outlet for the populations entering from the right
            for i in (3, 6, 7):
                fnew[i, -1, :] = fnew[i, -2, :]
        self.f = fnew
        self.time += 1

    @staticmethod
    def _zou_he_inlet(f, U):
        f0, f2, f3, f4, f6, f7 = (f[i, 0, :] for i in (0, 2, 3, 4, 6, 7))
        rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - U)
        f[1, 0, :] = f3 + (2.0 / 3.0) * rho * U
        f[5, 0, :] = f7 - 0.5 * (f2 - f4) + rho * U / 6.0
        f[8, 0, :] = f6 + 0.5 * (f2 - f4) + rho * U / 6.0

    def vorticity(self):
        _, ux, uy = self.macroscopic()
        w = (np.roll(uy, -1, 0) - np.roll(uy, 1, 0)) / 2 - (np.roll(ux, -1, 1) - np.roll(ux, 1, 1)) / 2
        if self.inlet_velocity is not None:  # x is not periodic, so the wrapped difference is meaningless
            w[0, :] = w[-1, :] = 0.0
        return np.where(self.solid, np.nan, w)
