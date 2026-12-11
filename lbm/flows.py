"""Benchmark flows with known answers, used both as tests and as demos."""
from __future__ import annotations

import numpy as np

from .lattice import tau_for
from .solver import LBM


def poiseuille(ny: int = 34, tau: float = 0.8, g: float = 1e-6, steps: int = 20000):
    """Body-force-driven channel flow between two walls. Returns (y, u_sim, u_exact)."""
    solid = np.zeros((4, ny), bool)
    solid[:, 0] = solid[:, -1] = True
    sim = LBM(4, ny, tau, solid=solid, force=(g, 0.0))
    sim.step(steps)
    _, ux, _ = sim.macroscopic()
    y = np.arange(ny, dtype=float)
    y0, y1 = 0.5, ny - 1.5  # half-way bounce-back puts the walls half a cell from the fluid
    exact = g / (2 * sim.nu) * (y - y0) * (y1 - y)
    fluid = ~solid[0]
    return y[fluid], ux[0, fluid], exact[fluid]


def taylor_green(n: int = 64, tau: float = 0.8, u0: float = 0.01, steps: int = 600, every: int = 20):
    """Decaying Taylor-Green vortex. Returns (times, amplitude, measured rate, exact rate)."""
    k = 2 * np.pi / n
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ux = -u0 * np.cos(k * x) * np.sin(k * y)
    uy = u0 * np.sin(k * x) * np.cos(k * y)
    rho = 1.0 - 3.0 * (u0 ** 2 / 4) * (np.cos(2 * k * x) + np.cos(2 * k * y))
    sim = LBM(n, n, tau)
    sim.set_state(rho, ux, uy)
    times, amp = [], []
    for _ in range(steps // every + 1):
        _, vx, vy = sim.macroscopic()
        times.append(sim.time)
        amp.append(np.sqrt(np.mean(vx ** 2 + vy ** 2)))
        sim.step(every)
    times, amp = np.array(times), np.array(amp)
    rate = -np.polyfit(times, np.log(amp), 1)[0]
    exact = 2 * sim.nu * k ** 2
    return times, amp, rate, exact


def cylinder(re: float = 100.0, d: int = 20, u: float = 0.1, nx_d: int = 24, ny_d: int = 8,
             steps: int = 24000, probe_every: int = 10, shape: str = "circle", collision: str = "bgk",
             kick: float = 0.1):
    """Flow past a bluff body. Periodic in y, so it models a row of bodies ny_d diameters apart.

    Returns a dict with the solver, probe signal, lift and drag histories and the Strouhal number.
    """
    nx, ny = nx_d * d, ny_d * d
    cx, cy = 5 * d, ny // 2 + 1  # one cell off-centre to start the shedding sooner
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    r = d / 2
    if shape == "circle":
        solid = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
    elif shape == "square":
        solid = (abs(x - cx) <= r) & (abs(y - cy) <= r)
    elif shape == "flat plate":
        solid = (abs(x - cx) <= 1) & (abs(y - cy) <= r)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    nu = u * d / re
    sim = LBM(nx, ny, tau_for(nu), solid=solid, inlet_velocity=u, collision=collision)
    rho = np.ones((nx, ny))
    # A symmetric start can sit on the unstable steady wake for tens of thousands of steps,
    # so give the near wake a small sideways nudge, as a real flow's disturbances would.
    wake = np.exp(-(((x - cx - 2 * d) / d) ** 2 + ((y - cy) / d) ** 2))
    sim.set_state(rho, np.where(solid, 0.0, u), np.where(solid, 0.0, kick * u * wake))
    px, py = cx + 3 * d, cy
    t, probe, drag, lift = [], [], [], []
    for _ in range(steps // probe_every):
        sim.step(probe_every)
        _, ux, uy = sim.macroscopic()
        t.append(sim.time)
        probe.append(uy[px, py])
        drag.append(sim.last_force_on_solid[0])
        lift.append(sim.last_force_on_solid[1])
    t, probe, drag, lift = map(np.array, (t, probe, drag, lift))
    half = len(t) // 2  # discard the start-up transient
    st = strouhal_crossings(t[half:], lift[half:], d, u)
    norm = 0.5 * u * u * d
    return {"sim": sim, "t": t, "probe": probe, "cd": drag / norm, "cl": lift / norm,
            "St": st, "Cd_mean": float(np.mean(drag[half:]) / norm), "Re": re, "tau": sim.tau}


def strouhal(t, signal, d, u):
    """Dominant shedding frequency from a probe signal, as St = f d / U."""
    s = signal - signal.mean()
    dt = t[1] - t[0]
    n = 8 * len(s)  # zero-pad for a finer frequency grid
    spec = np.abs(np.fft.rfft(s * np.hanning(len(s)), n))
    freq = np.fft.rfftfreq(n, dt)
    f = freq[1:][np.argmax(spec[1:])]
    return f * d / u


def strouhal_crossings(t, signal, d, u):
    """St from the mean period between upward zero crossings (sharper than an FFT on short records)."""
    s = signal - signal.mean()
    i = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if len(i) < 3:
        return float("nan")
    tc = t[i] - s[i] * (t[i + 1] - t[i]) / (s[i + 1] - s[i])
    period = (tc[-1] - tc[0]) / (len(tc) - 1)
    return d / (u * period)


def williamson_st(re: float) -> float:
    """Williamson (1996) fit to experiments for an isolated circular cylinder, 49 < Re < 180."""
    return 0.2731 - 1.1129 / np.sqrt(re) + 0.4821 / re
