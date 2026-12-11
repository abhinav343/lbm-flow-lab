"""Run the two exact-solution checks and save their figures to docs/figures/."""
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lbm import poiseuille, taylor_green  # noqa: E402

out = pathlib.Path(__file__).resolve().parents[1] / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
y, u, exact = poiseuille()
err = np.max(np.abs(u - exact)) / exact.max()
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.plot(exact, y, "-", color="0.3", label="exact parabola")
ax.plot(u, y, "o", ms=4, color="tab:blue", label="lattice Boltzmann")
ax.set_xlabel("velocity (lattice units)")
ax.set_ylabel("y (cells)")
ax.set_title(f"Channel flow: max error {100 * err:.2f}% of peak")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out / "poiseuille.png", dpi=150)
print(f"Poiseuille max relative error {err:.2e} ({time.time() - t0:.1f} s)")

t0 = time.time()
t, amp, rate, exact_rate = taylor_green()
fig, ax = plt.subplots(figsize=(5, 3.6))
ax.semilogy(t, amp[0] * np.exp(-exact_rate * t), "-", color="0.3", label="exact decay")
ax.semilogy(t, amp, "o", ms=4, color="tab:orange", label="lattice Boltzmann")
ax.set_xlabel("time step")
ax.set_ylabel("rms velocity")
ax.set_title(f"Taylor-Green vortex: decay rate off by {100 * abs(rate - exact_rate) / exact_rate:.2f}%")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(out / "taylor_green.png", dpi=150)
print(f"Taylor-Green rate {rate:.6g} vs exact {exact_rate:.6g} ({time.time() - t0:.1f} s)")
