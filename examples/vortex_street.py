"""Simulate flow past a cylinder at Re = 100 and save an animated vorticity GIF and a lift trace."""
import pathlib
import sys

import numpy as np
from PIL import Image

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from lbm import LBM, tau_for, strouhal_crossings, williamson_st  # noqa: E402
from lbm.render import vorticity_rgb  # noqa: E402

D, U, RE = 20, 0.1, 100
nx, ny = 24 * D, 8 * D
cx, cy = 5 * D, ny // 2 + 1
x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
solid = (x - cx) ** 2 + (y - cy) ** 2 <= (D / 2) ** 2
sim = LBM(nx, ny, tau_for(U * D / RE), solid=solid, inlet_velocity=U, collision="trt")
kick = 0.1 * U * np.exp(-(((x - cx - 2 * D) / D) ** 2 + ((y - cy) / D) ** 2))
sim.set_state(np.ones((nx, ny)), np.where(solid, 0.0, U), np.where(solid, 0.0, kick))

frames, t, cl = [], [], []
total, every = 16000, 10
for k in range(total // every):
    sim.step(every)
    t.append(sim.time)
    cl.append(sim.last_force_on_solid[1] / (0.5 * U * U * D))
    if sim.time > total - 2400 and k % 8 == 0:  # about two shedding periods
        frames.append(Image.fromarray(vorticity_rgb(sim.vorticity(), solid, scale=0.01)).resize((nx * 2, ny * 2)))
t, cl = np.array(t), np.array(cl)
st = strouhal_crossings(t[len(t) // 2:], cl[len(t) // 2:], D, U)
out = root / "docs" / "figures"
out.mkdir(parents=True, exist_ok=True)
frames[0].save(out / "vortex_street.gif", save_all=True, append_images=frames[1:], duration=60, loop=0)
frames[-1].save(out / "vortex_street.png")
np.savez(out / "cylinder_re100_trace.npz", t=t, cl=cl)
print(f"St = {st:.4f} (Williamson fit for an isolated cylinder {williamson_st(RE):.4f}), {len(frames)} frames")
