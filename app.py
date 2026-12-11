"""Interactive demo: pick a Reynolds number and a body shape, watch the wake form."""
import time

import gradio as gr
import numpy as np
from PIL import Image

from lbm import LBM, strouhal_crossings, tau_for, williamson_st
from lbm.render import vorticity_rgb

D, U = 10, 0.1  # small grid so a run finishes in a minute or two on an ordinary CPU


def make_solid(shape, nx, ny, cx, cy, r):
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    if shape == "Circle":
        return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
    if shape == "Square":
        return (abs(x - cx) <= r) & (abs(y - cy) <= r)
    if shape == "Flat plate":
        return (abs(x - cx) <= 1) & (abs(y - cy) <= r)
    # Two circles side by side
    return (((x - cx) ** 2 + (y - cy - 1.2 * D) ** 2 <= r ** 2)
            | ((x - cx) ** 2 + (y - cy + 1.2 * D) ** 2 <= r ** 2))


def run(re, shape, steps):
    nx, ny = 26 * D, 10 * D
    cx, cy = 5 * D, ny // 2 + 1
    solid = make_solid(shape, nx, ny, cx, cy, D / 2)
    nu = U * D / re
    tau = tau_for(nu)
    sim = LBM(nx, ny, tau, solid=solid, inlet_velocity=U, collision="trt")
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    kick = 0.1 * U * np.exp(-(((x - cx - 2 * D) / D) ** 2 + ((y - cy) / D) ** 2))  # breaks the symmetry
    sim.set_state(np.ones((nx, ny)), np.where(solid, 0.0, U), np.where(solid, 0.0, kick))
    t, probe, cd, cl = [], [], [], []
    frames = []
    chunk = 50
    start = time.time()
    for k in range(int(steps) // chunk):
        sim.step(chunk)
        _, ux, uy = sim.macroscopic()
        t.append(sim.time)
        probe.append(uy[cx + 3 * D, cy])
        cd.append(sim.last_force_on_solid[0] / (0.5 * U * U * D))
        cl.append(sim.last_force_on_solid[1] / (0.5 * U * U * D))
        if k % 6 == 0:
            img = Image.fromarray(vorticity_rgb(sim.vorticity(), solid, scale=0.02)).resize((nx * 3, ny * 3))
            frames.append(img)
            yield img, "running..."
    t, cl = np.array(t), np.array(cl)
    half = len(t) // 2
    st = strouhal_crossings(t[half:], cl[half:], D, U)
    q = len(cl) // 4
    swing = cl[-q:].std()  # lift swing over the last quarter
    lines = [f"Reynolds number {re:.0f}, relaxation time {tau:.3f}, {int(steps)} steps in {time.time() - start:.0f} s.",
             f"Mean drag coefficient over the second half: {np.mean(cd[half:]):.2f}."]
    if swing < 0.02 or not np.isfinite(st):
        lines.append("The wake is steady: no vortex shedding at this Reynolds number (expected below about 47 for a circle).")
    else:
        lines.append(f"Vortex shedding Strouhal number: {st:.3f}.")
        if shape == "Circle" and 50 <= re <= 180:
            lines.append(f"Williamson's 1996 fit to experiments gives {williamson_st(re):.3f} for an isolated cylinder. "
                         "This demo grid is coarse and the bodies repeat every 10 diameters across, which "
                         "raises the frequency a little; the README has the full-resolution study.")
    yield frames[-1], "\n".join(lines)


with gr.Blocks(title="LBM Flow Lab") as demo:
    gr.Markdown("# LBM Flow Lab\nA lattice Boltzmann fluid solver written from scratch in NumPy. "
                "Pick a Reynolds number and a body, press Run, and watch the wake. "
                "Red and blue show vorticity (anticlockwise and clockwise spin).")
    with gr.Row():
        re = gr.Slider(20, 250, value=100, step=5, label="Reynolds number")
        shape = gr.Radio(["Circle", "Square", "Flat plate", "Two circles"], value="Circle", label="Body")
        steps = gr.Slider(3000, 15000, value=9000, step=500, label="Time steps")
    btn = gr.Button("Run", variant="primary")
    img = gr.Image(label="Vorticity", type="pil")
    txt = gr.Textbox(label="Result", lines=4)
    btn.click(run, [re, shape, steps], [img, txt])

if __name__ == "__main__":
    demo.launch()
