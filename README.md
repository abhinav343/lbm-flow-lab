# LBM Flow Lab

A small, tested 2D fluid solver written from scratch in NumPy with the lattice Boltzmann method.
It reproduces two flows with exact solutions, then shows a von Kármán vortex street behind a
cylinder and measures its shedding frequency against experiment.

![Vortex street behind a cylinder at Re = 100](docs/figures/vortex_street.gif)

**Live demo, runs in your browser:** https://huggingface.co/spaces/Stephen343/lbm-flow-lab

## Why lattice Boltzmann

Instead of solving the Navier–Stokes equations directly, the lattice Boltzmann method tracks
populations of fictitious particles that hop between grid nodes along nine directions (the D2Q9
lattice) and relax towards a local equilibrium. Density and velocity are moments of those
populations. In the limit of small Mach and Knudsen numbers this recovers incompressible
Navier–Stokes with viscosity ν = (τ − ½)/3. Every update is local, so the whole solver is a few
array operations, and solid bodies of any shape are just a boolean mask.

## What is in the solver

| Piece | Method |
|---|---|
| Lattice | D2Q9, second-order equilibrium |
| Collision | BGK (one relaxation time) or TRT (two relaxation times, Ginzburg et al. 2008) |
| Walls and bodies | half-way bounce-back on any boolean mask |
| Force on a body | momentum exchange at the bounce-back links |
| Body force | Guo, Zheng and Shi (2002) forcing, split into even and odd parts for TRT |
| Inflow and outflow | Zou and He (1997) velocity inlet, zero-gradient outlet |

About 250 lines in `lbm/`, no dependency beyond NumPy.

## Checks against exact answers

Run `python examples/validate.py` to regenerate these figures.

**Channel flow (Poiseuille).** A body force drives flow between two walls; the exact profile is a
parabola. BGK matches it to 0.05% of the peak speed. With TRT and the "magic" parameter
Λ = 3/16 the bounce-back wall sits exactly half way between nodes for every viscosity, and the
parabola comes out exact to round-off (error about 1e-11 for τ = 0.6, 1.4 and 2.5). BGK at
τ = 1.4 misses by about 1%, which is the known viscosity-dependent wall slip of BGK.

![Poiseuille](docs/figures/poiseuille.png)

**Taylor–Green vortex.** A periodic array of vortices decays as exp(−2νk²t). The measured decay
rate is within 0.04% of the exact one.

![Taylor-Green](docs/figures/taylor_green.png)

**Conservation.** Mass is conserved to 1e-12 with a solid body in the flow, and momentum to
1e-12 in a periodic box.

## Vortex shedding behind a cylinder

`python examples/vortex_street.py` runs a cylinder of diameter D = 20 cells at Reynolds number
100 and saves the animation above.

Two things I learned building this:

1. **A perfectly symmetric start can sit on the unstable steady wake for a very long time.**
   With the cylinder one cell off centre, the lift stayed at 1e-8 for 36,000 steps, and a
   spectrum of a downstream probe still showed a "Strouhal number" of 0.144 from tiny
   start-up waves. Real flows always have small disturbances, so the solver now gives the near
   wake a 1% sideways nudge at the start; shedding then saturates within about 8,000 steps.
   The Strouhal number is measured from zero crossings of the lift coefficient, and only once
   its amplitude has settled.
2. **BGK becomes unstable on coarse grids.** At D = 10 and Re = 100, τ = 0.53 and BGK blows up.
   TRT with Λ = 1/4 runs the same case stably, so the interactive demo uses TRT.

### Results at Re = 100

The domain is periodic across the flow, so it models a row of cylinders, not a single one.

| Cylinder spacing across the flow | Grid | Strouhal number | Mean drag coefficient |
|---|---|---|---|
| 8 D (blockage 12.5%) | D = 10 cells | 0.178 | 1.55 |
| 8 D (blockage 12.5%) | D = 20 cells | 0.182 | 1.56 |
| 16 D (blockage 6.25%) | D = 20 cells | 0.175 | 1.49 |
| isolated cylinder, experiment (Williamson 1996) | | 0.167 | about 1.33 |

Halving the blockage moves the Strouhal number towards the experiment, and a straight-line
extrapolation of the two D = 20 runs to zero blockage gives 0.1675, within 1% of Williamson's
fit. The frequency changes by only 2% between D = 10 and D = 20, so the grid is not what limits
it. Drag stays about 10% above the isolated-cylinder value after the same extrapolation (1.42),
which is typical for staircase bodies with simple bounce-back at this resolution.

![Strouhal number against blockage](docs/figures/strouhal_blockage.png)

## Interactive demo

`app.py` is a Gradio app: pick a Reynolds number (20 to 250) and a body (circle, square, flat
plate or two circles side by side), press Run, and watch the wake form. It uses a 10-cell
cylinder so a run takes one to two minutes on an ordinary CPU, and reports the drag coefficient and the
Strouhal number, or says the wake is steady below the shedding threshold.

```
pip install -e ".[app]"
python app.py
```

## Browser version

`web/index.html` with `web/lbm.js` runs the same method (TRT, bounce-back, Zou–He inlet) live in a
browser with no install: change the Reynolds number, switch bodies, or draw obstacles with the
mouse. At the default settings it gives St = 0.175 and Cd = 1.51, the same as the Python solver. The
grid is coarse (10 cells across the body), so the Reynolds number stops at 150: every body stays
stable up to there and blows up between 160 and 180. Walls drawn across much of the channel can still
make it unstable; the page then stops and says so.

## Tests

```
pip install -e ".[test]"
pytest
```

17 tests: lattice isotropy, equilibrium moments, the viscosity relation, mass and momentum
conservation, Poiseuille for BGK and for TRT at three viscosities, Taylor–Green for both
collision models, the Strouhal estimator on a known signal, and a cylinder smoke test.

## Limits

- 2D only, laminar flow; above Re ≈ 200 a real cylinder wake becomes three-dimensional.
- Bodies are staircase approximations on the grid; there is no interpolated bounce-back.
- The periodic cross-flow boundary means a row of bodies, which raises the drag and shedding
  frequency compared with an isolated body.

## References

- Krüger, Kusumaatmaja, Kuzmin, Shardt, Silva and Viggen, *The Lattice Boltzmann Method:
  Principles and Practice*, Springer (2017).
- Ginzburg, Verhaeghe and d'Humières, Commun. Comput. Phys. 3, 427 (2008): two-relaxation-time
  collision and the magic parameter.
- Guo, Zheng and Shi, Phys. Rev. E 65, 046308 (2002): forcing term.
- Zou and He, Phys. Fluids 9, 1591 (1997): velocity and pressure boundaries.
- Williamson, Annu. Rev. Fluid Mech. 28, 477 (1996): Strouhal–Reynolds fit for a cylinder.

## Licence

MIT
