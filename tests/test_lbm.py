"""Every test compares the solver with an exact result or a conservation law."""
import numpy as np
import pytest

from lbm import (C, W, LBM, equilibrium, moments, viscosity, tau_for,
                 poiseuille, taylor_green, cylinder, strouhal, williamson_st)


def test_weights_and_lattice_isotropy():
    assert np.isclose(W.sum(), 1.0)
    assert np.allclose((W[:, None] * C).sum(0), 0.0)
    # second moment must equal c_s^2 * identity
    second = np.einsum("i,ia,ib->ab", W, C, C)
    assert np.allclose(second, np.eye(2) / 3)


@pytest.mark.parametrize("ux,uy", [(0.0, 0.0), (0.05, -0.02), (-0.1, 0.07)])
def test_equilibrium_reproduces_density_and_momentum(ux, uy):
    rho = np.array(1.3)
    feq = equilibrium(rho, np.array(ux), np.array(uy))
    r, vx, vy = moments(feq)
    assert np.isclose(r, 1.3) and np.isclose(vx, ux) and np.isclose(vy, uy)


def test_viscosity_relation_round_trip():
    for nu in (0.01, 0.1, 0.5):
        assert np.isclose(viscosity(tau_for(nu)), nu)


def test_rejects_unstable_relaxation_time():
    with pytest.raises(ValueError):
        LBM(8, 8, tau=0.5)


def test_mass_is_conserved_with_obstacle():
    n = 40
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    solid = (x - 20) ** 2 + (y - 20) ** 2 <= 16
    rng = np.random.default_rng(0)
    sim = LBM(n, n, 0.7, solid=solid)
    sim.set_state(1 + 0.01 * rng.standard_normal((n, n)),
                  0.02 * rng.standard_normal((n, n)), 0.02 * rng.standard_normal((n, n)))
    fluid = ~solid
    m0 = sim.f[:, fluid].sum()  # the solid nodes hold no physical fluid
    sim.step(300)
    assert abs(sim.f[:, fluid].sum() - m0) / m0 < 1e-12


def test_momentum_is_conserved_in_periodic_box():
    n = 32
    rng = np.random.default_rng(1)
    sim = LBM(n, n, 0.9)
    sim.set_state(np.ones((n, n)), 0.03 * rng.standard_normal((n, n)), 0.03 * rng.standard_normal((n, n)))
    p0 = np.tensordot(C.T, sim.f, axes=([1], [0])).sum(axis=(1, 2))
    sim.step(200)
    p1 = np.tensordot(C.T, sim.f, axes=([1], [0])).sum(axis=(1, 2))
    assert np.allclose(p0, p1, atol=1e-12)


def test_poiseuille_profile_matches_exact_solution():
    _, u, exact = poiseuille()
    assert np.max(np.abs(u - exact)) / exact.max() < 1e-2


def test_taylor_green_decay_rate_matches_exact_solution():
    _, _, rate, exact = taylor_green()
    assert abs(rate - exact) / exact < 1e-2


def test_strouhal_finds_a_known_frequency():
    t = np.arange(0, 20000, 10.0)
    f = 1 / 1234.0
    sig = np.sin(2 * np.pi * f * t) + 0.1 * np.random.default_rng(2).standard_normal(t.size)
    assert abs(strouhal(t, sig, 20, 0.1) - f * 20 / 0.1) < 2e-3


def test_williamson_fit_value():
    assert abs(williamson_st(100) - 0.1666) < 1e-3


@pytest.mark.slow
def test_cylinder_smoke_runs_and_drags():
    out = cylinder(re=40, d=10, steps=2000, probe_every=20)
    assert np.isfinite(out["cd"]).all()
    assert out["Cd_mean"] > 0


@pytest.mark.parametrize("tau", [0.6, 1.4, 2.5])
def test_trt_poiseuille_is_exact_to_round_off(tau):
    # with Lambda = 3/16 the TRT bounce-back wall sits exactly half way for every viscosity,
    # so the parabola is reproduced to machine precision (BGK misses by about 1% at tau = 1.4)
    ny, g = 18, 1e-6
    solid = np.zeros((4, ny), bool)
    solid[:, 0] = solid[:, -1] = True
    sim = LBM(4, ny, tau, solid=solid, force=(g, 0.0), collision="trt", magic=3 / 16)
    sim.step(30000)
    _, ux, _ = sim.macroscopic()
    y = np.arange(ny, dtype=float)
    exact = g / (2 * sim.nu) * (y - 0.5) * (ny - 1.5 - y)
    fluid = ~solid[0]
    assert np.max(np.abs(ux[0, fluid] - exact[fluid])) / exact.max() < 1e-9


def test_trt_taylor_green_matches_exact_rate():
    n, u0 = 48, 0.01
    k = 2 * np.pi / n
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    sim = LBM(n, n, 0.6, collision="trt")
    sim.set_state(1 - 0.75 * u0 ** 2 * (np.cos(2 * k * x) + np.cos(2 * k * y)),
                  -u0 * np.cos(k * x) * np.sin(k * y), u0 * np.sin(k * x) * np.cos(k * y))
    a = []
    for _ in range(11):
        _, vx, vy = sim.macroscopic()
        a.append(np.sqrt(np.mean(vx ** 2 + vy ** 2)))
        sim.step(30)
    rate = -np.polyfit(np.arange(11) * 30, np.log(a), 1)[0]
    exact = 2 * sim.nu * k ** 2
    assert abs(rate - exact) / exact < 1e-2
