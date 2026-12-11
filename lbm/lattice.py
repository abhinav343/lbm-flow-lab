"""D2Q9 lattice: velocities, weights and the equilibrium distribution."""
import numpy as np

# Directions: rest, E, N, W, S, NE, NW, SW, SE
C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
              [1, 1], [-1, 1], [-1, -1], [1, -1]])
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
CS2 = 1.0 / 3.0  # speed of sound squared, lattice units


def equilibrium(rho, ux, uy):
    """Second-order Maxwell-Boltzmann equilibrium, shape (9, nx, ny)."""
    usq = ux * ux + uy * uy
    feq = np.empty((9,) + np.shape(rho))
    for i in range(9):
        cu = C[i, 0] * ux + C[i, 1] * uy
        feq[i] = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
    return feq


def moments(f, force=(0.0, 0.0)):
    """Density and velocity; with a body force the velocity is shifted by F/2 (Guo et al. 2002)."""
    rho = f.sum(axis=0)
    ux = (np.tensordot(C[:, 0], f, axes=1) + 0.5 * force[0]) / rho
    uy = (np.tensordot(C[:, 1], f, axes=1) + 0.5 * force[1]) / rho
    return rho, ux, uy


def viscosity(tau):
    """Kinematic viscosity of the BGK model in lattice units."""
    return CS2 * (tau - 0.5)


def tau_for(nu):
    return nu / CS2 + 0.5
