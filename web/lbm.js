/* LBM Flow Lab, browser version: the same D2Q9 lattice Boltzmann method as the Python package
   (TRT collision, half-way bounce-back, Zou-He velocity inlet, zero-gradient outlet,
   momentum-exchange force), written for speed in plain JavaScript. Works in the browser and in Node. */
(function (root) {
  "use strict";
  const CX = [0, 1, 0, -1, 0, 1, -1, -1, 1];
  const CY = [0, 0, 1, 0, -1, 1, 1, -1, -1];
  const W = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36];
  const OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6];

  class Sim {
    constructor(nx, ny, tau, inletU, magic = 0.25) {
      if (tau <= 0.5) throw new Error("tau must be above 0.5");
      this.nx = nx; this.ny = ny; this.N = nx * ny;
      this.tau = tau; this.tauMinus = 0.5 + magic / (tau - 0.5);
      this.nu = (tau - 0.5) / 3;
      this.U = inletU;
      this.f = []; this.g = [];
      for (let i = 0; i < 9; i++) { this.f.push(new Float64Array(this.N)); this.g.push(new Float64Array(this.N)); }
      this.solid = new Uint8Array(this.N);
      this.rho = new Float64Array(this.N); this.ux = new Float64Array(this.N); this.uy = new Float64Array(this.N);
      this.time = 0; this.force = [0, 0];
    }
    idx(x, y) { return y * this.nx + x; }
    setEquilibrium(k, rho, ux, uy) {
      const usq = ux * ux + uy * uy;
      for (let i = 0; i < 9; i++) {
        const cu = CX[i] * ux + CY[i] * uy;
        this.f[i][k] = W[i] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * usq);
      }
    }
    // uniform flow plus a small sideways nudge in the near wake of (cx, cy) to break the symmetry
    init(cx, cy, d, kick = 0.1) {
      for (let y = 0; y < this.ny; y++) for (let x = 0; x < this.nx; x++) {
        const k = this.idx(x, y);
        if (this.solid[k]) { this.setEquilibrium(k, 1, 0, 0); continue; }
        const r2 = ((x - cx - 2 * d) / d) ** 2 + ((y - cy) / d) ** 2;
        this.setEquilibrium(k, 1, this.U, kick * this.U * Math.exp(-r2));
      }
      this.time = 0;
    }
    step(n = 1) { for (let s = 0; s < n; s++) this._step(); }
    _step() {
      const { nx, ny, N, f, g, solid } = this;
      const itp = 1 / this.tau, itm = 1 / this.tauMinus;
      const q = new Float64Array(9);
      // collide into g
      for (let k = 0; k < N; k++) {
        let r = 0, mx = 0, my = 0;
        for (let i = 0; i < 9; i++) { const v = f[i][k]; r += v; mx += CX[i] * v; my += CY[i] * v; }
        const ux = mx / r, uy = my / r, usq = ux * ux + uy * uy;
        this.rho[k] = r; this.ux[k] = ux; this.uy[k] = uy;
        for (let i = 0; i < 9; i++) {
          const cu = CX[i] * ux + CY[i] * uy;
          q[i] = W[i] * r * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * usq);
        }
        g[0][k] = f[0][k] - (f[0][k] - q[0]) * itp;
        for (let i = 1; i < 9; i++) {
          const o = OPP[i];
          const even = 0.5 * (f[i][k] + f[o][k]) - 0.5 * (q[i] + q[o]);
          const odd = 0.5 * (f[i][k] - f[o][k]) - 0.5 * (q[i] - q[o]);
          g[i][k] = f[i][k] - even * itp - odd * itm;
        }
      }
      // stream (pull) with half-way bounce-back and momentum exchange
      let fx = 0, fy = 0;
      for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
        const k = y * nx + x;
        f[0][k] = g[0][k];
        for (let i = 1; i < 9; i++) {
          let sx = x - CX[i]; if (sx < 0) sx += nx; else if (sx >= nx) sx -= nx;
          let sy = y - CY[i]; if (sy < 0) sy += ny; else if (sy >= ny) sy -= ny;
          const s = sy * nx + sx;
          if (solid[s] && !solid[k]) {
            const out = g[OPP[i]][k];
            f[i][k] = out;
            fx += 2 * CX[OPP[i]] * out; fy += 2 * CY[OPP[i]] * out;
          } else {
            f[i][k] = g[i][s];
          }
        }
      }
      this.force = [fx, fy];
      // Zou-He velocity inlet at x = 0, zero-gradient outlet at x = nx - 1
      const U = this.U;
      for (let y = 0; y < ny; y++) {
        const k = y * nx;
        const r = (f[0][k] + f[2][k] + f[4][k] + 2 * (f[3][k] + f[6][k] + f[7][k])) / (1 - U);
        f[1][k] = f[3][k] + (2 / 3) * r * U;
        f[5][k] = f[7][k] - 0.5 * (f[2][k] - f[4][k]) + r * U / 6;
        f[8][k] = f[6][k] + 0.5 * (f[2][k] - f[4][k]) + r * U / 6;
        const ko = y * nx + nx - 1, ki = ko - 1;
        f[3][ko] = f[3][ki]; f[6][ko] = f[6][ki]; f[7][ko] = f[7][ki];
      }
      this.time++;
    }
    // vorticity from the velocities of the last collision
    vorticity(out) {
      const { nx, ny, ux, uy, solid } = this;
      for (let y = 0; y < ny; y++) {
        const yp = (y + 1) % ny, ym = (y - 1 + ny) % ny;
        for (let x = 0; x < nx; x++) {
          const k = y * nx + x;
          if (x === 0 || x === nx - 1 || solid[k]) { out[k] = 0; continue; }
          out[k] = 0.5 * (uy[k + 1] - uy[k - 1]) - 0.5 * (ux[yp * nx + x] - ux[ym * nx + x]);
        }
      }
      return out;
    }
  }

  function makeBody(sim, shape, cx, cy, d) {
    const r = d / 2;
    sim.solid.fill(0);
    for (let y = 0; y < sim.ny; y++) for (let x = 0; x < sim.nx; x++) {
      let s = false;
      if (shape === "circle") s = (x - cx) ** 2 + (y - cy) ** 2 <= r * r;
      else if (shape === "square") s = Math.abs(x - cx) <= r && Math.abs(y - cy) <= r;
      else if (shape === "plate") s = Math.abs(x - cx) <= 1 && Math.abs(y - cy) <= r;
      else if (shape === "pair") s = (x - cx) ** 2 + (y - cy - 1.2 * d) ** 2 <= r * r || (x - cx) ** 2 + (y - cy + 1.2 * d) ** 2 <= r * r;
      else if (shape === "airfoil") {
        // NACA 0012-like symmetric section, chord 3 d, at 10 degrees angle of attack
        const c = 3 * d, a = -10 * Math.PI / 180;
        const dx = x - (cx - c / 3), dy = y - cy;
        const u = dx * Math.cos(a) - dy * Math.sin(a), v = dx * Math.sin(a) + dy * Math.cos(a);
        const t = u / c;
        if (t >= 0 && t <= 1) {
          const half = 5 * 0.12 * c * (0.2969 * Math.sqrt(t) - 0.126 * t - 0.3516 * t * t + 0.2843 * t ** 3 - 0.1015 * t ** 4);
          s = Math.abs(v) <= half;
        }
      }
      if (s) sim.solid[sim.idx(x, y)] = 1;
    }
  }

  // Strouhal number from the mean period between upward zero crossings of a signal
  function strouhal(t, sig, d, U) {
    const n = sig.length; if (n < 10) return NaN;
    let mean = 0; for (const v of sig) mean += v; mean /= n;
    const tc = [];
    for (let i = 0; i + 1 < n; i++) {
      const a = sig[i] - mean, b = sig[i + 1] - mean;
      if (a < 0 && b >= 0) tc.push(t[i] - a * (t[i + 1] - t[i]) / (b - a));
    }
    if (tc.length < 3) return NaN;
    const period = (tc[tc.length - 1] - tc[0]) / (tc.length - 1);
    return d / (U * period);
  }

  function williamson(re) { return 0.2731 - 1.1129 / Math.sqrt(re) + 0.4821 / re; }

  const api = { Sim, makeBody, strouhal, williamson, CX, CY, W, OPP };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.LBMLab = api;
})(typeof self !== "undefined" ? self : this);
