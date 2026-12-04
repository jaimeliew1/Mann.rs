"""
Constrain a turbulence box with tens of thousands of measurements.

A reference field plays the role of the "true" flow. A sparse set of its grid
nodes is treated as sensor readings, and a new turbulence realization is
constrained to them. Constraints on grid nodes are applied with a single FFT
per realization and solved with one dense factorization, so both the stencil
build and every new box stay fast for tens of thousands of constraints.

Constraints between grid nodes are supported too. Their part of the constraint
matrix is interpolated, so each box refines the weights a few times
(`refinement_iterations`); see docs/usage/stencil.md.

Run:
    python examples/example_07_many_constraints.py
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from mannrs import Constraint, Stencil

AE, L, GAMMA = 0.05, 30.0, 3.9
Lx, Ly, Lz = 1000.0, 1000.0, 1000.0
Nx, Ny, Nz = 128, 64, 64
N_CONSTRAINTS = 20000


def main() -> None:
    dx, dy, dz = Lx / Nx, Ly / Ny, Lz / Nz
    rng = np.random.default_rng(0)

    spec = Stencil(L=L, gamma=GAMMA, Lx=Lx, Ly=Ly, Lz=Lz, Nx=Nx, Ny=Ny, Nz=Nz)
    reference = spec.build().turbulence(AE, seed=1)

    nodes = rng.choice(Nx * Ny * Nz, size=N_CONSTRAINTS, replace=False)
    ix, iy, iz = np.unravel_index(nodes, (Nx, Ny, Nz))
    constraints = [
        Constraint(x=i * dx, y=j * dy, z=k * dz, u=float(reference.U[i, j, k]))
        for i, j, k in zip(ix, iy, iz)
    ]

    print(f"Building the constrained stencil for {len(constraints)} constraints...")
    start = perf_counter()
    stencil = spec.constrain(constraints).build()
    print(f"  stencil built in {perf_counter() - start:.1f} s")
    print(f"  spectral compression: {100 * stencil.spectral_compression:.1f}%")

    start = perf_counter()
    wind = stencil.turbulence(AE, seed=2)
    print(f"New constrained box generated in {perf_counter() - start:.2f} s")

    # Sanity checks: constraints are met, and the field stays turbulence-like.
    error = np.abs(wind.U[ix, iy, iz] - np.array([c.u for c in constraints]))
    print(
        f"Constraint error: max {error.max():.1e} m/s, rms {np.sqrt(np.mean(error**2)):.1e} m/s"
    )
    for name in "UVW":
        field = getattr(wind, name)
        ref = getattr(reference, name)
        print(
            f"  {name}: std {field.std():.2f} (reference {ref.std():.2f}), "
            f"max |{name}| / std = {np.abs(field).max() / field.std():.1f}, "
            f"correlation with reference {np.corrcoef(field.ravel(), ref.ravel())[0, 1]:.2f}"
        )
    assert np.isfinite(wind.U).all() and error.max() < 1e-3

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), sharey=True)
    k = Nz // 2
    vmax = np.abs(reference.U).max()
    for ax, field, title in zip(
        axes, (reference.U, wind.U), ("reference U", "constrained U")
    ):
        ax.imshow(
            field[:, :, k].T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax
        )
        on_plane = iz == k
        ax.plot(ix[on_plane], iy[on_plane], "k.", ms=2)
        ax.set_title(f"{title} (constraints on the plane in black)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
