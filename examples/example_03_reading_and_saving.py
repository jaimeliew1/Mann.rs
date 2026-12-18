"""
Reading a wind field and saving it for other tools.

A `Windfield` holds the three velocity components `U`, `V`, `W` as arrays of
shape (Nx, Ny, Nz) and the axes `x`, `y`, `z`. Mann.rs boxes fluctuate about zero
and their axes start at zero. `velocity_offset` adds a mean wind speed to U and
`translate` shifts the y and z axes, for example to centre the box on a turbine
rotor. Both return a new `Windfield`.

The field can be written as NumPy (`npz`), netCDF or HAWC2 files. The files are
written to a temporary directory here, and removed afterwards.

Run:
    python examples/example_03_reading_and_saving.py
"""

import tempfile
from pathlib import Path

import numpy as np

from mannrs import Stencil

MANN_PARAMS = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 1000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 256,
    "Ny": 32,
    "Nz": 32,
}
AE = 0.2
SEED = 1234
MEAN_WIND = 10.0  # [m/s]


def main() -> None:
    wind = Stencil(**MANN_PARAMS).build().turbulence(AE, SEED)

    print("Components and axes")
    print(f"  U, V, W: {wind.U.shape}, mean U = {wind.U.mean():.3f} m/s")
    print(f"  x: {wind.x[0]:.1f} to {wind.x[-1]:.1f} m ({len(wind.x)} points)")
    print(f"  y: {wind.y[0]:.1f} to {wind.y[-1]:.1f} m ({len(wind.y)} points)")
    print(f"  z: {wind.z[0]:.1f} to {wind.z[-1]:.1f} m ({len(wind.z)} points)")

    # Add a mean wind speed and centre the box laterally and vertically.
    wind = wind.velocity_offset(MEAN_WIND).translate(
        y_offset=-MANN_PARAMS["Ly"] / 2, z_offset=0.0
    )
    print("\nAfter velocity_offset and translate")
    print(f"  mean U = {wind.U.mean():.3f} m/s")
    print(f"  y: {wind.y[0]:.1f} to {wind.y[-1]:.1f} m")

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        wind.write(folder / "box.npz")
        wind.write(folder / "box.nc", format="netCDF")
        wind.write(folder / "box.bin", format="HAWC2")  # box_u.bin, box_v.bin, ...

        print("\nFiles written")
        for path in sorted(folder.iterdir()):
            print(f"  {path.name:12s} {path.stat().st_size / 1e3:8.1f} kB")

        saved = np.load(folder / "box.npz")
        print(f"\nnpz contains: {sorted(saved.files)}")
        np.testing.assert_allclose(saved["u"], wind.U)


if __name__ == "__main__":
    main()
