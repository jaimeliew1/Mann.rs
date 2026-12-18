# Basic usage

Mann.rs is a Python package. Generating turbulence takes three steps:

1. Describe the box with a `Stencil` (the Mann parameters and, optionally, constraints).
2. `build()` it into a `StencilInstance`. This is the expensive step, and the result can be reused.
3. Call `turbulence(ae, seed)` to get a `Windfield`, and use or save it.

```python
from mannrs import Stencil

stencil = Stencil(
    L=30.0, gamma=3.2,           # Mann length scale (m) and anisotropy
    Lx=6000.0, Ly=200.0, Lz=200.0,  # box size (m)
    Nx=8192, Ny=32, Nz=32,       # grid points
).build()

windfield = stencil.turbulence(ae=0.1, seed=42)
windfield.write("box.npz")
```

The sections below go through each step. To run a simulation from a TOML input
file instead, see [Command line and input files](command_line.md).

## **Building a stencil**
A Stencil defines the turbulence generation setup. It can be unconstrained or constrained, and there are three ways to build one.

**1. Unconstrained Stencil**
   
An unconstrained stencil can be built directly from Mann parameters:
```python
from mannrs import Stencil

mann_params = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 6000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 8192,
    "Ny": 32,
    "Nz": 32,
}

stencil = Stencil(**mann_params).build()
```
**2. Constrained Stencil**
   
Constraints can be added to force the turbulence field to match given velocity values at specific locations:
```python
from mannrs import Stencil, Constraint

mann_params = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 6000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 8192,
    "Ny": 32,
    "Nz": 32,
}
constraints = [
    Constraint.velocity(x=1000.0, y=100.0, z=100.0, u=2.0),
    Constraint.velocity(x=2000.0, y=100.0, z=100.0, u=-1.5),
    Constraint.velocity(x=3000.0, y=100.0, z=100.0, u=1.0),
]
stencil = Stencil(**mann_params).constrain(constraints).build()
```

Each constraint specifies a position and the desired streamwise velocity. Positions
can be anywhere in the box; they do not need to lie on grid nodes. Mann.rs
generates velocity *fluctuations*, so constrain `u` to the measured value minus
the mean wind (a reading of 9.5 m/s in an 8 m/s mean wind is `u=1.5`):

```python
constraint = Constraint.velocity(
    x=1000.0,    # x-position (m)
    y=100.0,     # y-position (m)
    z=100.0,     # z-position (m)
    u=2.0,       # u-velocity fluctuation (m/s)
)

```
**3. From a TOML file**

A stencil can also be loaded from a TOML input file, constrained or not. See
[Command line and input files](command_line.md).

```python
stencil = Stencil.from_toml("input.toml").build()
```

## **Generating turbulence**
Once a stencil is built, turbulence fields can be generated with the `turbulence()` method. The two main arguments are:
- `ae`: turbulence scaling parameter
- `seed`: random number generator seed

```python
ae, seed = 0.1, 12345
windfield = stencil.turbulence(ae, seed)
```
Every resolved wavenumber of the (extended) box receives the Mann spectral
tensor times its wavenumber-cell volume, including the `kz = 0` and `kz` Nyquist
planes, whose spectra are generated with conjugate symmetry so that no energy is
lost in the real transform.

Runnable versions of everything on this page are in the [Examples](examples.md).

## **Saving turbulent wind fields**

the `turbulence()` method returns a **Windfield** object, which contains the three components of velocity as well as the axes as Numpy arrays:

```python
windfield.U  # U velocity component (Nx x Ny x Nz)
windfield.V  # V velocity component (Nx x Ny x Nz)
windfield.W  # W velocity component (Nx x Ny x Nz)

windfield.x  # x axis (Nx)
windfield.y  # y axis (Ny)
windfield.z  # z axis (Nz)

```

The wind field can be written to file. By default, they are written in Numpy archive format (`npz`):
```python
windfield.write("output.npz")
```
Other supported formats include **HAWC2**, **netCDF** and **alaskaWind**:
```python
windfield.write("output.nc", format="netCDF")
```
The `x` axis is a distance. Pass the ambient wind speed `Uamb` to convert it to time by assuming frozen turbulence (`time = x / Uamb`). For netCDF this adds a `time` variable, and the alaskaWind format requires it to set its time step:
```python
windfield.write("output.nc", format="netCDF", Uamb=8.0)
windfield.write("output.wnd", format="alaskaWind", Uamb=8.0)
```
💡 Missing a format you need? Let me know.

## **Adding a Streamwise Offset**

Mann.rs wind fields fluctuate about zero. To set a mean wind speed, apply `velocity_offset`, which returns a new `Windfield`:

```python
windfield = windfield.velocity_offset(10.0)  # mean wind = 10 m/s
windfield.write("output.npz")
```
## **Shifting Axes**
All Mann.rs wind field axes start at zero:

- `x`: $0 \rightarrow L_x$
  
- `y`: $0 \rightarrow L_y$
  
- `z`: $0 \rightarrow L_z$
  
Use `translate` to shift the y and z axes:
```python
windfield = windfield.translate(y_offset=-100.0, z_offset=20.0)
windfield.write("output.npz")
```

## **Parallelisation**
Mann.rs runs in parallel by default. The build and generation steps take an
independent `parallel` flag:

```python
stencil = Stencil(**mann_params).build(parallel=False)
windfield = stencil.turbulence(ae, seed, parallel=False)
```

Use `parallel=False` on `build_with_diagnostics` and `turbulence_with_diagnostics` as well. These flags control Mann.rs
computation, including constrained matrix assembly and solves; they do not
control threads used by other libraries in the Python process.

## **Complete example (Constrained Turbulence)**



```python
from mannrs import Stencil, Constraint

# Same parameters as before
mann_params = {
    "L": 30.0,
    "gamma": 3.2,
    "Lx": 6000.0,
    "Ly": 200.0,
    "Lz": 200.0,
    "Nx": 8000,
    "Ny": 32,
    "Nz": 32,
}

# Define constraint points
constraints = [
    Constraint.velocity(x=1000.0, y=100.0, z=100.0, u=2.0),
    Constraint.velocity(x=2000.0, y=100.0, z=100.0, u=-1.5),
    Constraint.velocity(x=3000.0, y=100.0, z=100.0, u=1.0),
]

ae, seed = 0.2, 1234
filename = "constrained_output.npz"

(
    Stencil(**mann_params)    # Create a stencil with Mann parameters
    .constrain(constraints)   # Apply a list of constraints
    .build()                  # Build the turbulence stencil instance
    .turbulence(ae, seed)     # Generate turbulent wind field
    .write(filename)          # Save windfield to file
)
```

## **Next steps**

- [Stencils and constraints](stencil.md): reuse a stencil for many boxes, and constrain the field with point, vector and LiDAR measurements.
- [Examples](examples.md): runnable scripts for each of these topics.
- [Python API reference](../api/python.md): every class and method.
- [Command line and input files](command_line.md): run simulations from a TOML file.
