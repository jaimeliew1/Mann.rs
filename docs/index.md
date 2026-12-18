# Mann.rs

[![DOI](https://zenodo.org/badge/450532624.svg)](https://zenodo.org/badge/latestdoi/450532624)
[![PyPI version](https://badge.fury.io/py/mannrs.svg)](https://badge.fury.io/py/mannrs)
[![PyPI downloads](https://img.shields.io/pypi/dm/mannrs.svg)](https://pypi.org/project/mannrs/)
[![GitHub stars](https://img.shields.io/github/stars/jaimeliew1/mann.rs.svg?style=social)](https://github.com/jaimeliew1/Mann.rs)
[![GitHub forks](https://img.shields.io/github/forks/jaimeliew1/mann.rs.svg?style=social)](https://github.com/jaimeliew1/Mann.rs)


**Mann.rs** is a high-performance turbulent wind field generator based on the Mann turbulence model, designed for wind turbine and wind farm simulations. It produces three-dimensional coherent wind fields and supports both unconstrained and constrained turbulence generation.

Built in Rust for speed and efficiency, Mann.rs provides a Python interface that fits into engineering workflows and scales to very large, high-resolution boxes. A command-line tool is available for batch jobs.

## **See it in action**

These figures are interactive and play automatically while visible. Press Pause, or drag a slider, to take control, and hover over the plots for values. More are in the [Gallery](usage/gallery.md).

=== "A turbulence box"

    Move through a generated box. Each plane shows the streamwise velocity fluctuation $U$ at one position along the flow.

    <div class="vega-chart" data-spec="assets/charts/box_explorer.vl.json" data-animate="x_sel" data-interval="120"></div>

=== "Constraints"

    Every box is generated from one stencil constrained to a sinusoid at the black points. They all follow it there and differ everywhere else. The slider selects a seed.

    <div class="vega-chart" data-spec="assets/charts/constraint_line.vl.json" data-animate="seed_sel" data-mode="loop" data-interval="700"></div>

=== "An image in the wind"

    Each pixel of a picture is one velocity constraint (4 096 in total) on a single plane. Drag the slider away from that plane and the image dissolves into turbulence.

    <div class="vega-chart" data-spec="assets/charts/image_in_the_wind.vl.json" data-animate="x_sel" data-interval="300"></div>

=== "Validation"

    Generated boxes (solid) converge to the theoretical Mann spectra (dashed) as more of them are averaged.

    <div class="vega-chart" data-spec="assets/charts/spectra_validation.vl.json" data-animate="boxes_sel" data-interval="400"></div>

## **Installation**
**Mann.rs** is available for **Windows**, **MacOS**, and **Linux** as a Python package.
```bash
pip install mannrs
```
For more details on the installation process, see the [**installation Guide**](installation).

## **Usage**

Build a stencil once, then generate as many turbulence boxes as you need:

```python
from mannrs import Stencil

mann_params = dict(
    L=30.0, gamma=3.2,               # Mann length scale (m) and anisotropy
    Lx=6000.0, Ly=200.0, Lz=200.0,   # box size (m)
    Nx=8192, Ny=32, Nz=32,           # grid points
)

stencil = Stencil(**mann_params).build()   # the expensive step, done once

for seed in range(10):
    windfield = stencil.turbulence(ae=0.1, seed=seed)   # cheap
    windfield.write(f"box_{seed}.npz")
```

Make the turbulence match measured velocities by adding constraints before building:

```python
from mannrs import Constraint

constraints = [
    Constraint.velocity(x=1000.0, y=100.0, z=100.0, u=2.0),
    Constraint.velocity(x=2000.0, y=100.0, z=100.0, u=-1.5),
]
stencil = Stencil(**mann_params).constrain(constraints).build()
```

For a step-by-step walkthrough, visit the [**Basic usage**](usage/basic_usage) page.

Simulations can also be described in a TOML file and run with `mannrs input.toml`. See [**Command line and input files**](usage/command_line).



# Contributions
If you have suggestions or issues with Mann.rs, feel free raise an issue in the [Mann.rs Github repository](https://github.com/jaimeliew1/Mann.rs). Pull requests are welcome.

# Citation
If you want to cite Mann.rs, please use this citation:
```
Liew, J., Riva, R., & Göçmen, T. (2023). Efficient Mann turbulence generation for offshore wind farms with applications in fatigue load surrogate modelling. Journal of Physics: Conference Series, 2626, 012050. DOI: 10.1088/1742-6596/2626/1/012050
```
