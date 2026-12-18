# Examples

Runnable scripts are in the [`examples/`](https://github.com/jaimeliew1/Mann.rs/tree/master/examples)
folder. They are numbered so that each one adds a single idea to the one before it.
Each script runs on its own and finishes in a few seconds:

```bash
python examples/example_01_minimal_box.py
```

Plotting needs `matplotlib`, and example 08 needs `pillow`.

## Tutorial

| # | Script | What it shows |
|---|---|---|
| 1 | [`example_01_minimal_box.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_01_minimal_box.py) | Build a stencil, generate a box, save it. |
| 2 | [`example_02_many_seeds.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_02_many_seeds.py) | Build the stencil once, then generate many independent boxes cheaply. |
| 3 | [`example_03_reading_and_saving.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_03_reading_and_saving.py) | The `Windfield` arrays and axes, mean wind and axis offsets, and the `npz`, netCDF and HAWC2 file formats. |
| 4 | [`example_04_first_constraints.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_04_first_constraints.py) | Make the turbulence match three measured velocities. |
| 5 | [`example_05_constraint_line.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_05_constraint_line.py) | Constrain many points along a line, built with a loop. |
| 6 | [`example_06_vector_constraints.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_06_vector_constraints.py) | Constrain any combination of `u`, `v` and `w`, for example a sonic and cup anemometers on a mast. |
| 7 | [`example_07_lidar_los.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_07_lidar_los.py) | Constrain the line-of-sight velocities of a scanning lidar, read from a CSV file. |
| 8 | [`example_08_image_in_the_wind.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_08_image_in_the_wind.py) | Thousands of constraints: an image embedded in a plane of the box. |
| 9 | [`example_09_command_line_and_toml.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_09_command_line_and_toml.py) | Describe a simulation in a TOML file and run it with `mannrs` or `Stencil.from_toml`. |

Constraints can be placed anywhere in the box, and every constrained example
checks its fit with `StencilInstance.turbulence_with_diagnostics`. Constraint values are
velocity *fluctuations*, so subtract the mean wind from measurements first.

## Advanced

| Script | What it shows |
|---|---|
| [`advanced/a01_mann_spectra.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/advanced/a01_mann_spectra.py) | Plot the theoretical Mann spectra with `mann_spectra`. |
| [`advanced/a02_box_spectra_validation.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/advanced/a02_box_spectra_validation.py) | Compare the spectra of generated boxes against the theory. |

For more on how constraints are handled, see [Stencil](stencil.md).
