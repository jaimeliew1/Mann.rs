# Command line and input files

The Python interface described in [Basic usage](basic_usage.md) is the main way
to use Mann.rs. The `mannrs` command is a thin wrapper around it for batch jobs:
you describe a simulation in a TOML input file and Mann.rs builds the stencil
and writes every turbulence box listed in the file. It builds exactly the same
`Stencil` that you would create in Python, so you can start with either and
switch later.

## Running an input file

```bash
mannrs input.toml
```

An example input file:

```toml
[stencil_spec]
L = 30.0
gamma = 3.9
Lx = 1000.0
Ly = 1000.0
Lz = 1000.0
Nx = 128
Ny = 64
Nz = 64

[[turbulence_boxes]]
ae = 0.05
seed = 42
output = "output/box_42.npz"

[[turbulence_boxes]]
ae = 0.05
seed = 123
output = "output/box_123.npz"
```

This creates two turbulent wind fields with the same Mann parameters and
different random seeds. Each box needs an `output` path and can also set
`format`, `u_offset`, `y_offset` and `z_offset`. Constraints can be added with a
`[constraint_spec]` table, and mix velocity and line-of-sight constraints. The
[input file schema](../api/schema.md) lists all fields and shows a constrained
example. A runnable walk-through is
[`example_09_command_line_and_toml.py`](https://github.com/jaimeliew1/Mann.rs/blob/master/examples/example_09_command_line_and_toml.py).

## Loading an input file from Python

The same file can be loaded into Python, which is useful for checking or
modifying a simulation before running it:

```python
from mannrs import Stencil

simulation = Stencil.from_toml("input.toml")
stencil = simulation.build()

for box in simulation.turbulence_boxes:
    box.generate_and_save(stencil)
```

## Options

| Option | Effect |
|---|---|
| `--dryrun` | Check that the input file is valid without generating turbulence. |
| `--serial` | Turn off parallelisation (the default is `--parallel`). |
| `--skip-existing` | Leave existing output files untouched and only generate missing ones. Useful for batch jobs that may be restarted. |
| `--benchmark FILE` | Write timing information to `FILE`. |
| `--help` | List all options. |

Without `--skip-existing`, Mann.rs overwrites existing wind field files.
