"""
Running Mann.rs from an input file.

The same simulation can be described in a TOML file and run from the command
line, or loaded from Python with `Stencil.from_toml`. The TOML file here
contains the stencil parameters, a few constraints and two turbulence boxes.
See `input_file_example_constrained.toml`.

From the command line (from the repository root)
    mannrs --dryrun examples/input_file_example_constrained.toml   # check only
    mannrs examples/input_file_example_constrained.toml            # writes output/

From Python (this script)
    python examples/example_09_command_line_and_toml.py

`Stencil.from_toml` returns the same `Stencil` as building it in code, so it can
be built and used like any other stencil. The boxes listed in the file are in
`turbulence_boxes`.

Run:
    python examples/example_09_command_line_and_toml.py
"""

from pathlib import Path

import numpy as np

from mannrs import Stencil

TOML_FILE = Path(__file__).with_name("input_file_example_constrained.toml")


def main() -> None:
    simulation = Stencil.from_toml(TOML_FILE)
    n_constraints = len(simulation.constraint_spec.constraints)
    print(f"Loaded {TOML_FILE.name} with {n_constraints} constraints")

    stencil = simulation.build()

    for box in simulation.turbulence_boxes:
        wind = stencil.turbulence(box.ae, box.seed)
        errors = stencil.constraint_errors(box.ae, box.seed)
        print(
            f"  seed {box.seed}: {wind}, "
            f"largest constraint error {np.abs(errors).max():.1e} m/s "
            f"(the CLI would write {box.output})"
        )


if __name__ == "__main__":
    main()
