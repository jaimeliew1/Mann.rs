# Installation

Mann.rs is available on **Windows**, **Linux**, and **MacOS**. It can be installed in the form of a Python package from Pypi:

```bash
pip install mannrs
```

## Installation from source
To install from source, the Rust compiler must be installed. Clone the repository and run pip install:
```bash
git clone git@github.com:jaimeliew1/Mann.rs.git
cd Mann.rs
pip install .
```
The Rust code is compiled into the Python extension module by [maturin](https://www.maturin.rs/), which `pip` installs automatically as the build backend.

## Using Mann.rs from Rust
The heavy computations in Mann.rs are written in Rust, and the core is available as a Rust library with no dependency on Python. Add it to your `Cargo.toml`:
```toml
[dependencies]
mannrs = { git = "https://github.com/jaimeliew1/Mann.rs" }
```
and generate a turbulence box:
```rust
use mannrs::{Execution, Stencil, StencilConfig};

let config = StencilConfig {
    length_scale: 30.0,
    gamma: 3.9,
    box_lengths: [256.0, 64.0, 64.0],
    grid_shape: [64, 16, 16],
    aperiodic_axes: [false, true, true],
};
let stencil = Stencil::try_new(config, 0.0, Execution::Parallel)?;
let (u, v, w) = stencil.generate_turbulence(0.05, 1, Execution::Parallel);
```
`ndarray` is re-exported as `mannrs::ndarray`, so you do not need to match its version. The Python bindings are behind the `python` Cargo feature (`extension-module` when building the Python package), which is off by default. The command line interface is only available in the Python package.