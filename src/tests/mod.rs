#![allow(non_snake_case)]
#![cfg(test)]

use crate::{Execution, Stencil, StencilConfig};

static TOL: f32 = 1e-5;

fn config(
    length_scale: f32,
    gamma: f32,
    box_lengths: [f32; 3],
    grid_shape: [usize; 3],
    aperiodic_axes: [bool; 3],
) -> StencilConfig {
    StencilConfig {
        length_scale,
        gamma,
        box_lengths,
        grid_shape,
        aperiodic_axes,
    }
}

fn build_stencil(config: StencilConfig, sinc_threshold: f32, execution: Execution) -> Stencil {
    Stencil::try_new(config, sinc_threshold, execution).unwrap()
}

mod constraints;
mod discrete_spectrum;
mod fourier_observation;
mod generation_baseline;
mod grid;
mod tensors;
