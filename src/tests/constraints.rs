use crate::*;

#[test]
fn test_constrained_stencil_preserves_constraint_point() {
    let stencil = Stencil::try_new(
        StencilConfig {
            length_scale: 1.0,
            gamma: 0.0,
            box_lengths: [10.0; 3],
            grid_shape: [8; 3],
            aperiodic_axes: [false; 3],
        },
        0.0,
        Execution::Serial,
    )
    .unwrap();
    let ae = 1.0;
    let seed = 42;
    let (U, _, _) = stencil.generate_turbulence(ae, seed, Execution::Serial);
    let (x, y, z) = stencil.config().axes();

    let ix = 1;
    let iy = 2;
    let iz = 3;
    let constraint = Constraint::u([x[ix], y[iy], z[iz]], U[[ix, iy, iz]]).unwrap();
    let constrained = ConstrainedStencil::try_new(
        stencil.clone(),
        vec![constraint],
        ConstraintOptions {
            correlation_threshold: 0.0,
            spectral_compression_target: 0.0,
            refinement_iterations: 5,
        },
        Execution::Parallel,
    )
    .unwrap();
    let (U_constrained, _, _) = constrained.generate_turbulence(ae, seed, Execution::Serial);

    assert!((U_constrained[[ix, iy, iz]] - U[[ix, iy, iz]]).abs() < 1e-5);
}
