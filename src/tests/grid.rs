use super::TOL;
use crate::*;

#[test]
fn test_freq_components_even() {
    let (Lx, Ly, Lz) = (10.0, 20.0, 30.0);
    let (Nx, Ny, Nz) = (10, 10, 10);
    let (Kx, Ky, Kz): (Array1<f32>, Array1<f32>, Array1<f32>) =
        stencil::freq_components([Lx, Ly, Lz], [Nx, Ny, Nz]);
    let ans_Kx = [
        0.,
        0.62831855,
        1.256_637_1,
        1.884_955_6,
        2.513_274_2,
        -std::f32::consts::PI,
        -2.513_274_2,
        -1.884_955_6,
        -1.256_637_1,
        -0.62831855,
    ];
    let ans_Ky = [
        0.,
        0.31415927,
        0.62831855,
        0.942_477_8,
        1.256_637_1,
        -1.570_796_4,
        -1.256_637_1,
        -0.942_477_8,
        -0.62831855,
        -0.31415927,
    ];
    let ans_Kz = [
        0.,
        0.20943952,
        0.41887903,
        0.62831855,
        0.83775806,
        std::f32::consts::FRAC_PI_3,
    ];
    Kx.into_iter()
        .zip(ans_Kx.iter())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    Ky.into_iter()
        .zip(ans_Ky.iter())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
    Kz.into_iter()
        .zip(ans_Kz.iter())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}

#[test]
fn test_fftfreq_standard() {
    let arr: Array1<f32> = stencil::fftfreq(10, 1.0);
    let expected = [0.0, 0.1, 0.2, 0.3, 0.4, -0.5, -0.4, -0.3, -0.2, -0.1];
    arr.into_iter()
        .zip(expected.iter())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}

#[test]
fn test_rfftfreq_standard() {
    let arr: Array1<f32> = stencil::rfftfreq(10, 1.0);
    let expected = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5];
    arr.into_iter()
        .zip(expected.iter())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}

#[test]
fn test_get_axes_fft_grid_spacing() {
    let p = StencilConfig {
        length_scale: 1.0,
        gamma: 0.0,
        box_lengths: [10.0, 20.0, 30.0],
        grid_shape: [10, 10, 10],
        aperiodic_axes: [false; 3],
    };
    let (x, y, z) = p.axes();
    assert_eq!(x[0], 0.0);
    assert_eq!(x[9], 9.0);
    assert_eq!(y[9], 18.0);
    assert_eq!(z[9], 27.0);
    assert!((x[1] - x[0] - p.box_lengths[0] / p.grid_shape[0] as f32).abs() < TOL);
    assert!((y[1] - y[0] - p.box_lengths[1] / p.grid_shape[1] as f32).abs() < TOL);
    assert!((z[1] - z[0] - p.box_lengths[2] / p.grid_shape[2] as f32).abs() < TOL);
}

#[test]
fn test_axes_fft_box_convention() {
    let p = StencilConfig {
        length_scale: 1.0,
        gamma: 0.0,
        box_lengths: [10.0, 20.0, 30.0],
        grid_shape: [10, 11, 12],
        aperiodic_axes: [false; 3],
    };
    let (x, y, z) = p.axes();
    let [lx, ly, lz] = p.box_lengths;
    let [nx, ny, nz] = p.grid_shape;

    assert_eq!(x.len(), nx);
    assert_eq!(y.len(), ny);
    assert_eq!(z.len(), nz);

    assert!((x[0] - 0.0).abs() < TOL);
    assert!((x[nx - 1] - lx * (nx - 1) as f32 / nx as f32).abs() < TOL);
    assert!((x[1] - x[0] - lx / nx as f32).abs() < TOL);

    assert!((y[0] - 0.0).abs() < TOL);
    assert!((y[ny - 1] - ly * (ny - 1) as f32 / ny as f32).abs() < TOL);
    assert!((y[1] - y[0] - ly / ny as f32).abs() < TOL);

    assert!((z[0] - 0.0).abs() < TOL);
    assert!((z[nz - 1] - lz * (nz - 1) as f32 / nz as f32).abs() < TOL);
    assert!((z[1] - z[0] - lz / nz as f32).abs() < TOL);
}

#[test]
fn test_linear_wave_numbers_physical_box() {
    let p = StencilConfig {
        length_scale: 1.0,
        gamma: 0.0,
        box_lengths: [10.0, 20.0, 30.0],
        grid_shape: [10, 10, 10],
        aperiodic_axes: [false; 3],
    };
    let (kx, ky, kz) = p.linear_wave_numbers();
    let [nx, ny, nz] = p.grid_shape;

    assert_eq!(kx.len(), nx);
    assert_eq!(ky.len(), ny);
    assert_eq!(kz.len(), nz / 2 + 1);
    assert!((kx[1] - 0.1).abs() < TOL);
    assert!((ky[1] - 0.05).abs() < TOL);
    assert!((kz[1] - 1.0 / 30.0).abs() < TOL);
    assert!((kx[nx - 1] + 0.1).abs() < TOL);
}

#[test]
fn test_aperiodic_linear_wave_numbers_physical_box() {
    let p = StencilConfig {
        length_scale: 1.0,
        gamma: 0.0,
        box_lengths: [10.0, 20.0, 30.0],
        grid_shape: [10, 10, 10],
        aperiodic_axes: [true, false, false],
    };

    let (kx, ky, kz) = p.aperiodic_linear_wave_numbers();
    let [nx, ny, nz] = p.grid_shape;
    let Nx_ext = 2 * nx - 1;

    assert_eq!(kx.len(), Nx_ext);
    assert_eq!(ky.len(), ny);
    assert_eq!(kz.len(), nz / 2 + 1);
    assert!((kx[1] - 1.0 / Nx_ext as f32).abs() < TOL);
    assert!((kx[Nx_ext - 1] + 1.0 / Nx_ext as f32).abs() < TOL);
    assert!((ky[1] - 0.05).abs() < TOL);
    assert!((kz[1] - 1.0 / 30.0).abs() < TOL);
}

#[test]
fn test_distance_matrix() {
    let x: Array1<f32> = array![1.0, 2.0, 4.0];

    let expected: Array2<f32> = array![[0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [3.0, 2.0, 0.0]];
    let ans: Array2<f32> = numerics::distance_matrix(&x);
    ans.into_iter()
        .zip(expected.iter())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}
