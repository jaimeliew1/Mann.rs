use super::TOL;
use crate::tensors::*;
use crate::*;

#[test]
fn test_vonkarman_spectrum() {
    let ae = 2.0;
    let k = 2.0;
    let L = 2.0;

    let correct = 0.530_535_76;
    let ans = tensors::vonkarman_spectrum(ae, k, L);

    assert!((ans - correct).abs() < TOL);
}

#[test]
fn test_lifetime_approx() {
    let kL = 1.0;
    let correct = 1.234_123_3;

    let ans = tensors::lifetime_approx(kL);

    assert!((ans - correct).abs() < TOL);
}

#[test]
fn test_isotropic_tensor() {
    let ae: f32 = 1.0;
    let L: f32 = 1.0;
    let K = &[1.0, 2.0, 3.0];

    let correct = [
        [4.813_654_5e-4, -7.405_622_5e-5, -1.110_843_4e-4],
        [-7.405_622_5e-5, 3.702_811e-4, -2.221_686_7e-4],
        [-1.110_843_4e-4, -2.221_686_7e-4, 1.851_405_5e-4],
    ];
    let ans: Array2<f32> = IsotropicTensor::new(ae, L).tensor(K);
    ans.into_iter()
        .zip(correct.iter().flatten())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}
#[test]
fn test_sqrt_isotropic_tensor() {
    let ae: f32 = 1.0;
    let L: f32 = 1.0;
    let K = &[1.0, 2.0, 3.0];

    let correct = [
        [0., 0.01825522, -0.01217015],
        [-0.01825522, 0., 0.00608507],
        [0.01217015, -0.00608507, 0.],
    ];
    let ans: Array2<f32> = IsotropicTensor::new(ae, L).decomp(K);
    ans.into_iter()
        .zip(correct.iter().flatten())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}
#[test]
fn test_sheared_transform() {
    let gamma = 1.0;
    let ae: f32 = 1.0;
    let L: f32 = 1.0;
    let K = &[1.0, 2.0, 3.0];

    let correct = [
        [1., 0., -0.40395476],
        [0., 1., 0.12190881],
        [0., 0., 1.195048],
    ];
    let ans: Array2<f32> = MannTensor::new(ae, L, gamma).sheared_transform(K);

    ans.into_iter()
        .zip(correct.iter().flatten())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}
#[test]
fn test_sheared_sqrt() {
    let gamma = 1.0;
    let ae: f32 = 1.0;
    let L: f32 = 1.0;
    let K = &[1.0, 2.0, 3.0];

    let correct = [
        [-0.0038791, 0.01838437, -0.0096028],
        [-0.01527416, -0.00058533, 0.0048014],
        [0.0114758, -0.0057379, 0.],
    ];
    let ans: Array2<f32> = MannTensor::new(ae, L, gamma).decomp(K);
    ans.into_iter()
        .zip(correct.iter().flatten())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}
#[test]
fn test_sheared() {
    let gamma = 1.0;
    let ae: f32 = 1.0;
    let L: f32 = 1.0;
    let K = &[1.0, 2.0, 3.0];

    let correct = [
        [4.452_460_9e-4, 2.382_084_9e-6, -1.500_034_1e-4],
        [2.382_084_9e-6, 2.566_958_7e-4, -1.719_246e-4],
        [-1.500_034_1e-4, -1.719_246e-4, 1.646_175_4e-4],
    ];
    let ans: Array2<f32> = MannTensor::new(ae, L, gamma).tensor(K);
    ans.into_iter()
        .zip(correct.iter().flatten())
        .for_each(|(a, b)| assert!((a - b).abs() < TOL));
}
