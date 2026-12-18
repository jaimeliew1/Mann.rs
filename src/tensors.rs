//! Spectral tensor models: isotropic, sheared (Mann) and sinc-corrected Mann,
//! together with their decompositions.

use crate::numerics::{adaptive_quadrature_2d, sinc2};
use ndarray::prelude::*;
use std::f32::consts::PI;

/// Cholesky factor of a symmetric positive definite 3x3 matrix.
fn cholesky(matrix: Array2<f32>) -> Array2<f32> {
    let mut l: Array2<f32> = Array2::<f32>::zeros((3, 3));

    for i in 0..3 {
        for j in 0..=i {
            let sum = if i == j {
                let mut s = 0.0;
                for k in 0..j {
                    s += l[[j, k]] * l[[j, k]];
                }
                (matrix[[j, j]] - s).sqrt()
            } else {
                let mut s = 0.0;
                for k in 0..j {
                    s += l[[i, k]] * l[[j, k]];
                }
                (1.0 / l[[j, j]]) * (matrix[[i, j]] - s)
            };

            if i == j {
                if sum <= 0.0 {
                    panic!(); // Matrix is not positive definite
                }
            } else if l[[j, j]] <= 0.0 {
                panic!(); // Matrix is not positive definite
            }

            l[[i, j]] = sum;
        }
    }

    l
}

pub(crate) fn lifetime_approx(mut k_length: f32) -> f32 {
    if k_length < 0.005 {
        k_length = 0.005;
    }
    let k_length_squared = k_length.powi(2);
    (1.0 + k_length_squared).powf(1.0 / 6.0) / k_length
        * (1.2050983316598936 - 0.04079766636961979 * k_length
            + 1.1050803451576134 * k_length_squared)
        / (1.0 - 0.04103886513006046 * k_length + 1.1050902034670118 * k_length_squared)
}

pub(crate) fn vonkarman_spectrum(ae: f32, k: f32, length_scale: f32) -> f32 {
    ae * length_scale.powf(5.0 / 3.0) * (length_scale * k).powi(4)
        / (1.0 + (length_scale * k).powi(2)).powf(17.0 / 6.0)
}

/// Isotropic spectral tensor.
pub struct IsotropicTensor<T> {
    /// $\alpha\epsilon^{2/3}$
    pub ae: T,
    /// Length scale, $L$
    pub length_scale: T,
}

impl IsotropicTensor<f32> {
    pub fn new(ae: f32, length_scale: f32) -> Self {
        IsotropicTensor { ae, length_scale }
    }
}

/// Sheared (Mann) spectral tensor.
pub struct MannTensor<T> {
    /// $\alpha\epsilon^{2/3}$
    pub ae: T,
    /// Length scale, $L$
    pub length_scale: T,
    /// Lifetime parameter, $\Gamma$
    pub gamma: T,
}

impl MannTensor<f32> {
    pub fn new(ae: f32, length_scale: f32, gamma: f32) -> Self {
        MannTensor {
            ae,
            length_scale,
            gamma,
        }
    }

    /// Isotropic to sheared tensor transformation matrix.
    pub fn sheared_transform(&self, wave_vector: &[f32]) -> Array2<f32> {
        let k = wave_vector;
        let k_norm2 = k.iter().map(|x| x * x).sum::<f32>();
        if k_norm2 == 0.0 {
            return Array2::zeros((3, 3));
        }
        let beta = self.gamma * lifetime_approx((k_norm2).sqrt() * self.length_scale);

        // Equation (12)
        let k0: Array1<f32> = arr1(k) + arr1(&[0.0, 0.0, beta * k[0]]);
        let k0_norm2 = k0.dot(&k0);
        let (zeta1, zeta2);
        if k[0] == 0.0 {
            zeta1 = -beta;
            zeta2 = 0.0;
        } else {
            // Equation (15)
            let c1 = beta * k[0].powi(2) * (k0_norm2 - 2.0 * k0[2].powi(2) + beta * k[0] * k0[2])
                / (k_norm2 * (k[0].powi(2) + k[1].powi(2)));
            // Equation (16)
            let c2 = k[1] * k0_norm2 / (k[0].powi(2) + k[1].powi(2)).powf(3.0 / 2.0)
                * (beta * k[0] * (k[0].powi(2) + k[1].powi(2)).sqrt())
                    .atan2(k0_norm2 - k0[2] * k[0] * beta);
            // Equation (14)
            zeta1 = c1 - k[1] / k[0] * c2;
            zeta2 = k[1] / k[0] * c1 + c2;
        }
        // Equation (13)
        arr2(&[
            [1.0, 0.0, zeta1],
            [0.0, 1.0, zeta2],
            [0.0, 0.0, k0_norm2 / k_norm2],
        ])
    }
}

/// Sheared (Mann) spectral tensor averaged over the box cross-section with a
/// sinc window.
pub struct SincCorrectedMannTensor<T> {
    /// $\alpha\epsilon^{2/3}$
    pub ae: T,
    /// Length scale, $L$
    pub length_scale: T,
    /// Lifetime parameter, $\Gamma$
    pub gamma: T,
    /// Lateral box length, $L\_y$
    pub length_y: T,
    /// Vertical box length, $L\_z$
    pub length_z: T,
    /// Adaptive integration tolerance
    pub tolerance: T,
    /// Adaptive integration minimum depth
    pub min_depth: u64,
}

impl SincCorrectedMannTensor<f32> {
    pub fn new(
        ae: f32,
        length_scale: f32,
        gamma: f32,
        length_y: f32,
        length_z: f32,
        tolerance: f32,
        min_depth: u64,
    ) -> Self {
        SincCorrectedMannTensor {
            ae,
            length_scale,
            gamma,
            length_y,
            length_z,
            tolerance,
            min_depth,
        }
    }

    /// Sinc-corrected spectral tensor with additional information.
    pub fn tensor_info(&self, wave_vector: &[f32]) -> (Array2<f32>, u64) {
        let k = wave_vector;
        let mann = MannTensor::new(self.ae, self.length_scale, self.gamma);

        let func = |y: f32, z: f32| {
            sinc2(y * self.length_y / 2.0)
                * sinc2(z * self.length_z / 2.0)
                * mann.tensor(&[k[0], k[1] + y, k[2] + z])
        };

        let (mut out, neval): (Array2<f32>, u64) = adaptive_quadrature_2d(
            func,
            -2.0 * PI / self.length_y,
            2.0 * PI / self.length_y,
            -2.0 * PI / self.length_z,
            2.0 * PI / self.length_z,
            self.tolerance,
            self.min_depth,
        );

        out *= 1.22686 * self.length_y * self.length_z / (2.0 * PI).powi(2);
        (out, neval)
    }
}

/// A spectral tensor model: the tensor and its decomposition at a wave vector.
pub trait SpectralTensor<T> {
    /// Returns the tensor.
    fn tensor(&self, wave_vector: &[T]) -> Array2<T>;

    /// Returns the tensor decomposition.
    fn decomp(&self, wave_vector: &[T]) -> Array2<T>;
}

impl SpectralTensor<f32> for IsotropicTensor<f32> {
    /// Isotropic spectral tensor
    ///
    /// Generates the incompressible isotropic turbulence spectral tensor as
    /// described in Equation (8). $$
    /// \mathbf{\Phi}^{\text{ISO}}\_{ij}(\mathbf{k}) =
    /// \frac{E(|\mathbf{k}|)}{4\pi|\mathbf{k}|^4}(\delta\_{ij}|\mathbf{k}|^2 -
    /// k\_ik\_j) $$
    ///
    fn tensor(&self, wave_vector: &[f32]) -> Array2<f32> {
        let k = wave_vector;
        let k_norm = k.iter().map(|x| x * x).sum::<f32>().sqrt();
        if k_norm == 0.0 {
            return Array2::zeros((3, 3));
        }
        let energy = vonkarman_spectrum(self.ae, k_norm, self.length_scale);
        let mut tensor: Array2<f32> = arr2(&[
            [k[1].powi(2) + k[2].powi(2), -k[0] * k[1], -k[0] * k[2]],
            [-k[0] * k[1], k[0].powi(2) + k[2].powi(2), -k[1] * k[2]],
            [-k[0] * k[2], -k[1] * k[2], k[0].powi(2) + k[1].powi(2)],
        ]);
        tensor *= energy / (4.0 * PI * k_norm.powi(4));
        tensor
    }

    /// Decomposition of isotropic spectral tensor
    ///
    /// Generates the decomposition of the isotropic spectral tensor,
    /// $\mathbf{\phi}(\mathbf{k})$, where
    /// $\mathbf{\phi}^\*(\mathbf{k})\mathbf{\phi}(\mathbf{k}) =
    /// \mathbf{\Phi}^{\text{ISO}}(\mathbf{k})$.
    fn decomp(&self, wave_vector: &[f32]) -> Array2<f32> {
        let k = wave_vector;
        let k_norm = k.iter().map(|x| x * x).sum::<f32>().sqrt();
        if k_norm == 0.0 {
            return Array2::zeros((3, 3));
        }
        let energy = vonkarman_spectrum(self.ae, k_norm, self.length_scale);
        let mut tensor: Array2<f32> =
            arr2(&[[0.0, k[2], -k[1]], [-k[2], 0.0, k[0]], [k[1], -k[0], 0.0]]);
        tensor *= (energy / PI).sqrt() / (2.0 * k_norm.powi(2));
        tensor
    }
}

impl SpectralTensor<f32> for MannTensor<f32> {
    /// Sheared (Mann) spectral tensor
    fn tensor(&self, wave_vector: &[f32]) -> Array2<f32> {
        let k = wave_vector;
        let k_norm2 = k.iter().map(|x| x * x).sum::<f32>();
        if k_norm2 == 0.0 {
            return Array2::zeros((3, 3));
        }
        let transform: Array2<f32> = self.sheared_transform(k);
        let beta = self.gamma * lifetime_approx((k_norm2).sqrt() * self.length_scale);

        // Equation (12)
        let k0: Array1<f32> = arr1(k) + arr1(&[0.0, 0.0, beta * k[0]]);
        let iso_tensor =
            IsotropicTensor::new(self.ae, self.length_scale).tensor(k0.as_slice().unwrap());

        transform.dot(&iso_tensor).dot(&transform.t())
    }

    /// Decomposition of sheared (Mann) spectral tensor
    fn decomp(&self, wave_vector: &[f32]) -> Array2<f32> {
        let k = wave_vector;
        let k_norm2 = k.iter().map(|x| x * x).sum::<f32>();
        if k_norm2 == 0.0 {
            return Array2::zeros((3, 3));
        }
        let transform: Array2<f32> = self.sheared_transform(k);
        let beta = self.gamma * lifetime_approx((k_norm2).sqrt() * self.length_scale);

        // Equation (12)
        let k0: Array1<f32> = arr1(k) + arr1(&[0.0, 0.0, beta * k[0]]);
        let iso_tensor =
            IsotropicTensor::new(self.ae, self.length_scale).decomp(k0.as_slice().unwrap());

        transform.dot(&iso_tensor)
    }
}

impl SpectralTensor<f32> for SincCorrectedMannTensor<f32> {
    /// Sheared spectral tensor with sinc correction
    fn tensor(&self, wave_vector: &[f32]) -> Array2<f32> {
        let (out, _): (Array2<f32>, u64) = self.tensor_info(wave_vector);
        out
    }

    /// Decomposition of sheared spectral tensor with sinc correction using a Cholesky decomposition.
    fn decomp(&self, wave_vector: &[f32]) -> Array2<f32> {
        cholesky(self.tensor(wave_vector))
    }
}
