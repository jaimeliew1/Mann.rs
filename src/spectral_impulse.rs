use ndarray::prelude::*;

use numpy::Complex32;

use crate::utilities::{bisect_positive, roll_1d_array, roll_3d_array};

pub struct SpectralImpulseResponse {
    pub impulse: Array3<Complex32>,
    pub kx: Array1<f32>,
    pub ky: Array1<f32>,
    pub kz: Array1<f32>,
}

#[derive(Clone, Debug)]
pub struct CompressionIndices {
    Nx_exp: usize,
    Ny_exp: usize,
    Nz_exp: usize,
    ixmin: usize,
    ixmax: usize,
    iymin: usize,
    iymax: usize,
    izmax: usize,
}

impl CompressionIndices {
    /// Returns the bounding `CompressionIndices` that encloses all given indices.
    ///
    /// Combines multiple `CompressionIndices` into one by taking the element-wise
    /// min/max across the iterator:
    /// - `ixmin`, `iymin`: minimum of all values
    /// - `ixmax`, `iymax`, `izmax`: maximum of all values
    /// - `Nx_exp`, `Ny_exp`, `Nz_exp`: taken from the first element (not checked for consistency)
    ///
    /// # Parameters
    /// - `iter`: Any iterator of `CompressionIndices`
    ///
    /// # Returns
    /// - `Some(CompressionIndices)` if input is non-empty
    /// - `None` if input is empty      
    pub fn combine_all<I>(iter: I) -> Option<Self>
    where
        I: IntoIterator<Item = CompressionIndices>,
    {
        iter.into_iter().fold(None, |acc, item| {
            Some(match acc {
                None => item,
                Some(current) => CompressionIndices {
                    Nx_exp: current.Nx_exp,
                    Ny_exp: current.Ny_exp,
                    Nz_exp: current.Nz_exp,
                    ixmin: current.ixmin.min(item.ixmin),
                    ixmax: current.ixmax.max(item.ixmax),
                    iymin: current.iymin.min(item.iymin),
                    iymax: current.iymax.max(item.iymax),
                    izmax: current.izmax.max(item.izmax),
                },
            })
        })
    }

    /// Returns the compression ratios in each dimension (x, y, z).
    ///
    /// Each ratio is the size of the compressed range divided by the full dimension size.
    /// Values are in the range `(0.0, 1.0]`.
    pub fn compression_ratios(&self) -> (f64, f64, f64) {
        let x_ratio = (self.ixmax - self.ixmin) as f64 / self.Nx_exp as f64;
        let y_ratio = (self.iymax - self.iymin) as f64 / self.Ny_exp as f64;
        let z_ratio = self.izmax as f64 / self.Nz_exp as f64;
        (1.0 - x_ratio, 1.0 - y_ratio, 1.0 - z_ratio)
    }

    /// Returns the total compression ratio as the product of per-axis ratios.
    pub fn total_compression_ratio(&self) -> f64 {
        let (rx, ry, rz) = self.compression_ratios();
        1.0 - (1.0 - rx) * (1.0 - ry) * (1.0 - rz)
    }
}

impl SpectralImpulseResponse {
    pub fn new(impulse: Array3<f32>, kx: Array1<f32>, ky: Array1<f32>, kz: Array1<f32>) -> Self {
        let (Nx_exp, Ny_exp): (usize, usize) = (kx.len(), ky.len());
        let (xroll, yroll, zroll): (isize, isize, isize) =
            ((&Nx_exp / 2) as isize, (&Ny_exp / 2) as isize, 0);

        let kxs: Array1<f32> = roll_1d_array(&kx, &xroll);
        let kys: Array1<f32> = roll_1d_array(&ky, &yroll);
        let kzs: Array1<f32> = roll_1d_array(&kz, &zroll);

        let impulse_out: Array3<Complex32> =
            roll_3d_array(&impulse, &xroll, &yroll, &zroll).mapv(|x| Complex32::new(x, 0.0));

        SpectralImpulseResponse {
            impulse: impulse_out,
            kx: kxs,
            ky: kys,
            kz: kzs,
        }
    }

    pub fn get_thres_from_compression_ratio(&self, cr_target: f64) -> f32 {
        if cr_target == 0.0 {
            return 0.0;
        }
        let f = |thres: f32| {
            self.get_compression_indices(thres)
                .total_compression_ratio()
                - cr_target
        };
        bisect_positive(0.0, 1.0, f).unwrap()
    }
    pub fn get_compression_indices(&self, impulse_thres: f32) -> CompressionIndices {
        let (Nx_exp, Ny_exp, Nz_exp): (usize, usize, usize) =
            (self.kx.len(), self.ky.len(), self.kz.len());

        if impulse_thres == 0.0 {
            return CompressionIndices {
                Nx_exp: Nx_exp,
                Ny_exp: Ny_exp,
                Nz_exp: Nz_exp,
                ixmin: 0,
                ixmax: Nx_exp,
                iymin: 0,
                iymax: Ny_exp,
                izmax: Nz_exp,
            };
        }
        let impulse_max: f32 = self
            .impulse
            .iter()
            .map(|value| value.norm())
            .fold(0.0, f32::max);

        let ixmin: usize = self
            .impulse
            .axis_iter(Axis(0))
            .position(|x| {
                x.map(|v| v.norm())
                    .fold(f32::NEG_INFINITY, |acc, v| acc.max(*v))
                    >= impulse_thres * impulse_max
            })
            .unwrap_or(0);

        let ixmax: usize = self
            .impulse
            .axis_iter(Axis(0))
            .rposition(|x| {
                x.map(|v| v.norm())
                    .fold(f32::NEG_INFINITY, |acc, v| acc.max(*v))
                    >= impulse_thres * impulse_max
            })
            .map_or(Nx_exp, |last| last + 1);

        let iymin: usize = self
            .impulse
            .axis_iter(Axis(1))
            .position(|x| {
                x.map(|v| v.norm())
                    .fold(f32::NEG_INFINITY, |acc, v| acc.max(*v))
                    >= impulse_thres * impulse_max
            })
            .unwrap_or(0);

        let iymax: usize = self
            .impulse
            .axis_iter(Axis(1))
            .rposition(|x| {
                x.map(|v| v.norm())
                    .fold(f32::NEG_INFINITY, |acc, v| acc.max(*v))
                    >= impulse_thres * impulse_max
            })
            .map_or(Ny_exp, |last| last + 1);

        let izmax: usize = self
            .impulse
            .axis_iter(Axis(2))
            .rposition(|x| {
                x.map(|v| v.norm())
                    .fold(f32::NEG_INFINITY, |acc, v| acc.max(*v))
                    >= impulse_thres * impulse_max
            })
            .map_or(Nz_exp, |last| last + 1);

        CompressionIndices {
            Nx_exp: Nx_exp,
            Ny_exp: Ny_exp,
            Nz_exp: Nz_exp,
            ixmin: ixmin,
            ixmax: ixmax,
            iymin: iymin,
            iymax: iymax,
            izmax: izmax,
        }
    }
}

/// Signed mode number and fft-order index of one retained mode along an axis.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub index: usize,
    pub signed: i64,
}

/// Position of the kernel `(a, b)` among the six unique ones
/// (UU, UV, UW, VV, VW, WW).
pub fn kernel_index(a: usize, b: usize) -> usize {
    [[0, 1, 2], [1, 3, 4], [2, 4, 5]][a][b]
}

/// The six unique spectral correlation kernels restricted to the retained
/// support, stored on the same `(x, y, z)` mode lists. Both the constraint
/// matrix and the field correction are built from these kernels, so they are
/// consistent for every compression level.
pub struct RetainedSpectrum {
    /// Real-space shape of the extended grid.
    pub shape: [usize; 3],
    pub x: Vec<Mode>,
    pub y: Vec<Mode>,
    pub z: Vec<Mode>,
    pub kernels: [Array3<f32>; 6],
}

impl RetainedSpectrum {
    /// `spectra` are fft-ordered `(Nx, Ny, Nz/2 + 1)` kernels and `indices`
    /// the retained window of their `SpectralImpulseResponse` (rolled so that
    /// index `r` is signed mode `r - N/2`).
    pub fn new(spectra: &[Array3<f32>; 6], indices: &CompressionIndices) -> Self {
        let (nx, ny, nzh) = spectra[0].dim();
        let axis_modes = |range: std::ops::Range<usize>, n: usize| -> Vec<Mode> {
            range
                .map(|r| Mode {
                    index: (r + n - n / 2) % n,
                    signed: r as i64 - (n / 2) as i64,
                })
                .collect()
        };
        let x = axis_modes(indices.ixmin..indices.ixmax, nx);
        let y = axis_modes(indices.iymin..indices.iymax, ny);
        let z: Vec<Mode> = (0..indices.izmax)
            .map(|i| Mode {
                index: i,
                signed: i as i64,
            })
            .collect();
        let kernels = std::array::from_fn(|p| {
            Array3::from_shape_fn((x.len(), y.len(), z.len()), |(i, j, k)| {
                spectra[p][[x[i].index, y[j].index, z[k].index]]
            })
        });
        RetainedSpectrum {
            shape: [nx, ny, 2 * (nzh - 1)],
            x,
            y,
            z,
            kernels,
        }
    }

    pub fn dim(&self) -> (usize, usize, usize) {
        (self.x.len(), self.y.len(), self.z.len())
    }

    /// Multiplicity of z mode `iz` in the half spectrum: the conjugate half is
    /// counted once, except for the zero and Nyquist planes.
    pub fn z_weight(&self, iz: usize) -> f64 {
        if self.z[iz].signed == 0 || 2 * iz == self.shape[2] {
            1.0
        } else {
            2.0
        }
    }

    /// Zero-pads values on the retained support into a full fft-ordered half
    /// spectrum `(Nx, Ny, Nz/2 + 1)`.
    pub fn embed<S>(&self, retained: &ArrayBase<S, Ix3>) -> Array3<Complex32>
    where
        S: ndarray::Data<Elem = Complex32>,
    {
        let mut out = Array3::zeros((self.shape[0], self.shape[1], self.shape[2] / 2 + 1));
        for ((i, j, k), &value) in retained.indexed_iter() {
            out[[self.x[i].index, self.y[j].index, self.z[k].index]] = value;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(shape: (usize, usize, usize), nonzero: &[[usize; 3]]) -> SpectralImpulseResponse {
        let mut impulse = Array3::zeros(shape);
        for &[i, j, k] in nonzero {
            impulse[[i, j, k]] = Complex32::new(1.0, 0.0);
        }
        SpectralImpulseResponse {
            impulse,
            kx: Array1::zeros(shape.0),
            ky: Array1::zeros(shape.1),
            kz: Array1::zeros(shape.2),
        }
    }

    #[test]
    fn compression_window_includes_the_last_qualifying_mode() {
        let response = response((8, 6, 5), &[[3, 2, 0], [7, 5, 4]]);
        let window = response.get_compression_indices(0.5);
        assert_eq!(
            (
                window.ixmin,
                window.ixmax,
                window.iymin,
                window.iymax,
                window.izmax
            ),
            (3, 8, 2, 6, 5)
        );
        let expected = 1.0 - (5.0 * 4.0 * 5.0) / (8.0 * 6.0 * 5.0);
        assert!((window.total_compression_ratio() - expected).abs() < 1e-12);
    }

    #[test]
    fn zero_target_keeps_everything() {
        let response = response((8, 6, 5), &[[3, 2, 0]]);
        let threshold = response.get_thres_from_compression_ratio(0.0);
        let window = response.get_compression_indices(threshold);
        assert_eq!(window.total_compression_ratio(), 0.0);
        assert_eq!((window.ixmin, window.ixmax, window.izmax), (0, 8, 5));
    }
}
