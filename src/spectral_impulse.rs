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
}

/// Largest magnitude of a kernel in each slice along x, y and z (in the rolled
/// order of `SpectralImpulseResponse`, which has zero frequency in the middle)
/// and overall. This is all that selects the retained window.
pub struct SliceMaxima {
    x: Array1<f32>,
    y: Array1<f32>,
    z: Array1<f32>,
    peak: f32,
}

impl SliceMaxima {
    /// Maxima of an fft-ordered `(Nx, Ny, Nz/2 + 1)` real kernel.
    pub fn of_spectrum(spectrum: &Array3<f32>) -> Self {
        let (nx, ny, nz) = spectrum.dim();
        let (mut x, mut y, mut z) = (Array1::zeros(nx), Array1::zeros(ny), Array1::zeros(nz));
        for ((i, j, k), &value) in spectrum.indexed_iter() {
            let magnitude = value.abs();
            x[i] = f32::max(x[i], magnitude);
            y[j] = f32::max(y[j], magnitude);
            z[k] = f32::max(z[k], magnitude);
        }
        let peak = x.iter().cloned().fold(0.0, f32::max);
        SliceMaxima {
            x: roll_1d_array(&x, &((nx / 2) as isize)),
            y: roll_1d_array(&y, &((ny / 2) as isize)),
            z,
            peak,
        }
    }

    /// The window of slices whose maximum is at least `threshold` times the peak.
    /// A last qualifying slice is included (the end indices are exclusive).
    pub fn compression_indices(&self, threshold: f32) -> CompressionIndices {
        let limit = threshold * self.peak;
        let span = |maxima: &Array1<f32>| {
            let first = maxima.iter().position(|&m| m >= limit).unwrap_or(0);
            let end = maxima
                .iter()
                .rposition(|&m| m >= limit)
                .map_or(maxima.len(), |last| last + 1);
            (first, end)
        };
        let (ixmin, ixmax) = span(&self.x);
        let (iymin, iymax) = span(&self.y);
        CompressionIndices {
            Nx_exp: self.x.len(),
            Ny_exp: self.y.len(),
            Nz_exp: self.z.len(),
            ixmin,
            ixmax,
            iymin,
            iymax,
            izmax: span(&self.z).1,
        }
    }
}

/// The window that retains every kernel down to the same relative `threshold`.
pub fn combined_window(kernels: &[SliceMaxima], threshold: f32) -> CompressionIndices {
    CompressionIndices::combine_all(kernels.iter().map(|k| k.compression_indices(threshold)))
        .expect("at least one kernel is required")
}

/// Finds the relative threshold whose combined window discards the fraction
/// `target` of the spectrum. The support sizes are discrete, so the achieved
/// fraction is the smallest one at or above the target.
pub fn threshold_for_compression(kernels: &[SliceMaxima], target: f64) -> Result<f32, String> {
    if target == 0.0 {
        return Ok(0.0);
    }
    bisect_positive(0.0, 1.0, |threshold| {
        combined_window(kernels, threshold).total_compression_ratio() - target
    })
    .map_err(|_| format!("a compression target of {} cannot be reached", target))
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

    /// A kernel with unit entries at the given fft-ordered `(x, y, z)` indices.
    fn maxima(shape: (usize, usize, usize), nonzero: &[[usize; 3]]) -> SliceMaxima {
        let mut spectrum = Array3::zeros(shape);
        for &[i, j, k] in nonzero {
            spectrum[[i, j, k]] = 1.0;
        }
        SliceMaxima::of_spectrum(&spectrum)
    }

    #[test]
    fn compression_window_includes_the_last_qualifying_mode() {
        // In rolled order (zero frequency in the middle) the entries sit at
        // x = 3 and 7 (of 8), y = 2 and 5 (of 6) and z = 0 and 4 (of 5).
        let window = maxima((8, 6, 5), &[[7, 5, 0], [3, 2, 4]]).compression_indices(0.5);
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
        let kernels = [maxima((8, 6, 5), &[[3, 2, 0]])];
        let threshold = threshold_for_compression(&kernels, 0.0).unwrap();
        let window = combined_window(&kernels, threshold);
        assert_eq!(window.total_compression_ratio(), 0.0);
        assert_eq!((window.ixmin, window.ixmax, window.izmax), (0, 8, 5));
    }

    #[test]
    fn target_applies_to_the_union_of_all_kernels() {
        // Two kernels with different supports: the achieved compression of
        // their combined window reaches the target, which UU alone would miss.
        let n = (16, 16, 9);
        let narrow = maxima(
            n,
            &[
                [0, 0, 0],
                [1, 0, 0],
                [15, 0, 0],
                [0, 1, 0],
                [0, 15, 0],
                [0, 0, 1],
            ],
        );
        let wide = maxima(
            n,
            &[
                [0, 0, 0],
                [3, 0, 0],
                [13, 0, 0],
                [0, 3, 0],
                [0, 13, 0],
                [0, 0, 3],
            ],
        );
        let kernels = [narrow, wide];
        let threshold = threshold_for_compression(&kernels, 0.8).unwrap();
        let combined = combined_window(&kernels, threshold).total_compression_ratio();
        let narrow_alone = kernels[0]
            .compression_indices(threshold)
            .total_compression_ratio();
        assert!(combined >= 0.8);
        assert!(narrow_alone > combined);
    }
}
