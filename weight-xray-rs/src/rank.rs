use anyhow::{Context, Result, ensure};
use nalgebra::{DMatrix, linalg::SVD};
use serde::Serialize;

use crate::normal::sketch;

const SKETCH_RANK: usize = 256;
const OVERSAMPLE: usize = 16;

#[derive(Clone, Copy, Debug)]
pub enum RankMode {
    /// Match health.randomized_svd_rank on the upper-left block.
    Capped(usize),
    /// Full dense SVD of the whole matrix. Requires O(rows * cols) scratch.
    Exact,
}

impl Default for RankMode {
    fn default() -> Self {
        Self::Capped(512)
    }
}

#[derive(Debug, Serialize)]
pub struct Rank {
    pub valid: bool,
    pub orig_shape: [usize; 2],
    pub submatrix_shape: [usize; 2],
    pub sampled_submatrix: bool,
    pub stable_rank: f64,
    pub rank_99: usize,
    pub rank_99_ratio: f64,
    pub top_sv: f64,
}

pub(crate) fn rounded(value: f64, places: usize) -> f64 {
    // Decimal rounding like Python round(), including binary halfway cases.
    format!("{value:.places$}").parse().unwrap()
}

impl RankMode {
    pub(crate) fn sample_shape(self, shape: [usize; 2]) -> Result<[usize; 2]> {
        match self {
            Self::Capped(cap) => {
                ensure!(cap >= 2, "rank block must be at least 2");
                Ok(if shape.contains(&1) {
                    shape
                } else {
                    shape.map(|n| n.min(cap))
                })
            }
            Self::Exact => Ok(shape),
        }
    }

    pub(crate) fn compute(self, shape: [usize; 2], sample: Vec<f64>) -> Result<Rank> {
        let [m, n] = self.sample_shape(shape)?;
        let dim = m.min(n);
        let mut rank = Rank {
            valid: dim >= 2,
            orig_shape: shape,
            submatrix_shape: [m, n],
            sampled_submatrix: shape != [m, n],
            stable_rank: 0.0,
            rank_99: 0,
            rank_99_ratio: 0.0,
            top_sv: 0.0,
        };
        let fro_sq = sample.iter().map(|x| x * x).sum::<f64>();
        if !rank.valid || fro_sq <= 1e-24 {
            return Ok(rank);
        }

        // A row-major sample is the column-major transpose. For the sketch
        // keep both orientations to use matrix multiplication throughout.
        let transposed = DMatrix::from_vec(n, m, sample);
        let randomized = dim > SKETCH_RANK && matches!(self, Self::Capped(_));
        let input = if randomized {
            let original = transposed.transpose();
            // The seeded projection depends on orientation, even for squares.
            let (a, at) = if m >= n {
                (original, transposed)
            } else {
                (transposed, original)
            };
            let omega = sketch(dim, dim.min(SKETCH_RANK + OVERSAMPLE));
            let q = (&a * omega).qr().q();
            let qz = (&at * q).qr().q();
            let q = (a * qz).qr().q();
            at * q
        } else {
            transposed
        };
        let mut sv = SVD::try_new(input, false, false, f64::EPSILON * 5.0, 100_000)
            .context("SVD did not converge")?
            .singular_values;
        if !randomized {
            // NumPy returns single-precision singular values on f32 input.
            sv.apply(|x| *x = (*x as f32) as f64);
        }
        let count = if randomized { SKETCH_RANK } else { dim };
        let top = sv[0];
        rank.top_sv = rounded(top, 6);
        if top > 1e-12 {
            rank.stable_rank = rounded(fro_sq / (top * top), 3);
        }
        let mut energy = 0.0;
        rank.rank_99 = dim;
        for (i, sigma) in sv.iter().take(count).enumerate() {
            energy += sigma * sigma;
            if energy / fro_sq >= 0.99 {
                rank.rank_99 = i + 1;
                break;
            }
        }
        let captured = energy / fro_sq;
        if randomized && captured < 0.99 {
            let extra = (dim - count) as f64 * (0.99 - captured) / (1.0 - captured);
            rank.rank_99 = count + extra.ceil() as usize;
        }
        rank.rank_99_ratio = rounded(rank.rank_99 as f64 / dim as f64, 4);
        Ok(rank)
    }
}
