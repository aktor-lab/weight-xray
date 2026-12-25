use anyhow::{Context, Result};
use serde::Serialize;

use crate::decode::{Cell, Dtype, Matrix};
use crate::rank::{Rank, RankMode, rounded};

#[derive(Debug, Serialize)]
pub struct Diagnostics {
    pub rows: Audit,
    pub columns: Audit,
    pub corruption: Corruption,
    pub rank: Rank,
}

/// Equivalent to formats.analyze_tensor with keep_masks=True.
#[derive(Debug, Serialize)]
pub struct Audit {
    pub dtype: Dtype,
    pub raw_shape: [usize; 2],
    pub eff_shape: [usize; 2],
    pub out_axis: usize,
    pub total_bytes: usize,
    pub total_elems: usize,
    pub pos_zero_elems: usize,
    pub neg_zero_elems: usize,
    pub zero_elems: usize,
    pub neurons: usize,
    pub dead_neurons: usize,
    pub effective_dead_neurons: usize,
    pub blocks32: usize,
    pub dead_blocks32: usize,
    pub dead_bytes: usize,
    pub dead_mask: Vec<bool>,
    pub effective_dead_mask: Vec<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub near_stats: Option<NearStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_stats: Option<ScaleStats>,
}

#[derive(Debug, Serialize)]
pub struct NearStats {
    pub rms_thresh: f64,
    pub max_abs_lt_1e5: usize,
    pub max_abs_lt_1e3: usize,
    pub rms_lt_thresh: usize,
    pub rms_lt_1e4: usize,
    pub rms_values: Vec<f64>,
    pub max_abs_values: Vec<f64>,
    pub near_thresh_mask: Vec<bool>,
    pub near_1e3_mask: Vec<bool>,
}

#[derive(Debug, Serialize)]
pub struct ScaleStats {
    pub scale_dtype: Dtype,
    pub scale_shape: Vec<usize>,
    pub matched_shape: bool,
    pub zero_scale_blocks: usize,
    pub total_scale_blocks: usize,
    pub effective_dead_neurons: usize,
}

#[derive(Debug, Serialize)]
pub struct Corruption {
    pub dtype: Dtype,
    pub shape: [usize; 2],
    pub total_elems: usize,
    pub nan_count: usize,
    pub inf_count: usize,
    pub subnormal_count: usize,
    pub subnormal_pct: f64,
    pub saturated_count: usize,
    pub saturated_pct: f64,
    pub saturated_blocks: usize,
    pub total_blocks: usize,
    pub saturated_block_pct: f64,
    pub zero_scale_blocks: usize,
    pub total_scale_blocks: usize,
    pub zero_scale_pct: f64,
    pub nonfinite_scale_blocks: usize,
}

#[derive(Default)]
struct Counts {
    positive_zeros: usize,
    negative_zeros: usize,
    nan: usize,
    inf: usize,
    subnormal: usize,
    saturated: usize,
}

impl Counts {
    fn record(&mut self, x: f32, dtype: Dtype) {
        self.positive_zeros += usize::from(x.to_bits() == 0);
        self.negative_zeros += usize::from(x.to_bits() == (-0.0f32).to_bits());
        self.nan += usize::from(x.is_nan());
        self.inf += usize::from(x.is_infinite());
        let mag = x.abs();
        // The Python corruption check counts subnormals only in dense formats.
        let (min_normal, saturation) = match dtype {
            Dtype::F32 | Dtype::BF16 => (f32::MIN_POSITIVE, None),
            Dtype::F16 => (half::f16::MIN_POSITIVE.to_f32_const(), Some(65504.0)),
            Dtype::E4M3 => (0.0, Some(448.0)),
            Dtype::E5M2 => (0.0, Some(57344.0)),
            _ => unreachable!(),
        };
        self.subnormal += usize::from(mag > 0.0 && mag < min_normal);
        self.saturated += usize::from(saturation == Some(mag));
    }

    fn corruption(&self, matrix: Matrix<'_>) -> Corruption {
        let total_elems = matrix.shape().into_iter().product();
        let mut zero = 0;
        let mut nonfinite = 0;
        let mut total = 0;
        if let Some(scale) = matrix.scale {
            for x in scale.values() {
                total += 1;
                zero += usize::from(scale.zero_scale(x));
                nonfinite += usize::from(!x.is_finite());
            }
        }
        let pct = |n, d: usize| rounded(100.0 * n as f64 / d.max(1) as f64, 6);
        Corruption {
            dtype: matrix.weight.dtype,
            shape: matrix.shape(),
            total_elems,
            nan_count: self.nan,
            inf_count: self.inf,
            subnormal_count: self.subnormal,
            subnormal_pct: pct(self.subnormal, total_elems),
            saturated_count: self.saturated,
            saturated_pct: pct(self.saturated, total_elems),
            // Block saturation is only defined for packed FP4.
            saturated_blocks: 0,
            total_blocks: 0,
            saturated_block_pct: 0.0,
            zero_scale_blocks: zero,
            total_scale_blocks: total,
            zero_scale_pct: pct(zero, total),
            nonfinite_scale_blocks: nonfinite,
        }
    }
}

#[derive(Clone, Default)]
struct Channel {
    live: bool,
    effective_live: bool,
    max_abs: f32,
    sum_sq: f64,
}

impl Channel {
    fn record(&mut self, cell: Cell, near: bool) {
        self.live |= cell.raw != 0.0;
        self.effective_live |= cell.raw != 0.0 && !cell.zero_scale;
        if near {
            // Nonfinite neurons must never count as near-zero. Square in
            // float32, accumulate in float64 as in _compute_near_stats.
            let x = if cell.decoded.is_finite() {
                cell.decoded.abs()
            } else {
                f32::INFINITY
            };
            self.max_abs = self.max_abs.max(x);
            self.sum_sq += f64::from(x * x);
        }
    }
}

fn count(mask: &[bool]) -> usize {
    mask.iter().filter(|&&b| b).count()
}

impl NearStats {
    fn new(channels: &[Channel], len: usize) -> Self {
        let rms_thresh = 1e-4;
        let rms_values: Vec<_> = channels
            .iter()
            .map(|c| (c.sum_sq / len as f64).sqrt())
            .collect();
        let near_thresh_mask: Vec<_> = rms_values.iter().map(|&v| v < rms_thresh).collect();
        let near_1e3_mask: Vec<_> = channels.iter().map(|c| c.max_abs < 1e-3).collect();
        Self {
            rms_thresh,
            max_abs_lt_1e5: channels.iter().filter(|c| c.max_abs < 1e-5).count(),
            max_abs_lt_1e3: count(&near_1e3_mask),
            rms_lt_thresh: count(&near_thresh_mask),
            rms_lt_1e4: count(&near_thresh_mask),
            rms_values,
            max_abs_values: channels.iter().map(|c| f64::from(c.max_abs)).collect(),
            near_thresh_mask,
            near_1e3_mask,
        }
    }
}

impl Audit {
    fn new(
        matrix: Matrix<'_>,
        axis: usize,
        channels: &[Channel],
        counts: &Counts,
        corruption: &Corruption,
        near: bool,
    ) -> Self {
        let len = matrix.shape()[axis];
        let dead_mask: Vec<_> = channels.iter().map(|c| !c.live).collect();
        let effective_dead_mask: Vec<_> = channels.iter().map(|c| !c.effective_live).collect();
        let dead_neurons = count(&dead_mask);
        let effective_dead_neurons = count(&effective_dead_mask);
        let scale_stats = matrix.scale.map(|s| ScaleStats {
            scale_dtype: s.dtype,
            scale_shape: s.shape.to_vec(),
            matched_shape: matrix.matched_scale(),
            zero_scale_blocks: corruption.zero_scale_blocks,
            total_scale_blocks: corruption.total_scale_blocks,
            effective_dead_neurons,
        });
        Self {
            dtype: matrix.weight.dtype,
            raw_shape: matrix.shape(),
            eff_shape: matrix.shape(),
            out_axis: axis,
            total_bytes: matrix.weight.bytes().len(),
            total_elems: corruption.total_elems,
            pos_zero_elems: counts.positive_zeros,
            neg_zero_elems: counts.negative_zeros,
            zero_elems: counts.positive_zeros + counts.negative_zeros,
            neurons: channels.len(),
            dead_neurons,
            effective_dead_neurons,
            blocks32: channels.len() / 32,
            dead_blocks32: dead_mask
                .as_chunks::<32>()
                .0
                .iter()
                .filter(|b| b.iter().all(|&d| d))
                .count(),
            dead_bytes: dead_neurons * len * matrix.weight.dtype.width(),
            dead_mask,
            effective_dead_mask,
            scale_stats,
            near_stats: near.then(|| NearStats::new(channels, len)),
        }
    }
}

/// Scan both axes and collect the rank sample in one pass over the weights.
pub fn analyze(matrix: Matrix<'_>, mode: RankMode) -> Result<Diagnostics> {
    let shape = matrix.shape();
    let [m, n] = mode.sample_shape(shape)?;
    let near = !matches!(matrix.weight.dtype, Dtype::E4M3 | Dtype::E5M2) || matrix.matched_scale();
    let mut rows = vec![Channel::default(); shape[0]];
    let mut columns = vec![Channel::default(); shape[1]];
    let mut counts = Counts::default();
    let mut sample = Vec::new();
    if !shape.contains(&1) {
        sample
            .try_reserve_exact(m * n)
            .context("rank sample too large")?;
    }
    for (i, row) in rows.iter_mut().enumerate() {
        for (j, (col, cell)) in columns.iter_mut().zip(matrix.cells(i)).enumerate() {
            counts.record(cell.raw, matrix.weight.dtype);
            row.record(cell, near);
            col.record(cell, near);
            if i < m && j < n && !shape.contains(&1) {
                sample.push(if cell.decoded.is_finite() {
                    f64::from(cell.decoded)
                } else {
                    0.0
                });
            }
        }
    }
    let corruption = counts.corruption(matrix);
    Ok(Diagnostics {
        rows: Audit::new(matrix, 1, &rows, &counts, &corruption, near),
        columns: Audit::new(matrix, 0, &columns, &counts, &corruption, near),
        corruption,
        rank: mode.compute(shape, sample)?,
    })
}
