use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    #[serde(rename = "F8_E4M3")]
    E4M3,
    #[serde(rename = "F8_E5M2")]
    E5M2,
    #[serde(rename = "F8_E8M0")]
    E8M0,
    U8,
    I8,
}

impl FromStr for Dtype {
    type Err = anyhow::Error;
    fn from_str(name: &str) -> Result<Self> {
        Ok(match name {
            "F32" => Self::F32,
            "F16" | "FP16" => Self::F16,
            "BF16" => Self::BF16,
            "F8_E4M3" => Self::E4M3,
            "F8_E5M2" => Self::E5M2,
            "F8_E8M0" => Self::E8M0,
            "U8" => Self::U8,
            "I8" => Self::I8,
            _ => bail!("unsupported dtype {name}"),
        })
    }
}

impl Dtype {
    pub fn is_weight(self) -> bool {
        !matches!(self, Self::U8 | Self::I8 | Self::E8M0)
    }

    pub fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 | Self::F16 => 2,
            _ => 1,
        }
    }
}

/// UE8M0 has no sign or zero. Check the NaN sentinel before constructing
/// exponent bits. The smallest value needs a subnormal f32 representation.
pub const fn ue8m0(code: u8) -> f32 {
    match code {
        0xff => f32::NAN,
        0 => f32::from_bits(1 << 22),
        _ => f32::from_bits((code as u32) << 23),
    }
}

const fn fp8_table(e5m2: bool) -> [f32; 256] {
    let mut values = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        let mag = (i & 127) as u32;
        values[i] = if e5m2 {
            // E5M2 has the same exponent and bias as IEEE binary16.
            f16::from_bits((i as u16) << 8).to_f32_const()
        } else if mag == 127 {
            f32::NAN
        } else {
            // E4M3FN reserves only the last mantissa at exponent 15.
            let val = if mag < 8 {
                mag as f32 / 512.0
            } else {
                f32::from_bits(((120 + (mag >> 3)) << 23) | ((mag & 7) << 20))
            };
            if i >= 128 { -val } else { val }
        };
        i += 1;
    }
    values
}

static E4M3: [f32; 256] = fp8_table(false);
static E5M2: [f32; 256] = fp8_table(true);

/// A checked view. U8 and I8 are interpreted as unsigned exponent scales.
#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    pub(crate) dtype: Dtype,
    pub(crate) shape: &'a [usize],
    bytes: &'a [u8],
}

impl<'a> Tensor<'a> {
    pub fn new(dtype: Dtype, shape: &'a [usize], bytes: &'a [u8]) -> Result<Self> {
        let expected = shape
            .iter()
            .try_fold(dtype.width(), |size, &dim| size.checked_mul(dim))
            .context("tensor size overflow")?;
        ensure!(
            bytes.len() == expected,
            "expected {expected} bytes, got {}",
            bytes.len()
        );
        Ok(Self {
            dtype,
            shape,
            bytes,
        })
    }

    pub fn dtype(self) -> Dtype {
        self.dtype
    }

    pub fn shape(self) -> &'a [usize] {
        self.shape
    }

    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    pub fn values(self) -> impl ExactSizeIterator<Item = f32> + 'a {
        (0..self.bytes.len() / self.dtype.width()).map(move |i| self.at(i))
    }

    #[inline]
    fn at(self, i: usize) -> f32 {
        let b = self.bytes;
        match self.dtype {
            Dtype::F32 => f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()),
            Dtype::BF16 => f32::from_le_bytes([0, 0, b[2 * i], b[2 * i + 1]]),
            Dtype::F16 => f16::from_le_bytes([b[2 * i], b[2 * i + 1]]).to_f32(),
            Dtype::E4M3 => E4M3[b[i] as usize],
            Dtype::E5M2 => E5M2[b[i] as usize],
            Dtype::U8 | Dtype::I8 | Dtype::E8M0 => ue8m0(b[i]),
        }
    }

    pub(crate) fn zero_scale(self, value: f32) -> bool {
        // The audit flags the minimum exponent even though dequantization
        // multiplies by its nonzero value.
        if self.dtype.is_weight() {
            value == 0.0
        } else {
            value == ue8m0(0)
        }
    }
}

// Solve ceil(target / block) == scales. Match formats.infer_scale_block_size,
// including its preference for padded hardware blocks over an odd divisor.
fn block_size(target: usize, scales: usize) -> Option<usize> {
    if scales == 0 || scales > target {
        return None;
    }
    if scales == 1 {
        return Some(target);
    }
    let low = target.div_ceil(scales);
    let high = (target - 1) / (scales - 1);
    if low > high {
        return None;
    }
    if target.is_multiple_of(scales) {
        if low.is_power_of_two() {
            return Some(low);
        }
        return [16, 32, 64, 128, 256]
            .into_iter()
            .find(|&n| n >= low && n <= high)
            .or(Some(low));
    }
    low.checked_next_power_of_two()
        .filter(|n| *n <= high)
        .or(Some(low))
}

#[derive(Clone, Copy, Debug)]
struct Blocks {
    height: usize,
    width: usize,
    stride: usize,
}

impl Blocks {
    fn new([m, n]: [usize; 2], shape: &[usize]) -> Option<Self> {
        let (rows, cols) = match shape {
            dims if dims.iter().all(|&d| d == 1) => (1, 1),
            &[r, c] => (r, c),
            &[r] if r == m => (m, 1),
            &[c] if c == n => (1, n),
            _ => return None,
        };
        Some(Self {
            height: block_size(m, rows)?,
            width: block_size(n, cols)?,
            stride: cols,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Matrix<'a> {
    pub(crate) weight: Tensor<'a>,
    pub(crate) scale: Option<Tensor<'a>>,
    shape: [usize; 2],
    blocks: Option<Blocks>,
}

#[derive(Clone, Copy)]
pub(crate) struct Cell {
    pub raw: f32,
    pub decoded: f32,
    pub zero_scale: bool,
}

impl<'a> Matrix<'a> {
    /// An incompatible scale shape falls back to raw FP8, with
    /// matched_shape=false in the audit. Dense weights ignore scales.
    pub fn new(weight: Tensor<'a>, scale: Option<Tensor<'a>>) -> Result<Self> {
        let shape: [usize; 2] = weight.shape.try_into().context("expected a 2D matrix")?;
        ensure!(!shape.contains(&0), "empty weight matrix");
        ensure!(weight.dtype.is_weight(), "expected a floating point weight");
        let scale = scale.filter(|_| matches!(weight.dtype, Dtype::E4M3 | Dtype::E5M2));
        let blocks = scale.and_then(|s| Blocks::new(shape, s.shape));
        Ok(Self {
            weight,
            scale,
            shape,
            blocks,
        })
    }

    pub fn shape(self) -> [usize; 2] {
        self.shape
    }

    pub fn matched_scale(self) -> bool {
        self.blocks.is_some()
    }

    /// Decode one row lazily, without expanding scales or allocating a row.
    pub fn row(self, row: usize) -> Result<impl ExactSizeIterator<Item = f32> + 'a> {
        ensure!(row < self.shape[0], "row out of bounds");
        Ok(self.cells(row).map(|cell| cell.decoded))
    }

    pub(crate) fn cells(self, row: usize) -> impl ExactSizeIterator<Item = Cell> + 'a {
        let cols = self.shape[1];
        let offset = row * cols;
        let scales = self
            .scale
            .zip(self.blocks)
            .map(|(s, b)| (s, row / b.height * b.stride, b.width));
        (0..cols).map(move |col| {
            let raw = self.weight.at(offset + col);
            if let Some((s, start, width)) = scales {
                let factor = s.at(start + col / width);
                Cell {
                    raw,
                    decoded: raw * factor,
                    zero_scale: s.zero_scale(factor),
                }
            } else {
                Cell {
                    raw,
                    decoded: raw,
                    zero_scale: false,
                }
            }
        })
    }
}
