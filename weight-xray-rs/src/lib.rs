//! CPU diagnostics on borrowed, little-endian safetensors data.

mod decode;
mod diagnostics;
mod header;
mod normal;
mod rank;

pub use decode::{Dtype, Matrix, Tensor, ue8m0};
pub use diagnostics::{Audit, Corruption, Diagnostics, NearStats, ScaleStats, analyze};
pub use header::{Header, TensorInfo};
pub use rank::{Rank, RankMode};
