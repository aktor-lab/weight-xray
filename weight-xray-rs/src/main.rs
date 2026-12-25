use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use memmap2::{Mmap, MmapOptions};
use serde::Serializer;
use serde::ser::SerializeMap;
use weight_xray_rs::{Dtype, Header, Matrix, RankMode, Tensor, analyze};

/// Inspect a local safetensors file. Keep the file unchanged while it is mapped.
#[derive(Parser)]
#[command(version)]
enum Command {
    /// Print the original header as JSON without reading payload bytes.
    Header { file: PathBuf },
    /// Report both axes, raw corruption and rank as JSON, keyed by tensor name.
    Scan {
        file: PathBuf,
        /// Inspect just this matrix. The default scans all supported matrices.
        #[arg(long)]
        tensor: Option<String>,
        /// Upper-left rank sample side limit. Both dead masks always cover the full matrix.
        #[arg(long, default_value_t = 512)]
        max_block: usize,
        /// Full dense SVD without sampling or sketching. Uses matrix-sized scratch.
        #[arg(long, conflicts_with = "max_block")]
        exact: bool,
        /// Write to a new file instead of stdout.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Stream one decoded matrix to stdout as row-major little-endian f32 bytes.
    Decode {
        file: PathBuf,
        #[arg(long)]
        tensor: String,
    },
}

struct Shard {
    file: File,
    size: u64,
    header: Header,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let header = Header::read(&mut file)?;
        Ok(Self { file, size, header })
    }

    fn map(&self, name: &str) -> Result<Option<Mmap>> {
        let range = self.header.byte_range(name, self.size)?;
        if range.is_empty() {
            return Ok(None);
        }
        let len = usize::try_from(range.end - range.start)?;
        ensure!(len <= isize::MAX as usize, "tensor too large to map");
        // SAFETY: map only checked file ranges, read-only. As documented for
        // this CLI, the input must remain immutable until the scan exits.
        let map = unsafe {
            MmapOptions::new()
                .offset(range.start)
                .len(len)
                .map(&self.file)
        }?;
        Ok(Some(map))
    }

    fn view<'a>(&'a self, name: &str, map: &'a Option<Mmap>) -> Result<Tensor<'a>> {
        let info = &self.header.tensors[name];
        Tensor::new(
            info.dtype.parse()?,
            &info.shape,
            map.as_deref().unwrap_or_default(),
        )
    }

    // Drop both mappings before moving on to the next weight.
    fn with_matrix<T>(&self, name: &str, f: impl FnOnce(Matrix<'_>) -> Result<T>) -> Result<T> {
        let map = self.map(name)?;
        let weight = self.view(name, &map)?;
        let scale_key = match weight.dtype() {
            Dtype::E4M3 | Dtype::E5M2 => self.header.scale_key(name),
            _ => None,
        };
        let scale_map = scale_key.map(|key| self.map(key)).transpose()?.flatten();
        let scale = scale_key
            .map(|key| self.view(key, &scale_map))
            .transpose()?;
        f(Matrix::new(weight, scale)?)
    }

    fn scan(&self, output: &mut dyn Write, tensor: Option<&str>, mode: RankMode) -> Result<()> {
        let mut writer = serde_json::Serializer::new(output);
        let mut report = writer.serialize_map(None)?;
        let mut record = |name: &str| -> Result<()> {
            let result = self
                .with_matrix(name, |matrix| analyze(matrix, mode))
                .with_context(|| format!("scanning {name}"))?;
            report.serialize_entry(name, &result)?;
            Ok(())
        };
        if let Some(key) = tensor {
            record(key)?;
        } else {
            for (name, info) in &self.header.tensors {
                if info.shape.len() == 2
                    && !info.shape.contains(&0)
                    && info.dtype.parse::<Dtype>().is_ok_and(Dtype::is_weight)
                    && !is_scale(name)
                {
                    record(name)?;
                }
            }
        }
        report.end()?;
        Ok(())
    }
}

fn is_scale(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "_scale",
        "_scale_inv",
        ".scale",
        ".scale_weight",
        ".qscale_weight",
        ".qscale",
        ".weight_scale_2",
    ]
    .iter()
    .any(|suffix| lower.ends_with(suffix))
}

fn main() -> Result<()> {
    let command = Command::parse();
    let path = match &command {
        Command::Header { file } | Command::Scan { file, .. } | Command::Decode { file, .. } => {
            file
        }
    };
    let shard = Shard::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut output: Box<dyn Write> = match &command {
        Command::Scan {
            json: Some(path), ..
        } => Box::new(BufWriter::new(File::create_new(path)?)),
        _ => Box::new(BufWriter::new(io::stdout().lock())),
    };
    match command {
        Command::Header { .. } => serde_json::to_writer(&mut output, &shard.header)?,
        Command::Scan {
            tensor,
            exact,
            max_block,
            ..
        } => {
            let mode = if exact {
                RankMode::Exact
            } else {
                RankMode::Capped(max_block)
            };
            shard.scan(&mut output, tensor.as_deref(), mode)?;
        }
        Command::Decode { tensor, .. } => {
            shard.with_matrix(&tensor, |matrix| {
                for i in 0..matrix.shape()[0] {
                    for x in matrix.row(i)? {
                        output.write_all(&x.to_le_bytes())?;
                    }
                }
                Ok(())
            })?;
            return Ok(output.flush()?);
        }
    }
    writeln!(output)?;
    Ok(output.flush()?)
}
