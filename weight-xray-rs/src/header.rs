use std::collections::BTreeMap;
use std::fmt;
use std::io::{BufReader, Read};
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

const MAX_HEADER: u64 = 256 * 1024 * 1024;

#[derive(Debug, Deserialize, Serialize)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

#[derive(Debug, Default, Serialize)]
pub struct Header {
    #[serde(skip)]
    pub data_start: u64,
    #[serde(rename = "__metadata__", skip_serializing_if = "Option::is_none")]
    pub metadata: Option<BTreeMap<String, String>>,
    #[serde(flatten)]
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl Header {
    /// Consume exactly the length prefix and the declared JSON header. A short
    /// read in trailing padding is still a truncated header.
    pub fn read(mut reader: impl Read) -> Result<Self> {
        let mut prefix = [0; 8];
        reader
            .read_exact(&mut prefix)
            .context("missing header length")?;
        let size = u64::from_le_bytes(prefix);
        ensure!(size <= MAX_HEADER, "header too large ({size} bytes)");
        // Put the limit *inside* the buffer so read-ahead cannot touch weights.
        let mut input = BufReader::new(reader.take(size));
        let mut header: Self = serde_json::from_reader(&mut input).context("invalid header")?;
        ensure!(input.get_ref().limit() == 0, "truncated header");
        header.data_start = 8 + size;
        Ok(header)
    }

    /// Convert payload offsets to an absolute, file-bounded range.
    pub fn byte_range(&self, name: &str, file_size: u64) -> Result<Range<u64>> {
        let info = self.tensors.get(name).context("unknown tensor")?;
        let [start, end] = info.data_offsets;
        ensure!(start <= end, "reversed offsets for {name}");
        let limit = self
            .data_start
            .checked_add(end)
            .context("offset overflow")?;
        ensure!(limit <= file_size, "truncated payload for {name}");
        Ok(self.data_start + start..limit)
    }

    /// Same sibling preference as weight_xray.arch.find_scale_key.
    pub fn scale_key(&self, name: &str) -> Option<&str> {
        let lookup = |stem: &str, suffix: &str| {
            self.tensors
                .get_key_value(&format!("{stem}{suffix}"))
                .map(|(key, _)| key.as_str())
        };
        for ending in [".weight", ".weight_packed", ".qweight"] {
            if let Some(stem) = name.strip_suffix(ending) {
                for suffix in [
                    ".weight_scale",
                    ".weight_scale_inv",
                    ".qscale_weight",
                    ".scale_weight",
                    ".qscale",
                    ".scale",
                ] {
                    if let Some(key) = lookup(stem, suffix) {
                        return Some(key);
                    }
                }
            }
        }
        ["_scale", "_scale_inv", ".weight_scale", ".scale"]
            .into_iter()
            .find_map(|suffix| lookup(name, suffix))
    }
}

// Parse each entry once, rejecting duplicate names instead of silently
// replacing an earlier tensor. Metadata has a different value type.
impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Entries;
        impl<'de> Visitor<'de> for Entries {
            type Value = Header;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors header object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Header, A::Error> {
                let mut header = Header::default();
                while let Some(key) = map.next_key::<String>()? {
                    if key == "__metadata__" {
                        if header.metadata.is_some() {
                            return Err(A::Error::duplicate_field("__metadata__"));
                        }
                        header.metadata = Some(map.next_value()?);
                    } else if header.tensors.insert(key, map.next_value()?).is_some() {
                        return Err(A::Error::custom("duplicate tensor name"));
                    }
                }
                Ok(header)
            }
        }
        deserializer.deserialize_map(Entries)
    }
}
