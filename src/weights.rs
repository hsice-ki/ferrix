//! Minimal safetensors reader: 8-byte LE header length, JSON header, raw data. mmap, zero copy.
use memmap2::Mmap;
use std::{collections::BTreeMap, fs::File, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype { Bf16, F16, F32 }

impl Dtype {
    pub fn size(self) -> usize { match self { Dtype::Bf16 | Dtype::F16 => 2, Dtype::F32 => 4 } }
}

#[derive(Debug, Clone)]
pub struct TensorInfo { pub dtype: Dtype, pub shape: Vec<usize>, start: usize, end: usize }

impl TensorInfo {
    pub fn numel(&self) -> usize { self.shape.iter().product() }
}

pub struct Safetensors { mmap: Mmap, data_start: usize, pub tensors: BTreeMap<String, TensorInfo> }

type Err = Box<dyn std::error::Error>;

impl Safetensors {
    pub fn open(path: &Path) -> Result<Self, Err> {
        let mmap = unsafe { Mmap::map(&File::open(path)?)? };
        if mmap.len() < 8 { return Err("file shorter than header length field".into()); }
        let hlen = u64::from_le_bytes(mmap[..8].try_into()?) as usize;
        let data_start = 8usize.checked_add(hlen).filter(|&e| e <= mmap.len()).ok_or("header length exceeds file")?;
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])?;
        let mut tensors = BTreeMap::new();
        for (name, v) in header.as_object().ok_or("header not an object")? {
            if name == "__metadata__" { continue; }
            let dtype = match v["dtype"].as_str() {
                Some("BF16") => Dtype::Bf16, Some("F16") => Dtype::F16, Some("F32") => Dtype::F32,
                other => return Err(format!("{name}: unsupported dtype {other:?}").into()),
            };
            let shape: Vec<usize> = v["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().ok_or("data_offsets")?;
            let (start, end) = (off[0].as_u64().ok_or("offset")? as usize, off[1].as_u64().ok_or("offset")? as usize);
            let info = TensorInfo { dtype, shape, start, end };
            if end < start || data_start + end > mmap.len() || info.numel() * dtype.size() != end - start {
                return Err(format!("{name}: offsets/shape inconsistent").into());
            }
            tensors.insert(name.clone(), info);
        }
        Ok(Self { mmap, data_start, tensors })
    }

    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensors.get(name)?;
        Some(&self.mmap[self.data_start + t.start..self.data_start + t.end])
    }
}
