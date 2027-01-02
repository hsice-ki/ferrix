//! Model weights, mapped with no copy: safetensors (8-byte LE header length, JSON header, raw data) or a GGUF file in one or more parts (gguf.rs).
use crate::gguf::{self, Meta};
use memmap2::Mmap;
use std::{collections::BTreeMap, fs::File, path::{Path, PathBuf}};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype { Bf16, F16, F32, Q8_0, Q4K, Q5K, Q6K, Iq4Nl, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs }

impl Dtype {
    /// (values, bytes) of one block
    pub fn block(self) -> (usize, usize) {
        match self { Dtype::Bf16 | Dtype::F16 => (1, 2), Dtype::F32 => (1, 4), Dtype::Q8_0 => (32, 34), Dtype::Q4K => (256, 144), Dtype::Q5K => (256, 176), Dtype::Q6K => (256, 210), Dtype::Iq4Nl => (32, 18),
            Dtype::Iq2Xxs => (256, 66), Dtype::Iq2Xs => (256, 74), Dtype::Iq2S => (256, 82), Dtype::Iq3Xxs => (256, 98) }
    }
    pub fn bytes(self, values: usize) -> usize { values / self.block().0 * self.block().1 }
    /// ggml's number for the type, as GGUF files and the `unpack` kernel use it
    pub fn ggml(self) -> i32 {
        match self { Dtype::F32 => 0, Dtype::F16 => 1, Dtype::Q8_0 => 8, Dtype::Q4K => 12, Dtype::Q5K => 13, Dtype::Q6K => 14, Dtype::Iq2Xxs => 16, Dtype::Iq2Xs => 17, Dtype::Iq3Xxs => 18, Dtype::Iq4Nl => 20, Dtype::Iq2S => 22, Dtype::Bf16 => 30 }
    }
    pub fn from_ggml(ty: u32) -> Option<Self> {
        [Dtype::F32, Dtype::F16, Dtype::Q8_0, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::Iq4Nl, Dtype::Bf16, Dtype::Iq2Xxs, Dtype::Iq2Xs, Dtype::Iq2S, Dtype::Iq3Xxs].into_iter().find(|d| d.ggml() as u32 == ty)
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo { pub dtype: Dtype, pub shape: Vec<usize>, pub(crate) start: usize, pub(crate) end: usize, pub(crate) shard: usize }

impl TensorInfo {
    pub fn numel(&self) -> usize { self.shape.iter().product() }
}

/// The weights of a model: one mapped file per shard (`(mmap, data_start)`), and every tensor with the shard it lives in.
/// `meta` is the metadata of a GGUF file; a Hugging Face folder has none here.
/// `pictures`, in what the function of that name gives: heads of the picture part, and the token that stands where a picture is.
pub struct Weights { shards: Vec<(Mmap, usize)>, paths: Vec<PathBuf>, pub tensors: BTreeMap<String, TensorInfo>, pub meta: Option<Meta>, pub pictures: (usize, u32) }

type Err = Box<dyn std::error::Error>;

/// `--quantize q8_0`: the bf16 and fp16 matrices of a Hugging Face folder become Q8_0 as the model loads.
pub static QUANTIZE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A Q8_0 block of 32 values as llama.cpp makes it: d = the largest value / 127 as fp16, then x / d of each, rounded, as int8.
pub fn q8_block(x: &[f32; 32]) -> [u8; 34] {
    let d = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
    let per = if d == 0.0 { 0.0 } else { 1.0 / d };
    let mut out = [0; 34];
    out[..2].copy_from_slice(&f16_bits(d).to_le_bytes());
    for (o, v) in out[2..].iter_mut().zip(x) { *o = (v * per).round() as i8 as u8; }
    out
}

/// fp16 bits of `x`, rounded to nearest even; 65520 and more give infinity. The fp32 adder does the rounding: `base` is a power of two whose last bit is
/// the fp16 step at `x` (2^-24 below the smallest normal value, 2^-14).
pub fn f16_bits(x: f32) -> u16 {
    let (a, sign) = (x.abs(), (x.to_bits() >> 16) as u16 & 0x8000);
    if a.is_nan() { return sign | 0x7e00; }
    if a >= 65520.0 { return sign | 0x7c00; }
    let base = f32::from_bits((a.to_bits() & 0x7f80_0000).max(113 << 23) + (13 << 23));
    let r = (base + a).to_bits();
    let exp = ((r >> 13) as u16 & 0x7c00).wrapping_sub(0x7800) & 0x7c00;
    sign | (exp + (r & 0xfff) as u16)
}
/// The value of fp16 bits.
pub fn f16_value(u: u16) -> f64 {
    let (e, m) = ((u >> 10) & 31, (u & 1023) as f64);
    let v = match e { 0 => m * 2f64.powi(-24), 31 => if m == 0.0 { f64::INFINITY } else { f64::NAN }, _ => (1024.0 + m) * 2f64.powi(e as i32 - 25) };
    if u & 0x8000 != 0 { -v } else { v }
}

impl Weights {
    /// The model's weights: a GGUF file, or in a folder `model.safetensors` when it is there, else every shard named in `model.safetensors.index.json`.
    pub fn open(dir: &Path) -> Result<Self, Err> {
        if dir.is_file() {
            let (map, start, found, meta) = gguf::parse(dir, None)?;
            let mut all = Self { shards: vec![(map, start)], paths: vec![dir.to_path_buf()], tensors: found.into_iter().collect(), meta: None, pictures: (0, 0) };
            for path in gguf::other_parts(dir, &meta)? {
                let (map, start, found, own) = gguf::parse(&path, Some(&meta))?;
                if own.get("split.no").and_then(serde_json::Value::as_u64) != Some(all.shards.len() as u64) { return Err(format!("{}: not part {} of the model", path.display(), all.shards.len() + 1).into()); }
                for (name, info) in found {
                    if all.tensors.insert(name.clone(), TensorInfo { shard: all.shards.len(), ..info }).is_some() { return Err(format!("{name} is in two parts of the model").into()); }
                }
                all.shards.push((map, start));
                all.paths.push(path);
            }
            all.meta = Some(meta);
            return Ok(all);
        }
        let single = dir.join("model.safetensors");
        if single.exists() { return Self::open_files(&[single]); }
        let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
        let map = index["weight_map"].as_object().ok_or("model.safetensors.index.json: no weight_map")?;
        let mut files: Vec<String> = map.values().filter_map(|v| v.as_str().map(String::from)).collect();
        files.sort();
        files.dedup();
        Self::open_files(&files.iter().map(|f| dir.join(f)).collect::<Vec<_>>())
    }

    /// `open` for a load: with Q8_0 matrices if --quantize asks for them.
    pub fn open_to_load(dir: &Path) -> Result<Self, Err> {
        let mut all = Self::open(dir)?;
        if QUANTIZE.load(std::sync::atomic::Ordering::Relaxed) { all.quantize()?; }
        Ok(all)
    }

    /// Every bf16 or fp16 matrix of the text model becomes Q8_0, as in the model's Q8_0 GGUF file. They then lie in one map in RAM, beside the files;
    /// everything after this takes them as it takes the tensors of such a file.
    pub fn quantize(&mut self) -> Result<(), Err> {
        if self.meta.is_some() { return Err("--quantize takes a Hugging Face folder; a GGUF file has its type already".into()); }
        let mine: Vec<String> = self.tensors.iter().filter(|(n, t)| (n.starts_with("model.language_model.") || *n == "lm_head.weight")
            && matches!(t.dtype, Dtype::Bf16 | Dtype::F16) && t.shape.len() == 2 && t.shape[1] % 32 == 0).map(|(n, _)| n.clone()).collect();
        if mine.is_empty() { return Err("--quantize: the model has no bf16 or fp16 matrix".into()); }
        let mut map = memmap2::MmapMut::map_anon(mine.iter().map(|n| Dtype::Q8_0.bytes(self.tensors[n].numel())).sum())?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut at = 0;
        for name in &mine {
            let (t, src) = (&self.tensors[name], self.bytes(name).unwrap());
            let (dtype, end) = (t.dtype, at + Dtype::Q8_0.bytes(t.numel()));
            let per = (t.numel() / 32).div_ceil(threads).max(1);
            std::thread::scope(|s| for (src, out) in src.chunks(per * 64).zip(map[at..end].chunks_mut(per * 34)) {
                s.spawn(move || for (src, out) in src.chunks_exact(64).zip(out.chunks_exact_mut(34)) {
                    let x = std::array::from_fn(|i| {
                        let u = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
                        if dtype == Dtype::Bf16 { f32::from_bits(u32::from(u) << 16) } else { f16_value(u) as f32 }
                    });
                    out.copy_from_slice(&q8_block(&x));
                });
            });
            let t = self.tensors.get_mut(name).unwrap();
            (t.dtype, t.start, t.end, t.shard) = (Dtype::Q8_0, at, end, self.shards.len());
            at = end;
        }
        // no path: `paths` are the files, which the picture part is opened from again
        self.shards.push((map.make_read_only()?, 0));
        eprintln!("ferrix: {} matrices rounded to Q8_0; the output is not that of bf16", mine.len());
        Ok(())
    }

    fn open_files(paths: &[PathBuf]) -> Result<Self, Err> {
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        for path in paths {
            let (mmap, data_start, found) = Self::parse(path)?;
            let shard = shards.len();
            for (name, info) in found {
                if tensors.contains_key(&name) { return Err(format!("{name} is in two shards").into()); }
                tensors.insert(name, TensorInfo { shard, ..info });
            }
            shards.push((mmap, data_start));
        }
        Ok(Self { shards, paths: paths.to_vec(), tensors, meta: None, pictures: (0, 0) })
    }

    /// The weights of the model's picture part: in the same files, or for a GGUF model in the `mmproj*.gguf` next to it.
    pub fn pictures(&self) -> Result<Option<Self>, Err> {
        let folder = self.paths[0].parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let Some(own) = &self.meta else {
            if !self.tensors.contains_key("model.visual.pos_embed.weight") { return Ok(None); }
            let mut all = Self::open_files(&self.paths)?;
            let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(folder.join("config.json"))?)?;
            let n = |v: &serde_json::Value| v.as_u64().ok_or("config.json: vision_config.num_heads or image_token_id is missing");
            all.pictures = (n(&cfg["vision_config"]["num_heads"])? as usize, n(&cfg["image_token_id"])? as u32);
            return Ok(Some(all));
        };
        let name = |p: &PathBuf| p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
        let mut files: Vec<PathBuf> = std::fs::read_dir(folder)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| name(p).starts_with("mmproj") && name(p).ends_with(".gguf")).collect();
        // of several the one with the types of the model's own weights
        files.sort_by_key(|p| (["bf16", "f16"].iter().position(|t| name(p).contains(t)).unwrap_or(2), name(p)));
        let Some(file) = files.first() else { return Ok(None) };
        let (map, start, found, meta) = gguf::parse(file, None)?;
        let heads = meta.get("clip.vision.attention.head_count").and_then(serde_json::Value::as_u64).ok_or("no clip.vision.attention.head_count")? as usize;
        let pad = own.get("tokenizer.ggml.tokens").and_then(|t| t.as_array()?.iter().position(|t| t == "<|image_pad|>")).ok_or("the model has no token <|image_pad|>")? as u32;
        Ok(Some(Self { shards: vec![(map, start)], paths: vec![file.clone()], tensors: found.into_iter().collect(), meta: Some(meta), pictures: (heads, pad) }))
    }

    /// One safetensors file: its map, the start of its data, and its tensors (the caller sets the shard index).
    fn parse(path: &Path) -> Result<(Mmap, usize, Vec<(String, TensorInfo)>), Err> {
        let mmap = unsafe { Mmap::map(&File::open(path)?)? };
        if mmap.len() < 8 { return Err("file shorter than header length field".into()); }
        let hlen = u64::from_le_bytes(mmap[..8].try_into()?) as usize;
        let data_start = 8usize.checked_add(hlen).filter(|&e| e <= mmap.len()).ok_or("header length exceeds file")?;
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])?;
        let mut found = Vec::new();
        for (name, v) in header.as_object().ok_or("header not an object")? {
            if name == "__metadata__" { continue; }
            let dtype = match v["dtype"].as_str() {
                Some("BF16") => Dtype::Bf16, Some("F16") => Dtype::F16, Some("F32") => Dtype::F32,
                other => return Err(format!("{name}: unsupported dtype {other:?}").into()),
            };
            let shape: Vec<usize> = v["shape"].as_array().ok_or("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().ok_or("data_offsets")?;
            let (start, end) = (off[0].as_u64().ok_or("offset")? as usize, off[1].as_u64().ok_or("offset")? as usize);
            let info = TensorInfo { dtype, shape, start, end, shard: 0 };
            if end < start || data_start + end > mmap.len() || dtype.bytes(info.numel()) != end - start {
                return Err(format!("{name}: offsets/shape inconsistent").into());
            }
            found.push((name.clone(), info));
        }
        Ok((mmap, data_start, found))
    }

    /// `--embeds`: the one tensor of a safetensors file, of shape (tokens, hidden) or (1, tokens, hidden), as fp32.
    pub fn rows(path: &Path, hidden: usize) -> Result<Vec<f32>, Err> {
        let (map, data, tensors) = Self::parse(path)?;
        let [(name, t)] = &tensors[..] else { return Err(format!("{}: {} tensors, one was expected", path.display(), tensors.len()).into()) };
        let shape = match t.shape[..] { [1, n, h] | [n, h] => Some((n, h)), _ => None };
        if !shape.is_some_and(|(n, h)| n >= 2 && h == hidden) { return Err(format!("{name}: shape {:?}; this model takes (tokens, {hidden}), 2 tokens or more", t.shape).into()); }
        let b = &map[data + t.start..data + t.end];
        let all: Vec<f32> = match t.dtype {
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::Bf16 => b.chunks_exact(2).map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16)).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| f16_value(u16::from_le_bytes([c[0], c[1]])) as f32).collect(),
            other => return Err(format!("{name}: {other:?} rows, F32, F16 or BF16 are taken").into()),
        };
        if all.iter().any(|x| !x.is_finite()) { return Err(format!("{name}: a value is not a number").into()); }
        Ok(all)
    }

    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.tensors.get(name)?;
        let (mmap, data_start) = &self.shards[t.shard];
        Some(&mmap[data_start + t.start..data_start + t.end])
    }

    /// Has the system read the files while the card is set up, on a thread of its own: a load from a cold disk then takes as long as one from RAM.
    /// Nothing is copied, so where the files are in RAM already it costs nothing.
    /// shortcut: Linux only, and for files that fit in RAM; with experts, whose files may not, this is not called.
    pub fn read_ahead(&self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" { fn posix_fadvise(file: i32, at: i64, bytes: i64, advice: i32) -> i32; }
            // one call reads no further than the read-ahead window of the disk, so it takes one for every piece
            const PIECE: usize = 128 << 10;
            let paths = self.paths.clone();
            std::thread::spawn(move || {
                for path in paths {
                    let Ok(file) = File::open(path) else { return };
                    let len = file.metadata().map_or(0, |m| m.len());
                    // SAFETY: advice about an open file, which changes nothing that the program sees
                    for at in (0..len).step_by(PIECE) { unsafe { posix_fadvise(file.as_raw_fd(), at as i64, PIECE as i64, 3) }; }
                }
            });
        }
    }

    /// `part`, a piece of `bytes`, is copied: the system need not keep its pages of the file. Where RAM does not hold both, Linux keeps those that were read last
    /// and moves the copy to the swap space. Reading `part` again stays right, only slower.
    pub fn let_go(&self, part: &[u8]) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            unsafe extern "C" {
                fn madvise(at: *mut u8, bytes: usize, advice: i32) -> i32;
                fn posix_fadvise(file: i32, at: i64, bytes: i64, advice: i32) -> i32;
            }
            const PAGE: usize = 4096;
            let start = part.as_ptr() as usize;
            let Some((map, path)) = self.shards.iter().map(|s| &s.0).zip(&self.paths).find(|(m, _)| m.as_ptr_range().contains(&part.as_ptr())) else { return };
            let at = start - map.as_ptr() as usize;
            let (from, to) = (at.next_multiple_of(PAGE), (at + part.len()) / PAGE * PAGE);
            let Ok(file) = File::open(path) else { return };
            // SAFETY: whole pages of a mapping that is only read: a later read gets them from the file again
            if from < to { unsafe { madvise(map.as_ptr().add(from) as *mut u8, to - from, 4); posix_fadvise(file.as_raw_fd(), from as i64, (to - from) as i64, 4); } }
        }
        let _ = part;
    }

    /// The file that holds a tensor, and where in it the tensor begins.
    pub fn place(&self, name: &str) -> Option<(&Path, u64)> {
        let t = self.tensors.get(name)?;
        Some((self.paths.get(t.shard)?, (self.shards[t.shard].1 + t.start) as u64))
    }
}
