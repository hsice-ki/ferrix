//! Minimal GGUF v3 reader for Qwen3.5 and Qwen4: header, metadata and tensor table; the data stays in the map. Tensors get their Hugging Face names and shapes.
use crate::weights::{Dtype, TensorInfo};
use memmap2::Mmap;
use serde_json::Value;
use std::{collections::HashMap, fs::File, path::{Path, PathBuf}};

type Err = Box<dyn std::error::Error>;
pub type Meta = HashMap<String, Value>;

/// (Hugging Face name, GGUF name) of the tensors in a layer, without `layers.N.` and `blk.N.`.
const LAYER_NAMES: &[(&str, &str)] = &[
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "post_attention_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"),
    ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    // all experts of the layer in one tensor [experts, rows, columns]
    ("mlp.experts.gate_proj.weight", "ffn_gate_exps.weight"),
    ("mlp.experts.up_proj.weight", "ffn_up_exps.weight"),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
    ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
    ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
    ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
    ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
    ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
    ("linear_attn.A_log", "ssm_a"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("linear_attn.norm.weight", "ssm_norm.weight"),
    ("linear_attn.out_proj.weight", "ssm_out.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    // Qwen4 (qwen4.rs). `down_inject` is Hugging Face's input_mix_weight_down with the rows of block_inject_weight behind it
    ("attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight"),
    ("attn_hyper_connection.down_inject.weight", "hc_attn_down_inject.weight"),
    ("attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight"),
    ("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight"),
    ("mlp_hyper_connection.down_inject.weight", "hc_ffn_down_inject.weight"),
    ("mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight"),
    ("self_attn.indexer.q_proj.weight", "indexer.q_proj.weight"),
    ("self_attn.indexer.k_proj.weight", "indexer.k_proj.weight"),
    ("self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"),
    ("self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"),
    ("ple.key_proj.weight", "ple_key.weight"),
    ("ple.value_proj.weight", "ple_value.weight"),
    ("ple.norm_key.weight", "ple_norm_key.weight"),
    ("ple.norm_query.weight", "ple_norm_query.weight"),
    ("ple.norm_conv.weight", "ple_norm_conv.weight"),
    ("ple.conv1d.weight", "ple_conv1d.weight"),
    // of the layer that guesses (draft.rs); the last three are Qwen4's
    ("nextn.eh_proj.weight", "nextn.eh_proj.weight"),
    ("nextn.enorm.weight", "nextn.enorm.weight"),
    ("nextn.hnorm.weight", "nextn.hnorm.weight"),
    ("nextn.shared_head_norm.weight", "nextn.shared_head_norm.weight"),
    ("nextn.hc_head_norm.weight", "nextn.hc_head_norm.weight"),
    ("nextn.hc_head_down.weight", "nextn.hc_head_down.weight"),
    ("nextn.hc_head_up.weight", "nextn.hc_head_up.weight"),
];
/// Tensors of the file that are two of Hugging Face's, one behind the other: GGUF name, first and second.
const PAIRS: &[(&str, &str, &str)] = &[
    ("attn_qkv_gate.weight", "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"),
    ("ssm_beta_alpha.weight", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"),
];

fn hf_name(gguf: &str) -> Option<String> {
    let rest = match gguf {
        "output.weight" => return Some("lm_head.weight".into()),
        "token_embd.weight" => "embed_tokens.weight".into(),
        "output_norm.weight" => "norm.weight".into(),
        "output_hc_norm.weight" => "hyper_connection_mixer.hc_norm.weight".into(),
        "output_hc_down.weight" => "hyper_connection_mixer.input_mix_weight_down.weight".into(),
        "output_hc_up.weight" => "hyper_connection_mixer.input_mix_weight_up.weight".into(),
        "per_layer_token_embd.weight" => "ngram_embedding.weight".into(),
        _ => {
            let (layer, name) = gguf.strip_prefix("blk.")?.split_once('.')?;
            format!("layers.{layer}.{}", LAYER_NAMES.iter().find(|(_, g)| *g == name)?.0)
        }
    };
    Some(format!("model.language_model.{rest}"))
}

/// The same for the picture part, which has a file of its own (`mmproj*.gguf`).
fn picture_name(gguf: &str) -> Option<String> {
    let rest = match gguf {
        "v.position_embd.weight" => "pos_embed.weight".into(),
        // of the first and of the second frame
        "v.patch_embd.weight" | "v.patch_embd.weight.1" | "v.patch_embd.bias" => gguf.replace("v.patch_embd", "patch_embed.proj"),
        _ => {
            let (name, kind) = gguf.rsplit_once('.').filter(|n| ["weight", "bias"].contains(&n.1))?;
            let part = |n: &str| Some(match n { "attn_qkv" => "attn.qkv", "attn_out" => "attn.proj", "ffn_up" => "mlp.linear_fc1", "ffn_down" => "mlp.linear_fc2", "ln1" => "norm1", "ln2" => "norm2", _ => return None });
            match name {
                "v.post_ln" => format!("merger.norm.{kind}"),
                "mm.0" => format!("merger.linear_fc1.{kind}"),
                "mm.2" => format!("merger.linear_fc2.{kind}"),
                _ => { let (i, n) = name.strip_prefix("v.blk.")?.split_once('.')?; format!("blocks.{i}.{}.{kind}", part(n)?) }
            }
        }
    };
    Some(format!("model.visual.{rest}"))
}

/// The value the Hugging Face model has where the GGUF converter stored `x`: norm weights + 1 (not the DeltaNet norm), and -exp(A_log).
pub fn hf_value(name: &str, x: f32) -> f32 {
    if name.ends_with(".A_log") { (-x).ln() }
    else if (name.ends_with("norm.weight") && !name.ends_with("linear_attn.norm.weight")) || name.contains(".ple.norm_") { x - 1.0 }
    else { x }
}

struct Cursor<'a> { b: &'a [u8], at: usize }

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Err> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("GGUF: the file ends inside its header")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, Err> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64, Err> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn string(&mut self) -> Result<String, Err> {
        let n = self.u64()? as usize;
        Ok(std::str::from_utf8(self.take(n)?)?.to_string())
    }
    fn value(&mut self, ty: u32) -> Result<Value, Err> {
        Ok(match ty {
            0 => self.take(1)?[0].into(),
            1 => (self.take(1)?[0] as i8).into(),
            2 => u16::from_le_bytes(self.take(2)?.try_into()?).into(),
            3 => i16::from_le_bytes(self.take(2)?.try_into()?).into(),
            4 => self.u32()?.into(),
            5 => (self.u32()? as i32).into(),
            6 => f32::from_bits(self.u32()?).into(),
            7 => (self.take(1)?[0] != 0).into(),
            8 => self.string()?.into(),
            9 => {
                let (of, n) = (self.u32()?, self.u64()?);
                if of == 9 { return Err("GGUF: an array of arrays".into()); }
                (0..n).map(|_| self.value(of)).collect::<Result<Vec<_>, _>>()?.into()
            }
            10 => self.u64()?.into(),
            11 => (self.u64()? as i64).into(),
            12 => f64::from_bits(self.u64()?).into(),
            _ => return Err(format!("GGUF: unknown metadata type {ty}").into()),
        })
    }
}

/// The files with the other parts of a model whose first part is `first` (`split.count` in its metadata).
pub fn other_parts(first: &Path, meta: &Meta) -> Result<Vec<PathBuf>, Err> {
    let count = meta.get("split.count").and_then(Value::as_u64).unwrap_or(1);
    if count <= 1 { return Ok(Vec::new()); }
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let stem = name.strip_suffix(&format!("-00001-of-{count:05}.gguf")).ok_or_else(|| format!("{name}: a model in {count} files is opened by its first one, *-00001-of-{count:05}.gguf"))?;
    Ok((2..=count).map(|i| first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"))).collect())
}

/// Layers of the model without the ones that only guess (`nextn_predict_layers`, behind the others).
pub fn layers(m: &Meta) -> Option<u64> {
    let arch = m.get("general.architecture")?.as_str()?;
    let of = |k: &str| m.get(&format!("{arch}.{k}")).and_then(Value::as_u64);
    of("block_count")?.checked_sub(of("nextn_predict_layers").unwrap_or(0))
}

/// The map of the file, the start of its data, its tensors, and its metadata. `first`: the metadata of the model's first file, when this is another part.
pub fn parse(path: &Path, first: Option<&Meta>) -> Result<(Mmap, usize, Vec<(String, TensorInfo)>, Meta), Err> {
    let map = unsafe { Mmap::map(&File::open(path)?)? };
    let mut c = Cursor { b: &map, at: 0 };
    if c.take(4)? != b"GGUF" { return Err(format!("{}: not a GGUF file", path.display()).into()); }
    let version = c.u32()?;
    if version != 3 { return Err(format!("GGUF version {version}: only version 3 is supported").into()); }
    let (tensors, keys) = (c.u64()?, c.u64()?);
    let mut meta = Meta::new();
    for _ in 0..keys {
        let (key, ty) = (c.string()?, c.u32()?);
        meta.insert(key, c.value(ty)?);
    }
    let mut table = Vec::new();
    let model = first.unwrap_or(&meta);
    let layers = layers(model).unwrap_or(u64::MAX);
    for _ in 0..tensors {
        let name = c.string()?;
        let dims = (0..c.u32()?).map(|_| Ok(c.u64()? as usize)).collect::<Result<Vec<_>, Err>>()?;
        let (ty, offset) = (c.u32()?, c.u64()? as usize);
        let layer = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).and_then(|(l, rest)| Some((l.parse::<u64>().ok()?, rest)));
        // what this engine does not know of a layer that guesses is no reason to refuse the model
        if layer.is_some_and(|l| l.0 >= layers) && (hf_name(&name).is_none() || Dtype::from_ggml(ty).is_none()) { continue; }
        let pair = layer.and_then(|(l, rest)| PAIRS.iter().find(|p| p.0 == rest).map(|p| [p.1, p.2].map(|n| format!("model.language_model.layers.{l}.{n}"))));
        let hf = match pair { Some(p) => p.to_vec(), None => vec![hf_name(&name).or_else(|| picture_name(&name)).or_else(|| name.starts_with("direction.").then(|| name.clone())).ok_or_else(|| format!("GGUF: tensor {name} is not part of the supported Qwen3.5 and Qwen4 layouts"))?] };
        let dtype = Dtype::from_ggml(ty).ok_or_else(|| format!("GGUF: {name} has the unsupported ggml type {ty}"))?;
        table.push((name, hf, dims, dtype, offset));
    }
    let align = meta.get("general.alignment").map_or(Some(32), Value::as_u64).filter(|a| a.is_power_of_two()).ok_or("GGUF: general.alignment")? as usize;
    let start = c.at.next_multiple_of(align);
    let mut found = Vec::new();
    for (name, hf, mut dims, dtype, offset) in table {
        let numel = dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        // a row is a whole number of blocks, so rows can be cut out and stacked
        let whole = dims.first().is_some_and(|d| d % dtype.block().0 == 0);
        let end = numel.filter(|_| whole).and_then(|n| offset.checked_add(dtype.bytes(n))).filter(|e| start.checked_add(*e).is_some_and(|e| e <= map.len()));
        let end = end.ok_or_else(|| format!("GGUF: {name}: shape {dims:?} and offset {offset} do not fit the file"))?;
        dims.reverse(); // GGUF lists the row length first
        if let [a, b] = &hf[..] {
            // z has a row per inner value; a and b have the same size
            let &[rows, k] = &dims[..] else { return Err(format!("GGUF: {name}: not a matrix").into()) };
            let inner = meta.iter().find(|(k, _)| k.ends_with(".ssm.inner_size")).and_then(|(_, v)| v.as_u64()).ok_or("GGUF: missing ssm.inner_size")? as usize;
            let cut = if name.ends_with("ssm_beta_alpha.weight") { rows / 2 } else { rows.checked_sub(inner).ok_or_else(|| format!("GGUF: {name} has {rows} rows"))? };
            let mid = offset + dtype.bytes(cut * k);
            found.push((a.clone(), TensorInfo { dtype, shape: vec![cut, k], start: offset, end: mid, shard: 0 }));
            found.push((b.clone(), TensorInfo { dtype, shape: vec![rows - cut, k], start: mid, end, shard: 0 }));
            continue;
        }
        found.push((hf[0].clone(), TensorInfo { dtype, shape: dims, start: offset, end, shard: 0 }));
    }
    Ok((map, start, found, meta))
}

/// The matrix `b` of Q5_K blocks, or of Q4_K ones, with Q8_0 weights: for a layer that only drafts, where the kernels take no other type. What it loses here costs
/// a few guesses.
pub fn to_q8(b: &[u8], five: bool) -> Vec<u8> {
    let size = if five { 176 } else { 144 };
    let mut out = Vec::with_capacity(b.len() / size * 8 * 34);
    for b in b.chunks_exact(size) {
        let half = |i: usize| crate::weights::f16_value(u16::from_le_bytes([b[i], b[i + 1]])) as f32;
        let (d, dmin, s, high, low) = (half(0), half(2), &b[4..16], &b[16..size - 128], &b[size - 128..]);
        for part in 0..8 {
            let six = |at: usize, up: u32| if part < 4 { s[at + part] & 63 } else { (s[4 + part] >> up & 15) | (s[at + part - 4] >> 6 << 4) };
            let (scale, min) = (d * f32::from(six(0, 0)), dmin * f32::from(six(4, 4)));
            let v: [f32; 32] = std::array::from_fn(|i| {
                let q = (low[part / 2 * 32 + i] >> (part % 2 * 4) & 15) | if five { (high[i] >> part & 1) << 4 } else { 0 };
                scale * f32::from(q) - min
            });
            let unit = v.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
            out.extend(crate::weights::f16_bits(unit).to_le_bytes());
            out.extend(v.iter().map(|x| if unit > 0.0 { (x / unit).round() as i8 as u8 } else { 0 }));
        }
    }
    out
}
