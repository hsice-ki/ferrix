//! `--control-vector`: one fixed direction per layer, added to the residual of every token behind the layer's MLP. The file is the GGUF that
//! llama.cpp and the tools around it use (`general.architecture = controlvector`, tensors `direction.N`), and as there `direction.N` goes
//! behind layer N, counted from 0, and nothing behind layer 0. The kernels of a run without one are not touched.
use super::*;

/// `FILE[:SCALE]`: the file and what to multiply it by, 1 without a number.
pub fn spec(s: &str) -> (&str, f32) {
    match s.rsplit_once(':').and_then(|(path, scale)| Some((path, scale.parse::<f32>().ok().filter(|x| x.is_finite())?))) {
        Some(split) => split,
        None => (s, 1.0),
    }
}

/// The layer that the tensor `name` steers, if it is a direction of a model with `layers` layers.
pub fn layer_of_direction(name: &str, dtype: Dtype, shape: &[usize], layers: usize, hidden: usize) -> Result<usize, String> {
    let n = name.strip_prefix("direction.").and_then(|n| n.parse::<usize>().ok()).filter(|&n| n > 0 && n <= layers)
        .ok_or_else(|| format!("{name}: a control vector has direction.1 to direction.{layers} for this model"))?;
    if dtype != Dtype::F32 || shape != [hidden] { return Err(format!("{name}: {dtype:?} of shape {shape:?}; this model takes F32 of {hidden} values")); }
    Ok(n)
}

impl Engine {
    /// Steer every layer of what is read and written from here on by the directions of `path`, times `scale`.
    pub fn steer(&mut self, path: &std::path::Path, scale: f32) -> R {
        // shortcut: one card, and not Qwen4, whose layers end in another way
        if self.core.q4.is_some() || self.next.is_some() || self.decoder.is_some() { return Err("--control-vector: not for Qwen4, and not on two cards".into()); }
        let (map, start, found, meta) = crate::gguf::parse(path, None)?;
        if meta.get("general.architecture").and_then(|v| v.as_str()) != Some("controlvector") { return Err(format!("{}: not a control vector", path.display()).into()); }
        let (layers, hidden) = (self.core.cfg.layers, self.core.cfg.hidden);
        let mut steer: Vec<Option<CudaSlice<f32>>> = (0..layers).map(|_| None).collect();
        for (name, t) in &found {
            // the last one that the format allows has no layer behind it here, as in llama.cpp
            let Some(slot) = steer.get_mut(layer_of_direction(name, t.dtype, &t.shape, layers, hidden)?) else { continue };
            let values: Vec<f32> = map[start + t.start..start + t.end].chunks_exact(4).map(|c| scale * f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if values.iter().any(|x| !x.is_finite()) { return Err(format!("{name}: a value is not a number").into()); }
            *slot = Some(self.core.gpu.upload_verified("control vector", &values)?);
        }
        self.core.steer = steer;
        // graphs that were captured without it
        for slot in &mut self.slots { slot.graphs = [None, None]; }
        if let Some(batch) = &mut self.batch { batch.graphs = Default::default(); }
        Ok(())
    }
}

impl Core {
    /// Behind the MLP of layer `li`: h += `out`, and the input norm of the next layer if there is one. A direction goes in between.
    pub(super) fn end_layer(&self, li: usize, h: &mut CudaSlice<f32>, out: &CudaSlice<u16>, xn: &mut CudaSlice<u16>, rows: usize, hidden: usize) -> R {
        let next = (li + 1 < self.cfg.layers).then(|| &self.layers[li + 1].in_norm);
        let Some(direction) = self.steer.get(li).and_then(Option::as_ref) else {
            return match next {
                Some(w) => self.add_rms("add.mlp+norm.input", h, out, xn, w, rows, hidden),
                None => self.add("add.mlp", h, out, rows * hidden),
            };
        };
        self.add("add.mlp", h, out, rows * hidden)?;
        let d = hidden as i32;
        self.prof.timed(&self.gpu, "steer", (rows * hidden * 12) as u64, (rows * hidden) as u64, || launch!(self.gpu, self.k.add_row, (rows, 1), 256, 0; &mut *h, direction, &d))?;
        if let Some(w) = next { self.rmsnorm_f("norm.input", &h.slice(0..rows * hidden), xn, w, rows, hidden)?; }
        Ok(())
    }
}
