//! Pictures of a prompt: a PNG or JPEG file as the patches that the picture part of a model reads (vision.rs), and the tokens that stand for it in a text.
//! Size and values are those of Hugging Face's `Qwen2VLImageProcessor`: sides in steps of 32 pixels, a bicubic filter, values from -1 to 1.
//!
//! In a text, token `i` of picture `id` is the number `token(id, i)`, which no vocabulary has: what a slot holds of a text then says which picture it was, and
//! the same picture in the next request is found again. The engine reads the picture's rows in their place.
use crate::weights::f16_bits;
use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::io::Cursor;
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};
use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};

/// Pixels of a patch's side; a token has two by two patches.
pub const PATCH: usize = 16;
const TOKEN: usize = 2 * PATCH;
/// Most tokens of a picture: a larger one is made smaller. The fewest have 256 x 256 pixels.
pub const MOST: usize = 1 << ROW_BITS;
const FEWEST: usize = 64;
/// Most pixels of a file: they take 3 bytes each while it is read.
const PIXELS: usize = 100_000_000;
const ROW_BITS: u32 = 12;
const MARK: u32 = 1 << 31;

/// Token `i` of picture `id`.
fn token(id: u32, i: usize) -> u32 { MARK | id << ROW_BITS | i as u32 }
/// The picture and its token that `t` stands for.
pub fn of_token(t: u32) -> Option<(u32, usize)> { (t & MARK != 0).then_some(((t & !MARK) >> ROW_BITS, (t & (MOST as u32 - 1)) as usize)) }

pub struct Picture {
    id: u32,
    /// its tokens
    pub rows: usize,
    pub cols: usize,
    /// red, green and blue of rows * cols * TOKEN * TOKEN pixels
    pixels: Vec<u8>,
    /// what the model reads for each token, once the picture part has seen it (Engine::see)
    pub seen: OnceLock<Vec<f32>>,
}

/// The pictures of this process: by content, its number, and the picture while a request has it.
/// shortcut: numbers begin anew after half a million pictures, far more than the texts that a server keeps have; a longer number needs tokens of 64 bits.
static ALL: LazyLock<Mutex<(HashMap<u64, u32>, HashMap<u32, Weak<Picture>>)>> = LazyLock::new(Default::default);
static HASHER: LazyLock<RandomState> = LazyLock::new(RandomState::new);

/// The picture with number `id`, if a request still has it.
pub fn find(id: u32) -> Option<Arc<Picture>> { ALL.lock().unwrap_or_else(|e| e.into_inner()).1.get(&id)?.upgrade() }

impl Picture {
    /// Read a PNG or JPEG file. It gets `most` tokens at most.
    pub fn read(file: &[u8], most: usize) -> Result<Arc<Self>, String> {
        let (pixels, w, h) = decode(file)?;
        let (rows, cols) = size(h, w, most)?;
        let pixels = resize(&pixels, (w, h), (cols * TOKEN, rows * TOKEN));
        let hash = HASHER.hash_one((rows, cols, &pixels));
        let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
        let (numbers, known) = &mut *all;
        let next = numbers.len() as u32 % (MARK >> ROW_BITS);
        let id = *numbers.entry(hash).or_insert(next);
        if let Some(p) = known.get(&id).and_then(Weak::upgrade).filter(|p| p.pixels == pixels) { return Ok(p); }
        let new = Arc::new(Self { id, rows, cols, pixels, seen: OnceLock::new() });
        known.insert(id, Arc::downgrade(&new));
        Ok(new)
    }

    /// The same picture, not seen yet (for picture-test).
    pub fn again(p: &Self) -> Arc<Self> { Arc::new(Self { id: p.id, rows: p.rows, cols: p.cols, pixels: p.pixels.clone(), seen: OnceLock::new() }) }

    pub fn len(&self) -> usize { self.rows * self.cols }

    /// The tokens that stand for it.
    pub fn tokens(&self) -> impl Iterator<Item = u32> + '_ { (0..self.len()).map(|i| token(self.id, i)) }

    /// Its patches in fp16, four of a token together: for each red, then green, then blue.
    pub fn patches(&self) -> Vec<u16> {
        let value: [u16; 256] = std::array::from_fn(|v| f16_bits((v as f32 - 127.5) / 127.5));
        let wide = self.cols * TOKEN;
        let mut out = Vec::with_capacity(self.pixels.len());
        for t in 0..self.len() * 4 {
            let (row, col) = (t / 4 / self.cols * 2 + (t >> 1 & 1), t / 4 % self.cols * 2 + (t & 1));
            for c in 0..3 {
                for y in row * PATCH..(row + 1) * PATCH {
                    let at = (y * wide + col * PATCH) * 3;
                    out.extend(self.pixels[at..at + PATCH * 3].iter().skip(c).step_by(3).map(|&v| value[v as usize]));
                }
            }
        }
        out
    }
}

/// `ids` with the tokens of the pictures, in order, each where the token `pad` stands.
pub fn put_in(ids: &[u32], pad: u32, pictures: &[Arc<Picture>]) -> Result<Vec<u32>, String> {
    let (mut out, mut left) = (Vec::with_capacity(ids.len()), pictures.iter());
    for &t in ids {
        if t != pad { out.push(t); } else { out.extend(left.next().ok_or("the text itself has the token of a picture")?.tokens()); }
    }
    if left.next().is_some() { return Err("a picture has no place in the text".into()); }
    Ok(out)
}

/// The file in a `data:` URL.
pub fn from_url(url: &str) -> Result<Vec<u8>, String> {
    let data = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")).ok_or("a picture must come as data:image/png;base64,... or data:image/jpeg;base64,...: nothing is fetched")?.1;
    let (mut out, mut bits, mut n) = (Vec::with_capacity(data.len() / 4 * 3), 0u32, 0);
    for b in data.trim_end_matches('=').bytes() {
        let v = match b { b'A'..=b'Z' => b - b'A', b'a'..=b'z' => b - b'a' + 26, b'0'..=b'9' => b - b'0' + 52, b'+' | b'-' => 62, b'/' | b'_' => 63, b'\r' | b'\n' => continue, _ => return Err("the picture is not base64".into()) };
        (bits, n) = (bits << 6 | u32::from(v), n + 6);
        if n >= 8 { n -= 8; out.push((bits >> n) as u8); }
    }
    Ok(out)
}

/// Rows and columns of tokens for a picture of h x w pixels: `smart_resize`.
fn size(h: usize, w: usize, most: usize) -> Result<(usize, usize), String> {
    if h.min(w) == 0 || h.max(w) > 200 * h.min(w) { return Err(format!("a picture of {w} x {h} pixels: one side may be at most 200 times as long as the other")); }
    // Python rounds halves to the even number
    let near = |x: usize| (x as f64 / TOKEN as f64).round_ties_even() as usize;
    let (rows, cols, all) = (near(h), near(w), (h * w) as f64 / (TOKEN * TOKEN) as f64);
    let by = |much: f64, x: usize| x as f64 / TOKEN as f64 * much;
    Ok(if rows * cols > most {
        let much = (most as f64 / all).sqrt();
        ((by(much, h).floor() as usize).max(1), (by(much, w).floor() as usize).max(1))
    } else if rows * cols < FEWEST {
        let much = (FEWEST as f64 / all).sqrt();
        (by(much, h).ceil() as usize, by(much, w).ceil() as usize)
    } else { (rows, cols) })
}

/// Red, green and blue of a file, its width and its height, turned as the file asks for.
fn decode(file: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let fits = |w: usize, h: usize| if w.checked_mul(h).is_some_and(|n| n <= PIXELS) { Ok(()) } else { Err(format!("a picture of {w} x {h} pixels: {} million are the most", PIXELS / 1_000_000)) };
    let (rgb, w, h, turn) = if file.starts_with(b"\x89PNG") {
        let bad = |e: png::DecodingError| format!("PNG: {e}");
        let mut d = png::Decoder::new(Cursor::new(file));
        d.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut r = d.read_info().map_err(bad)?;
        let (w, h) = (r.info().width as usize, r.info().height as usize);
        fits(w, h)?;
        let turn = r.info().exif_metadata.as_ref().map_or(1, |e| turned(e));
        let mut all = vec![0; r.output_buffer_size().ok_or("PNG: too large")?];
        let got = r.next_frame(&mut all).map_err(bad)?;
        // what is see-through is left out, as Hugging Face does
        let rgb = match (got.color_type, got.color_type.samples()) {
            (png::ColorType::Rgb, _) => { all.truncate(w * h * 3); all }
            (png::ColorType::Rgba, _) => all.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(),
            (_, n) => all.chunks_exact(n).flat_map(|p| [p[0]; 3]).collect(),
        };
        (rgb, w, h, turn)
    } else if file.starts_with(&[0xff, 0xd8]) {
        let bad = |e: zune_jpeg::errors::DecodeErrors| format!("JPEG: {e}");
        let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(file), DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB));
        d.decode_headers().map_err(bad)?;
        let (w, h) = d.dimensions().ok_or("JPEG: no size")?;
        fits(w, h)?;
        let rgb = d.decode().map_err(bad)?;
        (rgb, w, h, d.exif().map_or(1, |e| turned(e)))
    } else { return Err("a picture must be a PNG or a JPEG file".into()) };
    if rgb.len() != w * h * 3 { return Err("the picture ends too early".into()); }
    if turn < 2 { return Ok((rgb, w, h)); }
    // 1 to 8 as in EXIF: from 5 on rows and columns change places
    let (nw, nh) = if turn >= 5 { (h, w) } else { (w, h) };
    let mut out = Vec::with_capacity(rgb.len());
    for y in 0..nh {
        for x in 0..nw {
            let (mut c, mut r) = if turn >= 5 { (y, x) } else { (x, y) };
            if matches!(turn, 2 | 3 | 7 | 8) { c = w - 1 - c; }
            if matches!(turn, 3 | 4 | 6 | 7) { r = h - 1 - r; }
            out.extend_from_slice(&rgb[(r * w + c) * 3..][..3]);
        }
    }
    Ok((out, nw, nh))
}

/// The orientation in EXIF data; 1, as it is, where there is none.
fn turned(exif: &[u8]) -> u16 {
    let exif = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let little = exif.starts_with(b"II");
    let short = |at: usize| exif.get(at..at + 2).map(|b| if little { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) });
    let long = |at: usize| exif.get(at..at + 4).map(|b| if little { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) } else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) } as usize);
    let find = || {
        let list = long(4)?;
        (0..short(list)? as usize).map(|i| list + 2 + 12 * i).find(|&at| short(at) == Some(0x112)).and_then(|at| short(at + 8))
    };
    find().filter(|t| (1..=8).contains(t)).unwrap_or(1)
}

/// The bicubic filter of Pillow and torchvision, which widens when a picture gets smaller: first along the rows, then along the columns.
fn resize(from: &[u8], (w, h): (usize, usize), (nw, nh): (usize, usize)) -> Vec<u8> {
    let across = if w == nw { from.to_vec() } else {
        let mut out = vec![0; nw * h * 3];
        let all = weights(w, nw);
        for (row, to) in from.chunks_exact(w * 3).zip(out.chunks_exact_mut(nw * 3)) {
            for ((first, ks), to) in all.iter().zip(to.chunks_exact_mut(3)) {
                let mut sum = [ROUND; 3];
                for (k, p) in ks.iter().zip(row[first * 3..].chunks_exact(3)) { for c in 0..3 { sum[c] += k * i32::from(p[c]); } }
                for c in 0..3 { to[c] = byte(sum[c]); }
            }
        }
        out
    };
    if h == nh { return across; }
    let mut out = Vec::with_capacity(nw * nh * 3);
    let mut sum = vec![0; nw * 3];
    for (first, ks) in weights(h, nh) {
        sum.fill(ROUND);
        for (k, row) in ks.iter().zip(across[first * nw * 3..].chunks_exact(nw * 3)) { for (s, p) in sum.iter_mut().zip(row) { *s += k * i32::from(*p); } }
        out.extend(sum.iter().map(|&s| byte(s)));
    }
    out
}

/// Bits behind the point of a weight.
const BITS: u32 = 22;
const ROUND: i32 = 1 << (BITS - 1);
fn byte(sum: i32) -> u8 { (sum >> BITS).clamp(0, 255) as u8 }

/// For each of `to` places the first of the `from` ones that it takes, and their weights.
fn weights(from: usize, to: usize) -> Vec<(usize, Vec<i32>)> {
    let cubic = |x: f64| { let (x, a) = (x.abs(), -0.5); if x < 1.0 { ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0 } else if x < 2.0 { (((x - 5.0) * x + 8.0) * x - 4.0) * a } else { 0.0 } };
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    (0..to).map(|i| {
        let mid = (i as f64 + 0.5) * scale;
        let first = (mid - 2.0 * wide + 0.5).max(0.0) as usize;
        let end = ((mid + 2.0 * wide + 0.5) as usize).min(from);
        let ks: Vec<f64> = (first..end).map(|x| cubic((x as f64 - mid + 0.5) / wide)).collect();
        let sum: f64 = ks.iter().sum();
        (first, ks.iter().map(|k| (k / sum * f64::from(1 << BITS)).round() as i32).collect())
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_those_of_hugging_face() {
        // rows and columns of tokens for (h, w), from smart_resize with factor 32 and 65,536 pixels at least
        for (h, w, want) in [(480, 640, (15, 20)), (100, 100, (8, 8)), (1080, 1920, (34, 60)), (16, 3000, (1, 110)), (4000, 6000, (52, 78)), (80, 1000, (3, 29)), (48, 80, (7, 11))] {
            let got = size(h, w, MOST).unwrap();
            assert_eq!(got, want, "{h} x {w}");
        }
        assert!(size(1, 500, MOST).is_err() && size(0, 5, MOST).is_err());
        assert_eq!(size(1080, 1920, 1024).unwrap(), (24, 42));
    }

    #[test]
    fn a_flat_picture_stays_flat_and_tokens_name_it() {
        let (w, h) = (70, 45);
        let out = resize(&[9, 200, 31].repeat(w * h), (w, h), (96, 32));
        assert!(out.len() == 96 * 32 * 3 && out.chunks_exact(3).all(|p| p == [9, 200, 31]));
        assert_eq!(of_token(token(5, 77)), Some((5, 77)));
        assert_eq!(of_token(248_056), None);
    }

    #[test]
    fn png_files_are_read_once_and_patches_stand_in_the_order_of_the_model() {
        let (w, h) = (256usize, 256usize);
        let pixels: Vec<u8> = (0..w * h).flat_map(|i| [(i % w) as u8, (i / w) as u8, 0]).collect();
        let mut file = Vec::new();
        let mut e = png::Encoder::new(&mut file, w as u32, h as u32);
        e.set_color(png::ColorType::Rgb);
        e.write_header().unwrap().write_image_data(&pixels).unwrap();
        let (a, b) = (Picture::read(&file, MOST).unwrap(), Picture::read(&file, MOST).unwrap());
        assert!(Arc::ptr_eq(&a, &b) && (a.rows, a.cols) == (8, 8));
        let t: Vec<u32> = a.tokens().collect();
        assert!(t.len() == 64 && of_token(t[9]).is_some_and(|(id, i)| i == 9 && find(id).is_some()));
        let p = a.patches();
        let value = |v: usize| f16_bits((v as f32 - 127.5) / 127.5);
        // patch 6 is the one at the lower left of the second token: its first red value is that of column 32, its first green that of row 16
        assert_eq!((p.len(), p[6 * 768], p[6 * 768 + 256]), (256 * 768, value(32), value(16)));
        assert!(Picture::read(b"GIF89a", MOST).is_err() && Picture::read(&file[..500], MOST).is_err());
        let text = put_in(&[1, 7, 2], 7, std::slice::from_ref(&a)).unwrap();
        assert!(text.len() == 66 && text[1] == t[0] && text[65] == 2);
        assert!(put_in(&[1, 2], 7, std::slice::from_ref(&a)).is_err() && put_in(&[7, 7], 7, &[a]).is_err());
    }

    #[test]
    fn data_urls() {
        assert_eq!(from_url("data:image/png;base64,iVBORw0KGgo=").unwrap(), b"\x89PNG\r\n\x1a\n");
        for bad in ["https://example.com/a.png", "data:image/png,abc", "data:image/png;base64,a b"] { assert!(from_url(bad).is_err(), "{bad}"); }
    }

    #[test]
    fn exif_turns() {
        let mut e = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0".to_vec();
        assert_eq!(turned(&e), 6);
        e.truncate(20);
        assert_eq!(turned(&e), 1);
    }
}
