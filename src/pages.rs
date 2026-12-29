//! Memory of a card that changes hands while the engine runs. An address range is reserved for the largest size that something can have, and gets real memory in
//! pieces of 2 MiB for what is in use: the KV cache of a long text takes them from the experts and gives them back. Moving 80 MiB takes 3 to 4 ms, and kernels
//! read such memory as fast as any other.
use crate::gpu::{Gpu, R};
use cudarc::driver::sys;
use std::ops::Range;

pub const PIECE: usize = 2 << 20;

type Piece = sys::CUmemGenericAllocationHandle;

/// Pieces that nobody has.
pub struct Pieces { free: Vec<Piece>, all: usize, at: sys::CUmemLocation }

impl Pieces {
    /// `bytes` of the card's memory, rounded down.
    pub fn new(gpu: &Gpu, bytes: usize) -> R<Self> {
        gpu.ctx.bind_to_thread()?;
        let mut card = 0;
        // SAFETY: `card` lives through the call
        unsafe { sys::cuCtxGetDevice(&mut card) }.result()?;
        // SAFETY: plain numbers and a null pointer
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = sys::CUmemLocation { type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE, id: card };
        let mut p = Self { free: Vec::new(), all: 0, at: prop.location };
        for _ in 0..bytes / PIECE {
            let mut one = 0;
            // SAFETY: `one` and `prop` live through the call
            unsafe { sys::cuMemCreate(&mut one, PIECE, &prop, 0) }.result()?;
            p.free.push(one);
            p.all += 1;
        }
        Ok(p)
    }

    pub fn free(&self) -> usize { self.free.len() }
    /// With those that ranges have.
    pub fn all(&self) -> usize { self.all }
}

impl Drop for Pieces {
    // SAFETY: made by cuMemCreate, and in no range
    fn drop(&mut self) { for p in self.free.drain(..) { let _ = unsafe { sys::cuMemRelease(p) }; } }
}

/// An address range. Only the parts that `back` was told of have memory.
pub struct Space { at: u64, bytes: usize, held: Vec<Option<Piece>> }
// SAFETY: handles of the driver, which any thread may use
unsafe impl Send for Space {}

impl Space {
    pub fn new(gpu: &Gpu, bytes: usize) -> R<Self> {
        gpu.ctx.bind_to_thread()?;
        let (bytes, mut at) = (bytes.max(1).next_multiple_of(PIECE), 0);
        // SAFETY: `at` lives through the call
        unsafe { sys::cuMemAddressReserve(&mut at, bytes, PIECE, 0, 0) }.result()?;
        Ok(Self { at, bytes, held: vec![None; bytes / PIECE] })
    }

    pub fn at(&self) -> u64 { self.at }

    /// Which pieces the byte ranges `parts` touch.
    fn touched(&self, parts: impl Iterator<Item = Range<usize>>) -> Vec<bool> {
        let mut t = vec![false; self.held.len()];
        for p in parts.filter(|p| !p.is_empty()) {
            assert!(p.end <= self.bytes);
            t[p.start / PIECE..p.end.div_ceil(PIECE)].fill(true);
        }
        t
    }

    /// How many pieces `parts` lack.
    pub fn lacks(&self, parts: impl Iterator<Item = Range<usize>>) -> usize { self.touched(parts).iter().zip(&self.held).filter(|(t, h)| **t && h.is_none()).count() }

    /// How many pieces it has.
    pub fn has(&self) -> usize { self.held.iter().flatten().count() }

    /// Memory for all of `parts`; what is there stays as it is, and what comes holds anything.
    pub fn back(&mut self, from: &mut Pieces, parts: impl Iterator<Item = Range<usize>>) -> R {
        let want = self.touched(parts);
        let new: Vec<usize> = (0..want.len()).filter(|&i| want[i] && self.held[i].is_none()).collect();
        if new.len() > from.free.len() { return Err(format!("{} MiB of the card's memory are wanted, and {} are free", new.len() * PIECE >> 20, from.free.len() * PIECE >> 20).into()); }
        for &i in &new {
            let p = from.free.pop().ok_or("no free memory")?;
            // SAFETY: the addresses are reserved and nothing is mapped there
            if let Err(e) = unsafe { sys::cuMemMap(self.at + (i * PIECE) as u64, PIECE, 0, p, 0) }.result() { from.free.push(p); return Err(e.into()); }
            self.held[i] = Some(p);
        }
        let who = sys::CUmemAccessDesc { location: from.at, flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
        for run in new.chunk_by(|a, b| a + 1 == *b) {
            // SAFETY: all of the run was mapped above
            unsafe { sys::cuMemSetAccess(self.at + (run[0] * PIECE) as u64, run.len() * PIECE, &who, 1) }.result()?;
        }
        Ok(())
    }

    /// Give back every piece that `parts` do not touch. Nothing on the card may still use one.
    pub fn keep(&mut self, to: &mut Pieces, parts: impl Iterator<Item = Range<usize>>) -> R {
        let want = self.touched(parts);
        for (i, h) in self.held.iter_mut().enumerate().filter(|(i, _)| !want[*i]) {
            let Some(p) = h.take() else { continue };
            // SAFETY: mapped by `back` as this one piece
            unsafe { sys::cuMemUnmap(self.at + (i * PIECE) as u64, PIECE) }.result()?;
            to.free.push(p);
        }
        Ok(())
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        for (i, p) in self.held.iter().enumerate() {
            let Some(p) = p else { continue };
            // SAFETY: as in `keep`; the owner has waited for the card
            unsafe { let _ = sys::cuMemUnmap(self.at + (i * PIECE) as u64, PIECE); let _ = sys::cuMemRelease(*p); }
        }
        // SAFETY: reserved in `new`, and nothing is mapped any more
        let _ = unsafe { sys::cuMemAddressFree(self.at, self.bytes) };
    }
}
