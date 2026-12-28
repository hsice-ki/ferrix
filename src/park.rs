//! Chats that lost their slot to another one wait in RAM: whoever goes on with one reads only what is new, instead of all of it once more. What waits is the KV
//! cache up to the furthest saved state, and that state. The card makes a sum of every part before it leaves and after it came back; a chat that changed on the way
//! is read again. All of them take at most half of the RAM that would be free without them, and the one that waited longest goes first.
use super::*;

/// Fewest tokens that are worth the copies.
const LEAST: usize = 512;
/// Page-locked memory comes in blocks of this size, which chats of any length take in turn.
const BLOCK: usize = 16 << 20;
/// Bytes for all chats where the system does not tell how much RAM is free.
const UNKNOWN: usize = 2 << 30;

/// Its tokens up to the saved state, its parts one behind the other in `mem`, and their sums. With experts the state was in RAM already.
struct Chat { toks: Vec<u32>, mem: Vec<HostMem>, sums: Vec<u64>, state: Option<HostMem> }

/// The chats, the one that waits longest first, and memory that they left.
#[derive(Default)]
pub struct Park { chats: Vec<Chat>, free: Vec<HostMem>, states: Vec<HostMem> }

impl Park {
    /// How many tokens of the prompt `toks` need not be read if a chat from here goes on with it, and which.
    pub(super) fn find(&self, toks: &[u32]) -> Option<(usize, usize)> {
        self.chats.iter().enumerate().filter(|(_, c)| c.toks.len() + CHUNK_STEP <= toks.len() && toks.starts_with(&c.toks)).map(|(i, c)| (c.toks.len(), i)).max()
    }

    /// Memory for `bytes`, which other chats may have to leave. None: there is not enough.
    fn room(&mut self, gpu: &Gpu, bytes: usize) -> Option<Vec<HostMem>> {
        let need = bytes.div_ceil(BLOCK);
        while self.free.len() < need {
            let new = (need - self.free.len()) * BLOCK;
            let taken = self.free.iter().chain(&self.states).chain(self.chats.iter().flat_map(|c| c.mem.iter().chain(&c.state))).map(HostMem::len).sum();
            let block = if fits(taken, new, moe::ram_free()) { HostMem::raw(gpu, BLOCK).ok() } else { None };
            match block {
                Some(b) => self.free.push(b),
                None if self.chats.is_empty() => return None,
                None => { let c = self.chats.remove(0); self.leave(c); }
            }
        }
        Some(self.free.split_off(self.free.len() - need))
    }

    fn leave(&mut self, c: Chat) {
        self.free.extend(c.mem);
        self.states.extend(c.state);
    }
}

/// Whether chats that have `taken` bytes may take `new` ones more when `free` bytes of RAM can be taken.
fn fits(taken: usize, new: usize, free: Option<usize>) -> bool { free.map_or(taken + new <= UNKNOWN, |free| free >= new + moe::RAM_LEFT && taken + new <= (taken + free) / 2) }

/// Parts of the card's memory (address, bytes) one behind the other in blocks: for each piece the block, where in it, the address and the bytes.
fn pieces(parts: &[(u64, usize)]) -> Vec<(usize, usize, u64, usize)> {
    let (mut all, mut at) = (Vec::new(), 0);
    for &(from, bytes) in parts {
        let mut done = 0;
        while done < bytes {
            let n = (bytes - done).min(BLOCK - at % BLOCK);
            all.push((at / BLOCK, at % BLOCK, from + done as u64, n));
            (done, at) = (done + n, at + n);
        }
    }
    all
}

impl Engine {
    /// What slot `slot` has on the card of its first `n` tokens and of its saved state `i`.
    fn parts_of(&self, slot: usize, i: usize, n: usize) -> Vec<(u64, usize)> {
        let (c, sl, s, mut parts) = (&self.core, &self.slots[slot], &self.core.gpu.stream, Vec::new());
        for l in sl.st.iter().chain(self.draft.as_ref().filter(|_| slot == 0).map(|d| &d.st)) {
            let LState::Attn { k, v } = l else { continue };
            let (k, v, head) = (k.device_ptr(s).0, v.device_ptr(s).0, c.max_ctx * D_HEAD * 2);
            for at in [k, v] { parts.extend((0..c.cfg.kv_heads).map(|h| (at + (h * head) as u64, n * D_HEAD * 2))); }
            if c.cfg.q4.is_some() { parts.push((k + (c.cfg.kv_heads * head) as u64, qwen4::group_at(n) * 2)); }
        }
        parts.extend(sl.saved[i].st.iter().flat_map(|(a, b)| [(a.device_ptr(s).0, a.len() * 2), (b.device_ptr(s).0, b.len() * 4)]));
        parts
    }

    fn sums_of(&self, parts: &[(u64, usize)]) -> R<Vec<u64>> {
        let c = &self.core;
        let sums = c.gpu.stream.alloc_zeros::<u64>(parts.len())?;
        for (i, &(at, bytes)) in parts.iter().enumerate() {
            let (words, to) = ((bytes / 4) as i64, sums.device_ptr(&c.gpu.stream).0 + i as u64 * 8);
            launch!(c.gpu, c.k.word_sum, (div_ceil(bytes / 4, 256).clamp(1, 4096), 1), 256, 0; &at, &words, &to)?;
        }
        c.gpu.read_verified("sums of a chat", &sums)
    }

    /// Slot `slot` is about to read the prompt `toks`: keep the chat that it has, if that is another one and nobody else has it.
    pub(super) fn park(&mut self, slot: usize, toks: &[u32]) -> R {
        // shortcut: chats on two cards are read again; when that matters, let each card keep its layers or rows here
        if self.next.is_some() || self.decoder.is_some() || !self.lent.is_empty() { return Ok(()); }
        let Some((n, i)) = self.slots[slot].saved.iter().enumerate().map(|(i, s)| (s.pos, i)).max().filter(|x| x.0 >= LEAST) else { return Ok(()) };
        let chat = self.slots[slot].held[..n].to_vec();
        let has = |s: &Slot| s.held.starts_with(&chat) && s.saved.iter().any(|s| s.pos == n);
        if toks.starts_with(&chat) || self.slots.iter().enumerate().any(|(o, s)| o != slot && has(s)) || self.park.chats.iter().any(|c| c.toks == chat) { return Ok(()); }
        // the same chat some turns ago
        for j in (0..self.park.chats.len()).rev() { if chat.starts_with(&self.park.chats[j].toks) { let c = self.park.chats.remove(j); self.park.leave(c); } }
        let parts = self.parts_of(slot, i, n);
        let Some(mem) = self.park.room(&self.core.gpu, parts.iter().map(|p| p.1).sum()) else { return Ok(()) };
        let (sums, s) = (self.sums_of(&parts)?, &self.core.gpu.stream);
        for (b, at, from, bytes) in pieces(&parts) {
            // SAFETY: inside the block, which nobody else has and which lives until the copies are over (below)
            unsafe { result::memcpy_dtoh_async(std::slice::from_raw_parts_mut((mem[b].at() as *mut u8).add(at), bytes), from, s.cu_stream())?; }
        }
        s.synchronize()?;
        let state = if self.core.stage.is_some() { std::mem::replace(&mut self.slots[slot].saved[i].ram, self.park.states.pop()) } else { None };
        self.slots[slot].saved[i].pos = 0;
        self.park.chats.push(Chat { toks: chat, mem, sums, state });
        Ok(())
    }

    /// If a chat from here spares the prompt `toks` more reading than any slot does, put it into slot `slot`.
    pub(super) fn unpark(&mut self, slot: usize, toks: &[u32]) -> R {
        let Some((n, j)) = self.park.find(toks).filter(|x| x.0 > self.in_slots(toks)) else { return Ok(()) };
        self.slots[slot].cut(0);
        self.back_kv(slot, n)?;
        let mut chat = self.park.chats.remove(j);
        if chat.state.is_some() { std::mem::swap(&mut self.slots[slot].saved[0].ram, &mut chat.state); }
        let parts = self.parts_of(slot, 0, n);
        for attempt in 1..=UPLOAD_TRIES {
            for (b, at, to, bytes) in pieces(&parts) {
                // SAFETY: as in `park`: `sums_of` waits for the copies
                unsafe { result::memcpy_htod_async(to, std::slice::from_raw_parts((chat.mem[b].at() as *const u8).add(at), bytes), self.core.gpu.stream.cu_stream())?; }
            }
            if self.sums_of(&parts)? == chat.sums {
                let s = &mut self.slots[slot];
                s.held.extend_from_slice(&toks[..n]);
                s.saved[0].pos = n;
                break;
            }
            eprintln!("ferrix: a chat of {n} tokens came back from RAM with other bytes (try {attempt} of {UPLOAD_TRIES})");
        }
        self.park.leave(chat);
        Ok(())
    }

    /// For batch-test: how many chats wait.
    pub fn parked(&self) -> usize { self.park.chats.len() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_lie_behind_each_other_in_blocks() {
        assert_eq!(pieces(&[(1000, 256), (5000, 2 * BLOCK), (9, 0), (70, 4)]), [(0, 0, 1000, 256), (0, 256, 5000, BLOCK - 256), (1, 0, 5000 + BLOCK as u64 - 256, BLOCK), (2, 0, 5000 + 2 * BLOCK as u64 - 256, 256), (2, 256, 70, 4)]);
    }

    #[test]
    fn chats_leave_ram_to_others() {
        let g = 1 << 30;
        assert!(fits(0, g, Some(8 * g)) && fits(4 * g, g, Some(8 * g)));
        assert!(!fits(4 * g, g, Some(5 * g)) && !fits(0, g, Some(5 * g / 2)));
        assert!(fits(g, g, None) && !fits(2 * g, g, None));
    }

    #[test]
    fn a_chat_is_found_by_its_start() {
        let chat = |toks: std::ops::Range<u32>| Chat { toks: toks.collect(), mem: Vec::new(), sums: Vec::new(), state: None };
        let p = Park { chats: vec![chat(0..512), chat(0..1024), chat(7..700)], ..Default::default() };
        let find = |toks: std::ops::Range<u32>| p.find(&toks.collect::<Vec<_>>());
        assert_eq!((find(0..5000), find(0..1087), find(0..1088)), (Some((1024, 1)), Some((512, 0)), Some((1024, 1))));
        assert_eq!((find(0..512), find(1..5000)), (None, None));
    }
}
