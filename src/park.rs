//! Chats that lost their slot to another one wait in RAM: whoever goes on with one reads only what is new, instead of all of it once more. What waits is the KV
//! cache up to the furthest saved state, and that state. The card makes a sum of every part before it leaves and after it came back; a chat that changed on the way
//! is read again. All of them take at most half of the RAM that would be free without them, and the one that waited longest goes first.
//! With two cards each copies what it has of a chat, into blocks of its own.
//! With experts the KV cache of a chat that rests in its slot goes to RAM too: its memory on the card is worth more to the experts of those that run.
use super::*;
use std::sync::Arc;

/// Fewest tokens that are worth the copies: without experts, and with them, where prompts are read more slowly and the state is in RAM anyway.
const LEAST: [usize; 2] = [512, 256];
/// How long a chat rests before its KV cache leaves the card. To come back takes it about 7 ms for 1,000 tokens.
const REST: std::time::Duration = std::time::Duration::from_secs(10);
/// Page-locked memory comes in blocks of this size, which chats of any length take in turn.
pub(super) const BLOCK: usize = 16 << 20;
/// Bytes for all chats where the system does not tell how much RAM is free.
const UNKNOWN: usize = 2 << 30;

/// Its tokens up to the saved state, its parts one behind the other in `mem`, their sums, and the bytes of each card's. With experts the state was in RAM already.
pub(super) struct Chat { pub toks: Vec<u32>, pub mem: Vec<HostMem>, pub sums: Vec<u64>, pub cards: Vec<usize>, pub state: Option<HostMem>, pub before: Option<Before> }

/// The saved state of the turn before, after the first `pos` tokens of the chat: whoever changes the last message goes on from there.
pub(super) struct Before { pos: usize, mem: Vec<HostMem>, sums: Vec<u64>, state: Option<HostMem> }

impl Chat {
    /// How many tokens of the prompt `toks` need not be read if it goes on with this chat, or with its turn before.
    fn resumes(&self, toks: &[u32]) -> Option<usize> {
        let fits = |n: usize| (n + CHUNK_STEP <= toks.len() && toks.starts_with(&self.toks[..n])).then_some(n);
        fits(self.toks.len()).or_else(|| fits(self.before.as_ref()?.pos))
    }

    /// Its blocks and states in RAM.
    fn memory(&self) -> impl Iterator<Item = &HostMem> { self.mem.iter().chain(&self.state).chain(self.before.iter().flat_map(|b| b.mem.iter().chain(&b.state))) }
}

/// The chat, once the thread that writes it to a file is done with it.
fn own(mut c: Arc<Chat>) -> Chat {
    loop {
        match Arc::try_unwrap(c) {
            Ok(c) => return c,
            Err(shared) => { c = shared; std::thread::sleep(std::time::Duration::from_millis(1)); }
        }
    }
}

/// The chats, the one that waits longest first, and memory that they left.
#[derive(Default)]
pub struct Park { chats: Vec<Arc<Chat>>, free: Vec<HostMem>, states: Vec<HostMem> }

impl Park {
    /// How many tokens of the prompt `toks` need not be read if a chat from here goes on with it, and which.
    pub(super) fn find(&self, toks: &[u32]) -> Option<(usize, usize)> {
        self.chats.iter().enumerate().filter_map(|(i, c)| c.resumes(toks).map(|n| (n, i))).max()
    }

    /// Memory for `bytes`, which other chats may have to leave. `away`: what the slots have of it. None: there is not enough.
    fn room(&mut self, gpu: &Gpu, bytes: usize, away: usize) -> Option<Vec<HostMem>> {
        while !self.grow(gpu, bytes, away)? {}
        Some(self.free.split_off(self.free.len() - bytes.div_ceil(BLOCK)))
    }

    /// One step of `room`: true when `free` has enough. A block takes about 3 ms.
    fn grow(&mut self, gpu: &Gpu, bytes: usize, away: usize) -> Option<bool> {
        let need = bytes.div_ceil(BLOCK);
        if self.free.len() >= need { return Some(true); }
        let new = (need - self.free.len()) * BLOCK;
        let taken = self.free.iter().chain(&self.states).chain(self.chats.iter().flat_map(|c| c.memory())).map(HostMem::len).sum::<usize>() + away;
        let block = if fits(taken, new, moe::ram_free()) { HostMem::quick(gpu, BLOCK).ok() } else { None };
        match block {
            Some(b) => self.free.push(b),
            None if self.chats.is_empty() => return None,
            None => { let c = own(self.chats.remove(0)); self.leave(c); }
        }
        Some(false)
    }

    pub(super) fn leave(&mut self, c: Chat) {
        self.free.extend(c.mem);
        self.states.extend(c.state);
        if let Some(b) = c.before {
            self.free.extend(b.mem);
            self.states.extend(b.state);
        }
    }

    pub(super) fn add(&mut self, c: Arc<Chat>) { self.chats.push(c); }

    /// The chat of exactly these tokens.
    pub(super) fn with(&self, toks: &[u32]) -> Option<Arc<Chat>> { self.chats.iter().find(|c| c.toks == toks).cloned() }

    /// Memory for a saved state.
    pub(super) fn state(&mut self, gpu: &Gpu, bytes: usize) -> R<HostMem> {
        match self.states.pop() { Some(s) if s.len() == bytes => Ok(s), _ => HostMem::raw(gpu, bytes) }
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
        for l in &sl.st {
            let LState::Attn { k, v } = l else { continue };
            let (k, v, head) = (k.device_ptr(s).0, v.device_ptr(s).0, c.max_ctx * D_HEAD * 2);
            for at in [k, v] { parts.extend((0..c.cfg.kv_heads).map(|h| (at + (h * head) as u64, n * D_HEAD * 2))); }
            if c.cfg.q4.is_some() { parts.push((k + (c.cfg.kv_heads * head) as u64, qwen4::group_at(n) * 2)); }
        }
        parts.extend(sl.saved[i].st.iter().flat_map(|(a, b)| [(a.device_ptr(s).0, a.len() * 2), (b.device_ptr(s).0, b.len() * 4)]));
        parts.retain(|p| p.1 > 0); // `n` may be 0: the state alone
        parts
    }

    /// Bytes in RAM of the chats that rest.
    fn away(&self) -> usize { self.slots.iter().filter_map(|s| s.away.as_ref()).flat_map(|a| &a.0).map(HostMem::len).sum() }

    /// This card, and the one with the other layers or rows. Of two with the whole model one is enough.
    pub(super) fn parts(&self) -> impl Iterator<Item = &Engine> { std::iter::once(self).chain(self.next.as_ref().filter(|_| !self.by_turns()).map(|n| &n.e)) }

    /// Bytes of what `parts_of` names, on every card.
    pub(super) fn bytes_of(&self, (slot, i, n): (usize, usize, usize)) -> Vec<usize> { self.parts().map(|e| e.parts_of(slot, i, n).iter().map(|p| p.1).sum()).collect() }

    /// The same in whole blocks.
    fn blocks(&self, of: (usize, usize, usize)) -> usize { self.bytes_of(of).into_iter().map(|b| b.next_multiple_of(BLOCK)).sum() }

    pub(super) fn blocks_for(&mut self, bytes: usize) -> Option<Vec<HostMem>> { let away = self.away(); self.park.room(&self.core.gpu, bytes, away) }

    /// Fewest tokens that are worth keeping.
    pub(super) fn least(&self) -> usize { LEAST[usize::from(self.core.stage.is_some())] }

    fn sums_of(&self, parts: &[(u64, usize)]) -> R<Vec<u64>> {
        let c = &self.core;
        let sums = c.gpu.stream.alloc_zeros::<u64>(parts.len())?;
        for (i, &(at, bytes)) in parts.iter().enumerate() {
            let (words, to) = ((bytes / 4) as i64, sums.device_ptr(&c.gpu.stream).0 + i as u64 * 8);
            launch!(c.gpu, c.k.word_sum, (div_ceil(bytes / 4, 256).clamp(1, 4096), 1), 256, 0; &at, &words, &to)?;
        }
        c.gpu.read_verified("sums of a chat", &sums)
    }

    /// Copy what `parts_of` names to RAM, and its sums. None: there is no room.
    pub(super) fn copy_out(&mut self, (slot, i, n): (usize, usize, usize)) -> R<Option<(Vec<HostMem>, Vec<u64>)>> {
        self.even()?;
        let Some(mem) = self.blocks_for(self.blocks((slot, i, n))) else { return Ok(None) };
        let (mut sums, mut rest) = (Vec::new(), &mem[..]);
        for e in self.parts() {
            let (parts, s) = (e.parts_of(slot, i, n), &e.core.gpu.stream);
            sums.extend(e.sums_of(&parts)?);
            e.core.gpu.ctx.bind_to_thread()?;
            for (b, at, from, bytes) in pieces(&parts) {
                // SAFETY: inside the block, which nobody else has and which lives until the copies are over (below)
                unsafe { result::memcpy_dtoh_async(std::slice::from_raw_parts_mut((rest[b].at() as *mut u8).add(at), bytes), from, s.cu_stream())?; }
            }
            rest = &rest[parts.iter().map(|p| p.1).sum::<usize>().div_ceil(BLOCK)..];
        }
        for e in self.parts() { e.core.gpu.stream.synchronize()?; }
        self.core.gpu.ctx.bind_to_thread()?;
        Ok(Some((mem, sums)))
    }

    /// The way back. False: RAM or the way changed it.
    fn copy_in(&mut self, (slot, i, n): (usize, usize, usize), mem: &[HostMem], sums: &[u64]) -> R<bool> {
        self.back_kv(slot, n)?;
        let (mut mem, mut sums, mut good) = (mem, sums, true);
        for e in std::iter::once(&*self).chain(self.next.as_ref().map(|n| &n.e)) {
            let parts = e.parts_of(slot, i, n);
            e.core.gpu.ctx.bind_to_thread()?;
            good = good && 'card: {
                for attempt in 1..=UPLOAD_TRIES {
                    for (b, at, to, bytes) in pieces(&parts) {
                        // SAFETY: as in `copy_out`: `sums_of` waits for the copies
                        unsafe { result::memcpy_htod_async(to, std::slice::from_raw_parts((mem[b].at() as *const u8).add(at), bytes), e.core.gpu.stream.cu_stream())?; }
                    }
                    if e.sums_of(&parts)? == sums[..parts.len()] { break 'card true; }
                    eprintln!("ferrix: a chat of {n} tokens came back from RAM with other bytes (try {attempt} of {UPLOAD_TRIES})");
                }
                false
            };
            if self.by_turns() { continue; } // the other card gets the same
            (mem, sums) = (&mem[parts.iter().map(|p| p.1).sum::<usize>().div_ceil(BLOCK)..], &sums[parts.len()..]);
        }
        self.core.gpu.ctx.bind_to_thread()?;
        Ok(good)
    }

    /// The furthest saved state of a slot: its tokens, and which it is.
    pub(super) fn furthest(&self, slot: usize) -> (usize, usize) { self.slots[slot].saved.iter().enumerate().map(|(i, s)| (s.pos, i)).max().unwrap_or((0, 0)) }

    /// The saved state below `n` tokens in slot `slot`, for RAM. None: there is none that is worth it, or no room.
    fn before(&mut self, slot: usize, n: usize) -> R<Option<Before>> {
        let least = self.least();
        let Some((pos, j)) = self.slots[slot].saved.iter().enumerate().map(|(j, s)| (s.pos, j)).filter(|s| s.0 >= least && s.0 < n).max() else { return Ok(None) };
        if self.core.stage.is_some() {
            let state = std::mem::replace(&mut self.slots[slot].saved[j].ram, self.park.states.pop());
            self.slots[slot].saved[j].pos = 0;
            return Ok(state.map(|s| Before { pos, mem: Vec::new(), sums: Vec::new(), state: Some(s) }));
        }
        Ok(self.copy_out((slot, j, 0))?.map(|(mem, sums)| Before { pos, mem, sums, state: None }))
    }

    /// Slot `slot` is about to read the prompt `toks`: keep the chat that it has, if that is another one and nobody else has it.
    pub(super) fn park(&mut self, slot: usize, toks: &[u32]) -> R {
        // its KV cache is needed here for what the two have in common
        if self.resume(slot, toks) > 0 { self.come_back(slot)?; }
        let away = self.slots[slot].away.take();
        let (n, i) = self.furthest(slot);
        let chat = self.slots[slot].held[..n].to_vec();
        let has = |s: &Slot| s.held.starts_with(&chat) && s.saved.iter().any(|s| s.pos == n);
        let lost = n >= self.least() && !toks.starts_with(&chat) && !self.slots.iter().enumerate().any(|(o, s)| o != slot && has(s)) && !self.park.chats.iter().any(|c| c.toks == chat);
        if !lost {
            if let Some((mem, _)) = away { self.park.free.extend(mem); self.slots[slot].cut(0); }
            return Ok(());
        }
        // the same chat some turns ago
        for j in (0..self.park.chats.len()).rev() { if chat.starts_with(&self.park.chats[j].toks) { let c = own(self.park.chats.remove(j)); self.park.leave(c); } }
        let (gone, cards) = (away.is_some(), self.bytes_of((slot, i, n)));
        let Some((mem, sums)) = (match away { Some(a) => Some(a), None => self.copy_out((slot, i, n))? }) else { return Ok(()) };
        let state = if self.core.stage.is_some() { std::mem::replace(&mut self.slots[slot].saved[i].ram, self.park.states.pop()) } else { None };
        self.slots[slot].saved[i].pos = 0;
        let before = self.before(slot, n)?;
        if gone { self.slots[slot].cut(0); }
        let chat = Arc::new(Chat { toks: chat, mem, sums, cards, state, before });
        if let Some(s) = &mut self.shelf { s.put(&chat); }
        self.park.chats.push(chat);
        Ok(())
    }

    /// If a chat from here spares the prompt `toks` more reading than any slot does, put it into slot `slot`.
    pub(super) fn unpark(&mut self, slot: usize, toks: &[u32]) -> R {
        self.from_shelf(toks, self.in_slots(toks).max(self.park.find(toks).map_or(0, |x| x.0)))?;
        let Some((n, j)) = self.park.find(toks).filter(|x| x.0 > self.in_slots(toks)) else { return Ok(()) };
        self.slots[slot].cut(0);
        if n < self.park.chats[j].toks.len() {
            let chat = self.park.chats[j].clone();
            return self.go_back(slot, &chat, toks);
        }
        let mut chat = own(self.park.chats.remove(j));
        if chat.state.is_some() { std::mem::swap(&mut self.slots[slot].saved[0].ram, &mut chat.state); }
        if self.copy_in((slot, 0, n), &chat.mem, &chat.sums)? {
            let s = &mut self.slots[slot];
            s.held.extend_from_slice(&toks[..n]);
            s.saved[0].pos = n;
        }
        self.park.leave(chat);
        Ok(())
    }

    /// `toks` parts from `chat` behind its turn before: slot `slot` gets the KV cache and the state of that turn. The chat stays, for whoever goes on with it.
    fn go_back(&mut self, slot: usize, chat: &Chat, toks: &[u32]) -> R {
        let Some(b) = &chat.before else { return Ok(()) };
        if let Some(from) = &b.state {
            let to = match self.slots[slot].saved[0].ram.take() { Some(s) if s.len() == from.len() => s, _ => self.park.state(&self.core.gpu, from.len())? };
            // SAFETY: two allocations of one length, and nothing uses the slot
            unsafe { std::ptr::copy_nonoverlapping(from.at() as *const u8, to.at() as *mut u8, from.len()); }
            self.slots[slot].saved[0].ram = Some(to);
        }
        // the whole KV cache, and then the older state over the newer one
        if self.copy_in((slot, 0, chat.toks.len()), &chat.mem, &chat.sums)? && (b.mem.is_empty() || self.copy_in((slot, 0, 0), &b.mem, &b.sums)?) {
            let s = &mut self.slots[slot];
            s.held.extend_from_slice(&toks[..b.pos]);
            s.saved[0].pos = b.pos;
        }
        Ok(())
    }

    /// The request of slot `slot` is over. What the slot holds stays, for one that goes on with it.
    pub fn rest(&mut self, slot: usize) { self.slots[slot].idle = Some(Instant::now()); }

    /// A slot whose chat rests long enough, or that has none, with memory that the experts could have.
    pub(super) fn resting(&self) -> Option<usize> {
        self.slots.iter().position(|s| s.kv.is_some() && s.backed > 0 && s.idle.is_some_and(|t| s.held.is_empty() || t.elapsed() > REST))
    }

    /// Give the experts the memory of the KV cache of slot `slot`, whose chat rests (`resting`). RAM keeps it. The answers wait for this: a call does it, or
    /// gets one more block of the RAM that it takes.
    pub(super) fn send_away(&mut self, slot: usize) -> R {
        let (n, i) = self.furthest(slot);
        self.slots[slot].cut(n);
        if n > 0 {
            let bytes = self.blocks((slot, i, n));
            let away = match self.park.grow(&self.core.gpu, bytes, self.away()) {
                Some(false) => return Ok(()),
                Some(true) => self.copy_out((slot, i, n))?,
                None => None,
            };
            if away.is_none() { self.slots[slot].idle = None; return Ok(()); }
            self.slots[slot].away = away;
        }
        self.trim(slot, 0)
    }

    /// The other way: the slot is as if it had never been away.
    pub(super) fn come_back(&mut self, slot: usize) -> R {
        let Some((mem, sums)) = self.slots[slot].away.take() else { return Ok(()) };
        let (n, i) = self.furthest(slot);
        if !self.copy_in((slot, i, n), &mem, &sums)? { self.slots[slot].cut(0); }
        self.park.free.extend(mem);
        Ok(())
    }

    /// For batch-test: how many chats wait, and how many slots have their KV cache in RAM.
    pub fn parked(&self) -> [usize; 2] { [self.park.chats.len(), self.slots.iter().filter(|s| s.away.is_some()).count()] }

    /// For batch-test: no slot and no chat in RAM spares a prompt any reading.
    pub fn forget_all(&mut self) {
        for s in 0..self.slots.len() { self.forget(s); }
        while let Some(c) = self.park.chats.pop() { self.park.leave(own(c)); }
    }

    /// For batch-test: every chat that rests does so for long enough.
    pub fn age(&mut self) { for s in &mut self.slots { s.idle = s.idle.and_then(|t| t.checked_sub(2 * REST)); } }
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
        let chat = |toks: std::ops::Range<u32>| Arc::new(Chat { toks: toks.collect(), mem: Vec::new(), sums: Vec::new(), cards: Vec::new(), state: None, before: None });
        let p = Park { chats: vec![chat(0..512), chat(0..1024), chat(7..700)], ..Default::default() };
        let find = |toks: std::ops::Range<u32>| p.find(&toks.collect::<Vec<_>>());
        assert_eq!((find(0..5000), find(0..1087), find(0..1088)), (Some((1024, 1)), Some((512, 0)), Some((1024, 1))));
        assert_eq!((find(0..512), find(1..5000)), (None, None));
        // a chat with its turn before: a prompt that leaves it behind that turn goes on from there
        let mut c = Chat { toks: (0..1024).collect(), mem: Vec::new(), sums: Vec::new(), cards: Vec::new(), state: None, before: None };
        c.before = Some(Before { pos: 640, mem: Vec::new(), sums: Vec::new(), state: None });
        let edited: Vec<u32> = (0..800).chain(5000..5400).collect();
        assert_eq!((c.resumes(&edited), c.resumes(&(0..1088).collect::<Vec<_>>()), c.resumes(&edited[..703]), c.resumes(&(1..2000).collect::<Vec<_>>())), (Some(640), Some(1024), None, None));
    }
}
