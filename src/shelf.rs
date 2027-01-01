//! Chats in files (`serve --chats DIR`): after a restart of the server whoever goes on with one reads only what is new. A file has what a chat in RAM has
//! (park.rs), so the card finds a part that changed on the way, and the chat is read again. Chats go there when they lose their slot, and those in slots once the
//! server has nothing to do. All files together take at most half of the space that would be free without them, and the one that nobody used for longest goes first.
use super::*;
use park::{Chat, BLOCK};
use std::{fs, io::{Read, Write}, path::{Path, PathBuf}, sync::{mpsc, Arc}, time::SystemTime};

const MAGIC: u64 = u64::from_le_bytes(*b"ferrix-1");
/// Bytes for all files where the system does not tell how much space is free.
const UNKNOWN: u64 = 10 << 30;

/// A chat to write, where to, and the files of the same chat some turns ago.
struct Job { chat: Arc<Chat>, path: PathBuf, old: Vec<PathBuf> }

pub struct Shelf {
    /// tokens and file of each chat of this model, cards and kernels
    chats: Vec<(Vec<u32>, PathBuf)>,
    dir: PathBuf,
    key: String,
    /// None: the last job has been given
    todo: Option<mpsc::Sender<Job>>,
    writer: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Shelf {
    fn drop(&mut self) {
        self.todo = None;
        if let Some(w) = self.writer.take() { let _ = w.join(); }
    }
}

fn hash(words: impl Iterator<Item = u64>) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for w in words { h.write_u64(w); }
    h.finish()
}

/// What stands in front of the bytes of a chat: its tokens, the sums of its parts, their bytes on each card, and those of the state.
#[derive(Debug, PartialEq)]
struct Head { toks: Vec<u32>, sums: Vec<u64>, cards: Vec<usize>, state: usize }

impl Head {
    fn write(&self) -> Vec<u8> {
        let words = [self.toks.len(), self.sums.len(), self.cards.len(), self.state].into_iter().map(|x| x as u64)
            .chain(self.toks.iter().map(|&t| u64::from(t))).chain(self.sums.iter().copied()).chain(self.cards.iter().map(|&c| c as u64));
        let words: Vec<u64> = words.collect();
        [MAGIC, hash(words.iter().copied())].into_iter().chain(words).flat_map(u64::to_le_bytes).collect()
    }

    /// None: no such file, or one that changed.
    fn read(from: &mut impl Read) -> Option<Self> {
        let mut words = |n: usize| -> Option<Vec<u64>> {
            let mut all = vec![0u8; n.checked_mul(8).filter(|&n| n < 1 << 30)?];
            from.read_exact(&mut all).ok()?;
            Some(all.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let head = words(6)?;
        let [n, sums, cards, state] = [2, 3, 4, 5].map(|i| usize::try_from(head[i]).unwrap_or(usize::MAX));
        let rest = words(n.checked_add(sums)?.checked_add(cards)?)?;
        if head[0] != MAGIC || head[1] != hash(head[2..].iter().chain(&rest).copied()) { return None; }
        Some(Self { toks: rest[..n].iter().map(|&t| t as u32).collect(), sums: rest[n..n + sums].to_vec(), cards: rest[n + sums..].iter().map(|&c| c as usize).collect(), state })
    }
}

/// Where the bytes of each card lie in `blocks` blocks: the block, and how many of its bytes.
fn filled(cards: &[usize]) -> Vec<(usize, usize)> {
    let mut at = 0;
    cards.iter().flat_map(|&bytes| {
        let first = at;
        at += bytes.div_ceil(BLOCK);
        (first..at).map(move |b| (b, (bytes - (b - first) * BLOCK).min(BLOCK)))
    }).collect()
}

/// Bytes that a user may still write to the disk of `dir`.
fn space(dir: &Path) -> Option<u64> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        unsafe extern "C" { fn statvfs(path: *const std::ffi::c_char, to: *mut u64) -> i32; }
        let path = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
        // the struct is 112 bytes: block size, unit, blocks, free ones, and those that are free for everybody, then what is not needed here
        let mut to = [0u64; 32];
        // SAFETY: a string that ends with 0, and more room than the struct takes
        if unsafe { statvfs(path.as_ptr(), to.as_mut_ptr()) } == 0 { return Some(to[1] * to[4]); }
    }
    let _ = dir;
    None
}

/// All chats in `dir`: file, bytes and last use, the oldest use first.
fn files(dir: &Path) -> Vec<(PathBuf, u64, SystemTime)> {
    let mut all: Vec<_> = fs::read_dir(dir).into_iter().flatten().filter_map(|f| {
        let (path, meta) = (f.as_ref().ok()?.path(), f.as_ref().ok()?.metadata().ok()?);
        (path.extension()? == "chat").then_some((path, meta.len(), meta.modified().ok()?))
    }).collect();
    all.sort_by_key(|f| f.2);
    all
}

/// Which files go so that `new` bytes fit: all of them together may take half of what is free without them. None: it does not fit at all.
fn going(sizes: &[u64], new: u64, free: Option<u64>) -> Option<usize> {
    let all: u64 = sizes.iter().sum();
    let most = free.map_or(UNKNOWN, |f| (all + f) / 2);
    let mut left = all;
    (0..=sizes.len()).find(|&n| { if n > 0 { left -= sizes[n - 1]; } left + new <= most })
}

impl Job {
    fn run(&self, dir: &Path) -> std::io::Result<()> {
        for p in &self.old { let _ = fs::remove_file(p); }
        let c = &*self.chat;
        let head = Head { toks: c.toks.clone(), sums: c.sums.clone(), cards: c.cards.clone(), state: c.state.as_ref().map_or(0, HostMem::len) }.write();
        let bytes = (head.len() + c.cards.iter().sum::<usize>() + c.state.as_ref().map_or(0, HostMem::len)) as u64;
        let there = files(dir);
        let Some(n) = going(&there.iter().map(|f| f.1).collect::<Vec<_>>(), bytes, space(dir)) else { return Ok(()) };
        for f in &there[..n] { let _ = fs::remove_file(&f.0); }
        let new = self.path.with_extension("tmp");
        let mut how = fs::OpenOptions::new();
        how.write(true).create(true).truncate(true);
        // what people wrote is nobody else's business
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut how, 0o600);
        let mut f = how.open(&new)?;
        let all = (|| {
            f.write_all(&head)?;
            // SAFETY: the chat lives as long as this job, and nobody writes to it
            let of = |m: &HostMem, n: usize| unsafe { std::slice::from_raw_parts(m.at() as *const u8, n) };
            for (b, n) in filled(&c.cards) { f.write_all(of(&c.mem[b], n))?; }
            if let Some(s) = &c.state { f.write_all(of(s, s.len()))?; }
            f.sync_all()?;
            fs::rename(&new, &self.path)
        })();
        if all.is_err() { let _ = fs::remove_file(&new); }
        all
    }
}

impl Shelf {
    /// `key`: chats of another model, other cards or other kernels have another one.
    fn open(dir: &Path, key: String) -> R<Self> {
        fs::create_dir_all(dir).map_err(|e| format!("--chats {}: {e}", dir.display()))?;
        let mut chats = Vec::new();
        for f in fs::read_dir(dir).map_err(|e| format!("--chats {}: {e}", dir.display()))? {
            let path = f?.path();
            if !path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&key)) { continue; }
            // one that was being written when the server stopped
            if path.extension().is_some_and(|x| x == "tmp") { let _ = fs::remove_file(&path); continue; }
            if let Some(h) = fs::File::open(&path).ok().and_then(|f| Head::read(&mut std::io::BufReader::new(f))) { chats.push((h.toks, path)); }
        }
        let (todo, jobs) = mpsc::channel::<Job>();
        let to = dir.to_path_buf();
        let writer = std::thread::Builder::new().name("chats".into()).spawn(move || {
            for j in jobs { if let Err(e) = j.run(&to) { eprintln!("ferrix: a chat could not be written to {}: {e}", to.display()); } }
        })?;
        Ok(Self { chats, dir: dir.to_path_buf(), key, todo: Some(todo), writer: Some(writer) })
    }

    /// Whether nothing is left to do for the chat `toks`. One with pictures gets no file: their numbers mean something else after a restart.
    pub(super) fn has(&self, toks: &[u32]) -> bool { toks.iter().any(|&t| crate::picture::of_token(t).is_some()) || self.chats.iter().any(|c| c.0 == toks) }

    /// As Park::find.
    pub(super) fn find(&self, toks: &[u32]) -> Option<(usize, usize)> {
        self.chats.iter().enumerate().filter(|(_, c)| c.0.len() + CHUNK_STEP <= toks.len() && toks.starts_with(&c.0)).map(|(i, c)| (c.0.len(), i)).max()
    }

    /// Have `chat` written, in the place of the same one some turns ago.
    pub(super) fn put(&mut self, chat: &Arc<Chat>) {
        if self.has(&chat.toks) { return; }
        let path = self.dir.join(format!("{}-{:016x}.chat", self.key, hash(chat.toks.iter().map(|&t| u64::from(t)))));
        let (old, keep) = std::mem::take(&mut self.chats).into_iter().partition::<Vec<_>, _>(|c| chat.toks.starts_with(&c.0));
        self.chats = keep;
        self.chats.push((chat.toks.clone(), path.clone()));
        if let Some(t) = &self.todo { let _ = t.send(Job { chat: chat.clone(), path, old: old.into_iter().map(|c| c.1).collect() }); }
    }
}

impl Engine {
    /// Keep chats in files in `dir` from here on, and take those of `model` that are there.
    pub fn keep_chats(&mut self, dir: &Path, model: &Path) -> R {
        let mut words = Vec::new();
        let model = fs::canonicalize(model)?;
        let of = |p: &Path| -> R<[u64; 2]> { let m = fs::metadata(p)?; Ok([m.len(), m.modified()?.duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)]) };
        words.extend(model.as_os_str().as_encoded_bytes().iter().map(|&b| u64::from(b)));
        if model.is_dir() {
            let mut all: Vec<_> = fs::read_dir(&model)?.filter_map(|f| Some(f.ok()?.path())).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
            all.sort();
            for p in all { words.extend(of(&p)?); }
        } else {
            words.extend(of(&model)?);
        }
        for (_, code) in crate::gpu::CUBINS { words.extend(code.chunks(8).map(|b| b.iter().fold(0, |w, &x| w << 8 | u64::from(x)))); }
        for e in self.parts() {
            let c = &e.core.cfg;
            words.extend(e.core.gpu.info.name.bytes().map(u64::from));
            words.extend([c.from, c.layers, c.kv_heads, c.first_kv(), c.lin_heads, c.first_head()].map(|x| x as u64));
        }
        let shelf = Shelf::open(dir, format!("{:016x}", hash(words.into_iter())))?;
        eprintln!("ferrix: chats are kept in {}, and {} of this model are there", dir.display(), shelf.chats.len());
        self.shelf = Some(shelf);
        Ok(())
    }

    /// Bring the chat that spares the prompt `toks` more reading than `least` tokens from its file to the others in RAM.
    pub(super) fn from_shelf(&mut self, toks: &[u32], least: usize) -> R {
        let Some((_, i)) = self.shelf.as_ref().and_then(|s| s.find(toks)).filter(|x| x.0 > least) else { return Ok(()) };
        let path = self.shelf.as_ref().unwrap().chats[i].1.clone();
        match self.load_chat(&path)? {
            Some(c) => { self.park.add(Arc::new(c)); let _ = fs::File::options().append(true).open(&path).and_then(|f| f.set_modified(SystemTime::now())); }
            // gone, or changed
            None => { self.shelf.as_mut().unwrap().chats.remove(i); }
        }
        Ok(())
    }

    fn load_chat(&mut self, path: &Path) -> R<Option<Chat>> {
        let Ok(f) = fs::File::open(path) else { return Ok(None) };
        let mut f = std::io::BufReader::with_capacity(1 << 20, f);
        let Some(Head { toks, sums, cards, state }) = Head::read(&mut f) else { return Ok(None) };
        let blocks: usize = cards.iter().map(|b| b.div_ceil(BLOCK)).sum();
        let Some(mem) = self.blocks_for(blocks * BLOCK) else { return Ok(None) };
        let state = if state > 0 { Some(self.park.state(&self.core.gpu, state)?) } else { None };
        // SAFETY: memory that only this function knows
        let of = |m: &HostMem, n: usize| unsafe { std::slice::from_raw_parts_mut(m.at() as *mut u8, n) };
        let mut good = filled(&cards).into_iter().all(|(b, n)| f.read_exact(of(&mem[b], n)).is_ok());
        if let Some(s) = &state { good = good && f.read_exact(of(s, s.len())).is_ok(); }
        let chat = Chat { toks, mem, sums, cards, state, before: None };
        if !good { self.park.leave(chat); return Ok(None); }
        Ok(Some(chat))
    }

    /// The slot with a chat that is worth a file and has none.
    fn unshelved(&self) -> Option<usize> {
        let s = self.shelf.as_ref()?;
        (0..self.slots.len()).find(|&i| { let n = self.furthest(i).0; n >= self.least() && !s.has(&self.slots[i].held[..n]) })
    }

    /// Whether `shelve` has something to do, now or soon.
    pub fn to_shelve(&self) -> bool { self.unshelved().is_some() }

    /// Nothing runs: write the chat of a slot to its file. RAM keeps it too, until the memory is needed.
    pub fn shelve(&mut self) -> R {
        let Some(slot) = self.unshelved() else { return Ok(()) };
        self.come_back(slot)?;
        let (n, i) = self.furthest(slot);
        if n == 0 { return Ok(()); }
        let toks = self.slots[slot].held[..n].to_vec();
        if let Some(c) = self.park.with(&toks) { self.shelf.as_mut().unwrap().put(&c); return Ok(()); }
        let Some((mem, sums)) = self.copy_out((slot, i, n))? else { self.shelf = None; eprintln!("ferrix: no RAM to write chats to files"); return Ok(()) };
        let state = match &self.slots[slot].saved[i].ram {
            Some(from) => {
                let to = self.park.state(&self.core.gpu, from.len())?;
                // SAFETY: two allocations of one length, and nothing runs
                unsafe { std::ptr::copy_nonoverlapping(from.at() as *const u8, to.at() as *mut u8, from.len()); }
                Some(to)
            }
            None => None,
        };
        let c = Arc::new(Chat { toks, mem, sums, cards: self.bytes_of((slot, i, n)), state, before: None });
        self.park.add(c.clone());
        self.shelf.as_mut().unwrap().put(&c);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_is_read_back_or_not_at_all() {
        let h = Head { toks: (5..700).collect(), sums: vec![1, u64::MAX], cards: vec![3 * BLOCK + 5, 7], state: 12 };
        let all = h.write();
        assert_eq!(Head::read(&mut &all[..]), Some(h));
        for at in [0, 9, 17, 100, all.len() - 1] {
            let mut bad = all.clone();
            bad[at] ^= 4;
            assert_eq!(Head::read(&mut &bad[..]), None, "byte {at}");
        }
        assert_eq!(Head::read(&mut &all[..all.len() - 1]), None);
    }

    #[test]
    fn each_card_begins_with_a_block() {
        assert_eq!(filled(&[2 * BLOCK + 5, 7]), [(0, BLOCK), (1, BLOCK), (2, 5), (3, 7)]);
        assert_eq!(filled(&[BLOCK]), [(0, BLOCK)]);
    }

    #[test]
    fn the_oldest_files_make_room() {
        // 60 used and 40 free: 50 for all
        assert_eq!((going(&[20, 20, 20], 10, Some(40)), going(&[20, 20, 20], 30, Some(40)), going(&[20, 20, 20], 60, Some(40))), (Some(1), Some(2), None));
        assert_eq!((going(&[], 5, Some(10)), going(&[], 6, Some(10)), going(&[], 6, None)), (Some(0), None, Some(0)));
    }
}
