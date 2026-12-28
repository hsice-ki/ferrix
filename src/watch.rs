//! Weights that stay in RAM for days: a bit of them can change there (issue #117). Each part has a sum from when it was read. A thread checks one part after the
//! other, slowly, and has a wrong one read from the file again. The answers of the minutes until then may be off by what the bit is worth.
use crate::disk::{Direct, Pages};
use crate::gpu::R;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{mpsc, Arc};
use std::time::Duration;

/// Weights in RAM.
pub trait Kept: Send + Sync {
    /// How many parts are checked by themselves.
    fn parts(&self) -> usize;
    /// Check part `i`, and repair it if it is wrong: true.
    fn check(&self, i: usize) -> R<bool>;
}

/// The time between two parts, which are 1 to 2 MiB: 24 GiB take 4 minutes, and a CPU core and the RAM are busy with it for 2% of the time or less.
const REST: Duration = Duration::from_millis(15);

/// The thread that checks. It ends when this goes.
pub struct Watch { stop: Option<mpsc::Sender<()>>, thread: Option<std::thread::JoinHandle<()>> }

impl Watch {
    pub fn over(all: Vec<Arc<dyn Kept>>) -> R<Self> {
        let (stop, stopped) = mpsc::channel();
        let thread = std::thread::Builder::new().name("RAM checks".into()).spawn(move || {
            if all.iter().all(|k| k.parts() == 0) { return; }
            loop {
                for k in &all {
                    for i in 0..k.parts() {
                        if stopped.recv_timeout(REST) != Err(mpsc::RecvTimeoutError::Timeout) { return; }
                        if let Err(e) = k.check(i) { eprintln!("ferrix: weights in RAM are wrong and stay so: {e}"); }
                    }
                }
            }
        })?;
        Ok(Self { stop: Some(stop), thread: Some(thread) })
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.stop.take();
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

/// Bytes of a file in RAM, as they are there.
pub struct InRam { words: Vec<AtomicU32>, sums: Vec<u64>, file: Direct, at: u64 }

/// Bytes with a sum of their own.
const PART: usize = 1 << 20;

impl InRam {
    /// `from`, which `path` has from byte `at` on: a multiple of 4 bytes. `done` gets each piece that is copied.
    pub fn of(from: &[u8], (path, at): (&Path, u64), done: impl Fn(&[u8]) + Sync) -> R<Self> {
        const PIECE: usize = 64 * PART;
        if from.len() % 4 != 0 { return Err("weights in RAM must be whole words".into()); }
        let (mut words, mut sums) = (vec![0u32; from.len() / 4], vec![0; from.len().div_ceil(PART)]);
        let todo = std::sync::Mutex::new(words.chunks_mut(PIECE / 4).zip(sums.chunks_mut(PIECE / PART)).zip(from.chunks(PIECE)));
        let next = || todo.lock().unwrap().next();
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| while let Some(((to, sums), from)) = next() {
                for ((to, sum), from) in to.chunks_mut(PART / 4).zip(sums).zip(from.chunks(PART)) {
                    for (to, b) in to.iter_mut().zip(from.chunks_exact(4)) { *to = u32::from_le_bytes([b[0], b[1], b[2], b[3]]); }
                    *sum = sum_of(to.iter().copied());
                }
                done(from);
            });
        });
        let mut words = std::mem::ManuallyDrop::new(words);
        // SAFETY: the same allocation; an AtomicU32 is as large as a u32 and lies as it does
        let words = unsafe { Vec::from_raw_parts(words.as_mut_ptr() as *mut AtomicU32, words.len(), words.capacity()) };
        Ok(Self { words, sums, file: Direct::open(path)?, at })
    }

    pub fn len(&self) -> usize { self.words.len() * 4 }

    /// The words from byte `at` on.
    pub fn from(&self, at: usize, n: usize) -> impl Iterator<Item = u32> + '_ { self.words[at / 4..at / 4 + n].iter().map(|w| w.load(Relaxed)) }

    /// Change a bit of word `i`.
    #[cfg(test)]
    pub fn flip(&self, i: usize) { self.words[i].fetch_xor(1 << 9, Relaxed); }
}

fn sum_of(words: impl Iterator<Item = u32>) -> u64 { words.enumerate().fold(0u64, |s, (i, w)| s.wrapping_add(u64::from(w).wrapping_mul(2 * i as u64 + 1))) }

impl Kept for InRam {
    fn parts(&self) -> usize { self.sums.len() }

    fn check(&self, i: usize) -> R<bool> {
        let part = &self.words[i * PART / 4..((i + 1) * PART / 4).min(self.words.len())];
        if sum_of(part.iter().map(|w| w.load(Relaxed))) == self.sums[i] { return Ok(false); }
        let mut buf = Pages::new(PART);
        let from = self.file.read(self.at + (i * PART) as u64, part.len() * 4, &mut buf)?;
        let right = || from.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        if sum_of(right()) != self.sums[i] { return Err("RAM changed bytes of a table, and the file has others than at its first read".into()); }
        for (w, x) in part.iter().zip(right()) { if w.load(Relaxed) != x { w.store(x, Relaxed); } }
        eprintln!("ferrix: RAM had changed bytes of a table; they are read from the file again");
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_bit_is_read_again() {
        let data: Vec<u8> = (0..100 + 2 * PART + 12).map(|i| (i * 31 + i / 251) as u8).collect();
        let path = std::env::temp_dir().join(format!("ferrix-copy-{}", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        let c = InRam::of(&data[100..], (&path, 100), |_| {}).unwrap();
        let all = |c: &InRam| c.from(0, c.len() / 4).flat_map(u32::to_le_bytes).collect::<Vec<u8>>();
        assert_eq!((c.parts(), all(&c) == data[100..]), (3, true));
        for word in [5, PART / 4, c.len() / 4 - 1] {
            c.flip(word);
            assert!(all(&c) != data[100..]);
            let wrong: Vec<usize> = (0..3).filter(|&i| c.check(i).unwrap()).collect();
            assert_eq!((wrong, all(&c) == data[100..]), (vec![word * 4 / PART], true));
        }
        // a file that has changed since cannot help
        std::fs::write(&path, vec![0; data.len()]).unwrap();
        c.flip(5);
        assert!(c.check(0).is_err());
        drop(c);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_watch_repairs_and_ends() {
        let path = std::env::temp_dir().join(format!("ferrix-watch-{}", std::process::id()));
        std::fs::write(&path, [7; 64]).unwrap();
        let c = Arc::new(InRam::of(&[7; 64], (&path, 0), |_| {}).unwrap());
        c.flip(3);
        let w = Watch::over(vec![c.clone()]).unwrap();
        for _ in 0..500 { if c.from(12, 1).next() == Some(0x0707_0707) { break; } std::thread::sleep(REST); }
        assert_eq!(c.from(12, 1).next(), Some(0x0707_0707));
        drop(w);
        std::fs::remove_file(path).unwrap();
    }
}
