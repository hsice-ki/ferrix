//! For experts that RAM has no room for (`--expert-ram`, moe.rs): reads from the model file past the page cache, and which expert has which frame of RAM.
use std::{alloc::Layout, fs, io, path::Path};

/// Offset, length and memory of a read past the page cache are multiples of this.
const PAGE: usize = 4096;

/// Memory for the reads of one thread.
pub struct Pages { at: *mut u8, layout: Layout }
impl Pages {
    /// For reads of up to `bytes` bytes from any offset.
    pub fn new(bytes: usize) -> Self {
        let layout = Layout::from_size_align(bytes.next_multiple_of(PAGE) + PAGE, PAGE).expect("a size that fits");
        // SAFETY: the size is not 0
        let at = unsafe { std::alloc::alloc_zeroed(layout) };
        if at.is_null() { std::alloc::handle_alloc_error(layout); }
        Self { at, layout }
    }
    fn all(&mut self) -> &mut [u8] {
        // SAFETY: the allocation, which only this struct points to
        unsafe { std::slice::from_raw_parts_mut(self.at, self.layout.size()) }
    }
}
impl Drop for Pages {
    // SAFETY: allocated with this layout
    fn drop(&mut self) { unsafe { std::alloc::dealloc(self.at, self.layout); } }
}

/// A file that is read past the page cache, where the system can: that would hold second copies in the RAM that is short.
pub struct Direct(fs::File);
impl Direct {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut how = fs::OpenOptions::new();
        how.read(true);
        // O_DIRECT, FILE_FLAG_NO_BUFFERING; some file systems refuse it
        #[cfg(target_os = "linux")]
        let direct = std::os::unix::fs::OpenOptionsExt::custom_flags(&mut how.clone(), if cfg!(target_arch = "aarch64") { 0o200_000 } else { 0o40_000 }).open(path);
        #[cfg(windows)]
        let direct = std::os::windows::fs::OpenOptionsExt::custom_flags(&mut how.clone(), 0x2000_0000).open(path);
        #[cfg(any(target_os = "linux", windows))]
        if let Ok(f) = direct { return Ok(Self(f)); }
        Ok(Self(how.open(path)?))
    }

    /// `bytes` bytes from `at` on.
    pub fn read<'a>(&self, at: u64, bytes: usize, buf: &'a mut Pages) -> io::Result<&'a [u8]> {
        let skip = (at % PAGE as u64) as usize;
        let (from, end, buf) = (at - skip as u64, (skip + bytes).next_multiple_of(PAGE), buf.all());
        let mut have = 0;
        while have < skip + bytes {
            #[cfg(unix)]
            let got = std::os::unix::fs::FileExt::read_at(&self.0, &mut buf[have..end], from + have as u64);
            #[cfg(windows)]
            let got = std::os::windows::fs::FileExt::seek_read(&self.0, &mut buf[have..end], from + have as u64);
            match got {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => have += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(&buf[skip..skip + bytes])
    }
}

/// Which experts of a layer have a frame of RAM.
pub struct Frames {
    of: Vec<Option<usize>>,
    who: Vec<Option<usize>>,
    /// parts of the frame's expert that are still to be read, and the sum of those that are there
    left: Vec<usize>,
    sum: Vec<u64>,
    /// users of the frame: it keeps its expert until they are gone
    pins: Vec<u32>,
}
impl Frames {
    pub fn new(experts: usize, frames: usize) -> Self { Self { of: vec![None; experts], who: vec![None; frames], left: vec![0; frames], sum: vec![0; frames], pins: vec![0; frames] } }

    pub fn len(&self) -> usize { self.who.len() }

    /// Whether `id` is in RAM; not while it is being read.
    pub fn has(&self, id: usize) -> bool { self.of[id].is_some_and(|f| self.left[f] == 0) }

    /// A frame for `id`, which comes in `parts` parts: the one whose expert is worth least, if that is less than `id` is worth. None also if it has one.
    pub fn give(&mut self, id: usize, parts: usize, worth: &[f64]) -> Option<usize> {
        let f = self.lend(id, worth)?;
        self.pins[f] = 0;
        (self.who[f], self.of[id], self.left[f], self.sum[f]) = (Some(id), Some(f), parts, 0);
        Some(f)
    }

    /// `give` for a copy of `id` from a card, until `keep`. Meanwhile `id` is not on its way for anybody: who needs it has it read from the file. Waiting for
    /// this copy could be for ever, because the card may be waiting for the one who waits.
    pub fn lend(&mut self, id: usize, worth: &[f64]) -> Option<usize> {
        if self.of[id].is_some() { return None; }
        let of = |f: usize| self.who[f].map_or(f64::NEG_INFINITY, |x| worth[x]);
        let f = (0..self.who.len()).filter(|&f| self.pins[f] == 0 && self.left[f] == 0).min_by(|&a, &b| of(a).total_cmp(&of(b))).filter(|&f| of(f) < worth[id])?;
        if let Some(old) = self.who[f].take() { self.of[old] = None; }
        self.pins[f] = 1;
        Some(f)
    }
    /// The copy into the lent frame `f` is over. True: `id` is in RAM there from now on; not if the copy is bad or `id` came another way.
    pub fn keep(&mut self, f: usize, id: usize, good: bool) -> bool {
        self.pins[f] = 0;
        let new = good && self.of[id].is_none();
        if new { (self.who[f], self.of[id]) = (Some(id), Some(f)); }
        new
    }

    /// A part with this sum is there. The sum of all of them, once they are.
    pub fn part(&mut self, f: usize, sum: u64) -> Option<u64> {
        self.left[f] -= 1;
        self.sum[f] = self.sum[f].wrapping_add(sum);
        (self.left[f] == 0).then_some(self.sum[f])
    }

    /// The expert of frame `f` arrived wrong.
    pub fn drop(&mut self, f: usize) { if let Some(id) = self.who[f].take() { self.of[id] = None; } }

    /// Keep `id` in RAM until `release`. False: it is not there.
    pub fn hold(&mut self, id: usize) -> bool {
        let there = self.has(id);
        if there { self.pins[self.of[id].unwrap()] += 1; }
        there
    }
    /// `hold` for a copy to a card, which can take a while: these keep at most a quarter of the frames.
    pub fn hold_long(&mut self, id: usize) -> bool { self.pins.iter().filter(|&&p| p > 0).count() < self.who.len() / 4 && self.hold(id) }
    pub fn release(&mut self, id: usize) { self.pins[self.of[id].expect("a frame that is held")] -= 1; }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_any_offset() {
        let path = std::env::temp_dir().join(format!("ferrix-disk-{}", std::process::id()));
        let data: Vec<u8> = (0..50_000u32).map(|i| (i * 7 + i / 256) as u8).collect();
        fs::write(&path, &data).unwrap();
        let (f, mut buf) = (Direct::open(&path).unwrap(), Pages::new(20_000));
        for (at, n) in [(0, 1), (0, 4096), (1, 4096), (4095, 2), (8192, 20_000), (30_001, 19_999)] { assert_eq!(f.read(at, n, &mut buf).unwrap(), &data[at as usize..][..n]); }
        assert!(f.read(49_999, 2, &mut buf).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn frames_go_to_the_worth() {
        let (mut f, worth) = (Frames::new(5, 2), [1.0, 2.0, 3.0, 4.0, 4.0]);
        let (a, b) = (f.give(1, 2, &worth).unwrap(), f.give(2, 1, &worth).unwrap());
        assert!(a != b && f.give(1, 2, &worth).is_none() && !f.has(1));
        // both are still being read
        assert!(f.give(3, 1, &worth).is_none());
        assert_eq!((f.part(a, 5), f.part(a, 6), f.part(b, 1)), (None, Some(11), Some(1)));
        // less than all that are there; then the least of them, but not while someone uses it
        assert!(f.give(0, 1, &worth).is_none() && f.hold(1));
        assert_eq!(f.give(3, 1, &worth), Some(b));
        assert_eq!((f.has(2), f.part(b, 0), f.has(3)), (false, Some(0), true));
        assert!(f.give(4, 1, &worth).is_none());
        f.release(1);
        assert_eq!(f.give(4, 1, &worth), Some(a));
        f.part(a, 0);
        f.drop(a);
        assert!(!f.has(4) && !f.hold(4) && f.hold(3));
    }

    #[test]
    fn nobody_waits_for_a_copy_from_a_card() {
        let (mut f, worth) = (Frames::new(3, 2), [1.0, 2.0, 3.0]);
        // expert 2 is wanted while it is copied back: it gets a frame of its own at once, and the copy is not needed any more
        let a = f.lend(2, &worth).unwrap();
        let b = f.give(2, 1, &worth).unwrap();
        assert!(a != b && !f.has(2) && f.give(1, 1, &worth).is_none());
        assert_eq!((f.part(b, 7), f.keep(a, 2, true), f.has(2)), (Some(7), false, true));
        // nobody wants expert 1 meanwhile
        assert_eq!(f.lend(1, &worth), Some(a));
        assert_eq!((f.has(1), f.keep(a, 1, true), f.hold(1)), (false, true, true));
        f.release(1);
        // a bad copy leaves the frame empty
        assert_eq!(f.lend(0, &worth), None);
        f.drop(a);
        assert_eq!((f.lend(0, &worth), f.keep(a, 0, false), f.has(0), f.give(1, 1, &worth)), (Some(a), false, false, Some(a)));
    }
}
