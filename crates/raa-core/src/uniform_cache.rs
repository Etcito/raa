//! Skips a queue write whose bytes equal the last write to the same buffer range.
//!
//! On the web every `Queue::write_buffer` allocates JS objects (a typed-array view and the call glue), so
//! a uniform that did not change between two frames is not worth a write. The cache belongs to ONE buffer
//! that only the CPU writes through this cache: drop or reset it whenever the buffer is recreated, and never
//! share it with a buffer a GPU pass also writes.

use crate::wgpu;

/// The bytes last written to one buffer range, `offset` included in the comparison.
#[derive(Debug, Default)]
pub struct UniformCache {
    offset: u64,
    bytes: Vec<u8>,
    valid: bool,
}

impl UniformCache {
    /// An empty cache: the first write always reaches the queue.
    pub const fn new() -> Self {
        Self {
            offset: 0,
            bytes: Vec::new(),
            valid: false,
        }
    }

    /// Records `bytes` at `offset` and returns whether they differ from the last recorded write. The first
    /// call, a changed offset or length, and any changed byte return true. Allocates only when `bytes` grows.
    pub fn changed(&mut self, offset: u64, bytes: &[u8]) -> bool {
        if self.valid && self.offset == offset && self.bytes == bytes {
            return false;
        }
        self.offset = offset;
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        self.valid = true;
        true
    }

    /// Forgets the last write, so the next one reaches the queue (after the buffer was recreated or
    /// rewritten by something else).
    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    /// `queue.write_buffer(buffer, offset, bytes)` unless the same bytes are already there; returns whether it wrote.
    pub fn write(
        &mut self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        offset: u64,
        bytes: &[u8],
    ) -> bool {
        let changed = self.changed(offset, bytes);
        if changed {
            queue.write_buffer(buffer, offset, bytes);
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_write_and_every_change_pass_and_repeats_are_skipped() {
        let mut cache = UniformCache::new();
        assert!(cache.changed(0, &[1, 2, 3, 4]));
        assert!(!cache.changed(0, &[1, 2, 3, 4]));
        assert!(cache.changed(0, &[1, 2, 3, 5]));
        assert!(!cache.changed(0, &[1, 2, 3, 5]));
        assert!(cache.changed(4, &[1, 2, 3, 5]), "another offset is a write");
        assert!(cache.changed(4, &[1, 2, 3]), "another length is a write");
        assert!(cache.changed(4, &[]) && !cache.changed(4, &[]));
    }

    #[test]
    fn invalidate_makes_the_next_identical_write_pass() {
        let mut cache = UniformCache::new();
        assert!(cache.changed(8, &[9; 16]));
        assert!(!cache.changed(8, &[9; 16]));
        cache.invalidate();
        assert!(cache.changed(8, &[9; 16]));
    }

    #[test]
    fn repeats_do_not_grow_the_storage() {
        let mut cache = UniformCache::new();
        cache.changed(0, &[7; 256]);
        let capacity = cache.bytes.capacity();
        for i in 0..50u8 {
            cache.changed(0, &[i; 256]);
        }
        assert_eq!(cache.bytes.capacity(), capacity);
    }
}
