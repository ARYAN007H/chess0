//! 4-Way Set-Associative Cache-Line-Aligned Transposition Table (64B buckets)
//! with static_eval caching, generation-aware replacement, and hardware prefetch.

use crate::types::Move;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

pub const EVAL_NONE: i16 = 32002;

/// 16-byte TT entry: 4 entries fit in exactly one 64-byte CPU cache line.
#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct TtEntry {
    pub key32: u32,
    pub mv: u16,
    pub score: i16,
    pub static_eval: i16,
    pub depth: i8,
    pub gen_bound: u8, // low 2 bits = bound, high 6 bits = age (0..63)
    pub _pad: u32,
}

#[derive(Copy, Clone, Default)]
#[repr(C, align(64))]
pub struct TtBucket {
    pub entries: [TtEntry; 4],
}

/// 524,288 buckets × 64 bytes = 32 MiB (2,097,152 entries — strictly less than TS's 48 MiB).
pub const TT_BUCKET_BITS: usize = 19;
pub const TT_BUCKETS: usize = 1 << TT_BUCKET_BITS;
pub const TT_MASK: usize = TT_BUCKETS - 1;

pub struct TranspositionTable {
    pub buckets: [TtBucket; TT_BUCKETS],
    pub age: u8,
}

impl TranspositionTable {
    pub const fn new() -> Self {
        Self {
            buckets: [TtBucket {
                entries: [TtEntry {
                    key32: 0,
                    mv: 0,
                    score: 0,
                    static_eval: EVAL_NONE,
                    depth: 0,
                    gen_bound: 0,
                    _pad: 0,
                }; 4],
            }; TT_BUCKETS],
            age: 1,
        }
    }

    pub fn clear(&mut self) {
        for b in self.buckets.iter_mut() {
            for e in b.entries.iter_mut() {
                *e = TtEntry {
                    key32: 0,
                    mv: 0,
                    score: 0,
                    static_eval: EVAL_NONE,
                    depth: 0,
                    gen_bound: 0,
                    _pad: 0,
                };
            }
        }
        self.age = 1;
    }

    #[inline(always)]
    pub fn next_age(&mut self) {
        self.age = (self.age + 1) & 63;
        if self.age == 0 {
            self.age = 1;
        }
    }

    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let idx = (hash as usize) & TT_MASK;
            let ptr = self.buckets.as_ptr().add(idx) as *const i8;
            core::arch::x86_64::_mm_prefetch(ptr, core::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        let idx = (hash as usize) & TT_MASK;
        let key32 = (hash >> 32) as u32;
        let bucket = unsafe { self.buckets.get_unchecked(idx) };
        for i in 0..4 {
            let e = unsafe { *bucket.entries.get_unchecked(i) };
            if e.key32 == key32 && (e.gen_bound & 3) != BOUND_NONE {
                return Some(e);
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(
        &mut self,
        hash: u64,
        mv: Move,
        score: i16,
        static_eval: i16,
        depth: i8,
        bound: u8,
    ) {
        let idx = (hash as usize) & TT_MASK;
        let key32 = (hash >> 32) as u32;
        let cur_age = self.age;
        let bucket = unsafe { self.buckets.get_unchecked_mut(idx) };

        let mut replace_idx = 0usize;
        let mut worst_quality = i32::MAX;

        for i in 0..4 {
            let e = unsafe { *bucket.entries.get_unchecked(i) };
            let e_bound = e.gen_bound & 3;
            if e.key32 == key32 || e_bound == BOUND_NONE {
                replace_idx = i;
                break;
            }
            let e_age = e.gen_bound >> 2;
            let age_diff = ((cur_age.wrapping_sub(e_age)) & 63) as i32;
            let quality = (e.depth as i32) - age_diff * 4;
            if quality < worst_quality {
                worst_quality = quality;
                replace_idx = i;
            }
        }

        let slot = unsafe { bucket.entries.get_unchecked_mut(replace_idx) };
        let same_key = slot.key32 == key32 && (slot.gen_bound & 3) != BOUND_NONE;

        // Avoid overwriting deep same-key exact/lower entry with shallow fail-low unless new age
        if same_key
            && bound != BOUND_EXACT
            && (slot.gen_bound >> 2) == cur_age
            && depth < slot.depth - 3
        {
            return;
        }

        let kept_mv = if mv != Move::NULL {
            mv.0
        } else if same_key {
            slot.mv
        } else {
            0
        };

        slot.key32 = key32;
        slot.mv = kept_mv;
        slot.score = score;
        slot.static_eval = static_eval;
        slot.depth = depth;
        slot.gen_bound = (cur_age << 2) | (bound & 3);
    }
}
