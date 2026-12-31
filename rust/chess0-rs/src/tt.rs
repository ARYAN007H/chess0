//! 5-Way Set-Associative Cache-Line-Aligned Transposition Table (64B buckets)
//! - 100% all-zero initial state -> lives in .bss (0 bytes in .wasm binary!)
//! - 12-byte TtEntry × 5 + 4B pad = 64B cache line (2,621,440 entries in 32 MiB)
//! - Static eval caching via HAS_EVAL_BIT in gen_bound + x86_64 hardware prefetch

use crate::types::Move;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

pub const BOUND_MASK: u8 = 3;
pub const HAS_EVAL_BIT: u8 = 4;
pub const AGE_SHIFT: u8 = 3;
pub const AGE_MASK: u8 = 31;

/// 12-byte TT entry: 5 entries + 4B pad fit in exactly one 64-byte CPU cache line.
#[derive(Copy, Clone, Default)]
#[repr(C)]
pub struct TtEntry {
    pub key32: u32,
    pub mv: u16,
    pub score: i16,
    pub static_eval: i16,
    pub depth: i8,
    pub gen_bound: u8, // bits 0..1 = bound, bit 2 = has_eval, bits 3..7 = age (1..31)
}

impl TtEntry {
    #[inline(always)]
    pub const fn bound(self) -> u8 {
        self.gen_bound & BOUND_MASK
    }

    #[inline(always)]
    pub const fn has_eval(self) -> bool {
        (self.gen_bound & HAS_EVAL_BIT) != 0
    }

    #[inline(always)]
    pub const fn age(self) -> u8 {
        self.gen_bound >> AGE_SHIFT
    }
}

#[derive(Copy, Clone, Default)]
#[repr(C, align(64))]
pub struct TtBucket {
    pub entries: [TtEntry; 5],
    pub _pad: u32,
}

/// 524,288 buckets × 64 bytes = 32 MiB (2,621,440 entries).
pub const TT_BUCKET_BITS: usize = 19;
pub const TT_BUCKETS: usize = 1 << TT_BUCKET_BITS;
pub const TT_MASK: usize = TT_BUCKETS - 1;

pub struct TranspositionTable {
    pub buckets: [TtBucket; TT_BUCKETS],
    pub age: u8,
}

impl TranspositionTable {
    /// Strict all-zero const initializer so the entire 32 MiB table lives in .bss.
    pub const fn zeroed() -> Self {
        Self {
            buckets: [TtBucket {
                entries: [TtEntry {
                    key32: 0,
                    mv: 0,
                    score: 0,
                    static_eval: 0,
                    depth: 0,
                    gen_bound: 0,
                }; 5],
                _pad: 0,
            }; TT_BUCKETS],
            age: 0,
        }
    }

    pub fn clear(&mut self) {
        unsafe {
            core::ptr::write_bytes(self.buckets.as_mut_ptr(), 0, TT_BUCKETS);
        }
        self.age = 1;
    }

    #[inline(always)]
    pub fn next_age(&mut self) {
        self.age = (self.age + 1) & AGE_MASK;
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
        for i in 0..5 {
            let e = unsafe { *bucket.entries.get_unchecked(i) };
            if e.key32 == key32 && e.bound() != BOUND_NONE {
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
        has_eval: bool,
        depth: i8,
        bound: u8,
    ) {
        let idx = (hash as usize) & TT_MASK;
        let key32 = (hash >> 32) as u32;
        let cur_age = if self.age == 0 { 1 } else { self.age };
        let bucket = unsafe { self.buckets.get_unchecked_mut(idx) };

        let mut replace_idx = 0usize;
        let mut worst_quality = i32::MAX;

        for i in 0..5 {
            let e = unsafe { *bucket.entries.get_unchecked(i) };
            if e.key32 == key32 || e.bound() == BOUND_NONE {
                replace_idx = i;
                break;
            }
            let age_diff = ((cur_age.wrapping_sub(e.age())) & AGE_MASK) as i32;
            let quality = (e.depth as i32) - age_diff * 4;
            if quality < worst_quality {
                worst_quality = quality;
                replace_idx = i;
            }
        }

        let slot = unsafe { bucket.entries.get_unchecked_mut(replace_idx) };
        let same_key = slot.key32 == key32 && slot.bound() != BOUND_NONE;

        if same_key && bound != BOUND_EXACT && slot.age() == cur_age && depth < slot.depth - 3 {
            return;
        }

        let kept_mv = if mv != Move::NULL {
            mv.0
        } else if same_key {
            slot.mv
        } else {
            0
        };

        let (kept_eval, kept_has_eval) = if has_eval {
            (static_eval, true)
        } else if same_key && slot.has_eval() {
            (slot.static_eval, true)
        } else {
            (0, false)
        };

        slot.key32 = key32;
        slot.mv = kept_mv;
        slot.score = score;
        slot.static_eval = kept_eval;
        slot.depth = depth;
        slot.gen_bound = (cur_age << AGE_SHIFT)
            | (if kept_has_eval { HAS_EVAL_BIT } else { 0 })
            | (bound & BOUND_MASK);
    }
}
