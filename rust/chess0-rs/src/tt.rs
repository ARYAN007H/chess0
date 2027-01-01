//! Lockless 4-way XOR-keyed transposition table (64-byte buckets).
//! - 100% all-zero initial state -> lives in .bss (0 bytes in .wasm binary!)
//! - TtSlot = key_xor:u64 + data:u64 (16B); 4 slots = exact 64B cache line
//! - 524,288 buckets × 4 entries = 2,097,152 entries = exact 32 MiB
//! - Stockfish-style XOR keying: probe is tear-safe under Relaxed races
//! - Native Lazy SMP uses AtomicU64; wasm32-unknown-unknown uses a 2×AtomicU32
//!   pair with identical layout (64-bit atomics need the wasm atomics proposal)

use crate::types::Move;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, Ordering};

#[cfg(target_has_atomic = "64")]
use core::sync::atomic::AtomicU64;
#[cfg(not(target_has_atomic = "64"))]
use core::sync::atomic::AtomicU32;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

pub const BOUND_MASK: u8 = 3;
pub const HAS_EVAL_BIT: u8 = 4;
pub const TT_PV_BIT: u8 = 8;
pub const AGE_SHIFT: u8 = 4;
pub const AGE_MASK: u8 = 15;

/// 64-bit atomic word. Native targets use `AtomicU64`; wasm32 uses two `AtomicU32`s.
#[repr(C, align(8))]
pub struct AtomicU64Word {
    #[cfg(target_has_atomic = "64")]
    inner: AtomicU64,
    #[cfg(not(target_has_atomic = "64"))]
    lo: AtomicU32,
    #[cfg(not(target_has_atomic = "64"))]
    hi: AtomicU32,
}

impl AtomicU64Word {
    #[inline(always)]
    #[allow(dead_code)]
    pub const fn new(v: u64) -> Self {
        Self {
            #[cfg(target_has_atomic = "64")]
            inner: AtomicU64::new(v),
            #[cfg(not(target_has_atomic = "64"))]
            lo: AtomicU32::new(v as u32),
            #[cfg(not(target_has_atomic = "64"))]
            hi: AtomicU32::new((v >> 32) as u32),
        }
    }

    #[inline(always)]
    pub fn load(&self, order: Ordering) -> u64 {
        #[cfg(target_has_atomic = "64")]
        {
            self.inner.load(order)
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            let lo = self.lo.load(order) as u64;
            let hi = self.hi.load(order) as u64;
            lo | (hi << 32)
        }
    }

    #[inline(always)]
    pub fn store(&self, v: u64, order: Ordering) {
        #[cfg(target_has_atomic = "64")]
        {
            self.inner.store(v, order);
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            self.lo.store(v as u32, order);
            self.hi.store((v >> 32) as u32, order);
        }
    }
}

/// 16-byte XOR-keyed slot. Empty when `data == 0`.
#[repr(C)]
pub struct TtSlot {
    pub key_xor: AtomicU64Word,
    pub data: AtomicU64Word,
}

impl TtSlot {
    #[inline(always)]
    #[allow(dead_code)]
    pub const fn zeroed() -> Self {
        Self {
            key_xor: AtomicU64Word::new(0),
            data: AtomicU64Word::new(0),
        }
    }
}

/// Unpacked TT hit returned by `probe`.
#[derive(Copy, Clone)]
pub struct TtHit {
    pub mv: u16,
    pub score: i16,
    pub static_eval: i16,
    pub depth: i8,
    pub gen_bound: u8,
}

impl TtHit {
    #[inline(always)]
    pub const fn bound(self) -> u8 {
        self.gen_bound & BOUND_MASK
    }

    #[inline(always)]
    pub const fn has_eval(self) -> bool {
        (self.gen_bound & HAS_EVAL_BIT) != 0
    }

    #[inline(always)]
    pub const fn is_pv(self) -> bool {
        (self.gen_bound & TT_PV_BIT) != 0
    }

    #[inline(always)]
    pub const fn age(self) -> u8 {
        self.gen_bound >> AGE_SHIFT
    }
}

/// Keep the old name as an alias so call sites stay readable.
pub type TtEntry = TtHit;

#[repr(C, align(64))]
pub struct TtBucket {
    pub slots: [TtSlot; 4],
}

/// 524,288 buckets × 64 bytes = 32 MiB (2,097,152 entries).
pub const TT_BUCKET_BITS: usize = 19;
pub const TT_BUCKETS: usize = 1 << TT_BUCKET_BITS;
pub const TT_MASK: usize = TT_BUCKETS - 1;
pub const TT_WAYS: usize = 4;

pub struct TranspositionTable {
    pub buckets: [TtBucket; TT_BUCKETS],
    pub age: AtomicU8,
}

#[inline(always)]
fn pack_data(mv: u16, score: i16, eval: i16, depth: i8, gen_bound: u8) -> u64 {
    (mv as u64)
        | ((score as u16 as u64) << 16)
        | ((eval as u16 as u64) << 32)
        | ((depth as u8 as u64) << 48)
        | ((gen_bound as u64) << 56)
}

#[inline(always)]
fn unpack_data(d: u64) -> TtHit {
    TtHit {
        mv: d as u16,
        score: (d >> 16) as u16 as i16,
        static_eval: (d >> 32) as u16 as i16,
        depth: (d >> 48) as u8 as i8,
        gen_bound: (d >> 56) as u8,
    }
}

impl TranspositionTable {
    /// Strict all-zero const initializer so the entire 32 MiB table lives in .bss.
    pub const fn zeroed() -> Self {
        Self {
            buckets: unsafe { MaybeUninit::<[TtBucket; TT_BUCKETS]>::zeroed().assume_init() },
            age: AtomicU8::new(0),
        }
    }

    #[inline(always)]
    fn cur_age(&self) -> u8 {
        let a = self.age.load(Ordering::Relaxed);
        if a == 0 {
            1
        } else {
            a
        }
    }

    pub fn clear(&self) {
        for bucket in self.buckets.iter() {
            for slot in bucket.slots.iter() {
                slot.key_xor.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
        }
        self.age.store(1, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        let next = self.age.fetch_add(1, Ordering::Relaxed).wrapping_add(1) & AGE_MASK;
        if next == 0 {
            self.age.store(1, Ordering::Relaxed);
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
    pub fn probe(&self, hash: u64, ply: i32) -> Option<TtHit> {
        let _ = ply;
        let idx = (hash as usize) & TT_MASK;
        let bucket = unsafe { self.buckets.get_unchecked(idx) };
        for i in 0..TT_WAYS {
            let slot = unsafe { bucket.slots.get_unchecked(i) };
            let d = slot.data.load(Ordering::Relaxed);
            let kx = slot.key_xor.load(Ordering::Relaxed);
            if d != 0 && (kx ^ d) == hash {
                return Some(unpack_data(d));
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(
        &self,
        hash: u64,
        mv: Move,
        score: i16,
        static_eval: i16,
        has_eval: bool,
        depth: i8,
        bound: u8,
        tt_pv: bool,
    ) {
        let idx = (hash as usize) & TT_MASK;
        let cur_age = self.cur_age();
        let bucket = unsafe { self.buckets.get_unchecked(idx) };

        let mut replace_idx = 0usize;
        let mut worst_quality = i32::MAX;
        let mut same_key = false;
        let mut old = TtHit {
            mv: 0,
            score: 0,
            static_eval: 0,
            depth: 0,
            gen_bound: 0,
        };

        for i in 0..TT_WAYS {
            let slot = unsafe { bucket.slots.get_unchecked(i) };
            let d = slot.data.load(Ordering::Relaxed);
            let kx = slot.key_xor.load(Ordering::Relaxed);
            let hit = unpack_data(d);
            if d == 0 || (kx ^ d) == hash {
                replace_idx = i;
                same_key = d != 0 && (kx ^ d) == hash;
                old = hit;
                break;
            }
            let age_diff = ((cur_age.wrapping_sub(hit.age())) & AGE_MASK) as i32;
            let quality = (hit.depth as i32) - age_diff * 4;
            if quality < worst_quality {
                worst_quality = quality;
                replace_idx = i;
                same_key = false;
                old = hit;
            }
        }

        if same_key && bound != BOUND_EXACT && old.age() == cur_age && depth < old.depth - 3 {
            return;
        }

        let kept_mv = if mv != Move::NULL {
            mv.0
        } else if same_key {
            old.mv
        } else {
            0
        };

        let (kept_eval, kept_has_eval) = if has_eval {
            (static_eval, true)
        } else if same_key && old.has_eval() {
            (old.static_eval, true)
        } else {
            (0, false)
        };

        let kept_pv = tt_pv || (same_key && old.is_pv());
        let gen_bound = (cur_age << AGE_SHIFT)
            | (if kept_pv { TT_PV_BIT } else { 0 })
            | (if kept_has_eval { HAS_EVAL_BIT } else { 0 })
            | (bound & BOUND_MASK);
        let d = pack_data(kept_mv, score, kept_eval, depth, gen_bound);
        let slot = unsafe { bucket.slots.get_unchecked(replace_idx) };
        slot.key_xor.store(hash ^ d, Ordering::Relaxed);
        slot.data.store(d, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let mut filled = 0usize;
        let sample = 250usize.min(TT_BUCKETS);
        for b in 0..sample {
            let bucket = unsafe { self.buckets.get_unchecked(b) };
            for i in 0..TT_WAYS {
                let d = unsafe { bucket.slots.get_unchecked(i) }
                    .data
                    .load(Ordering::Relaxed);
                if d != 0 {
                    filled += 1;
                }
            }
        }
        filled * 1000 / (sample * TT_WAYS)
    }
}

/// Shared 32 MiB lockless TT. Zero-initialized, lives in `.bss`.
pub static SHARED_TT: TranspositionTable = TranspositionTable::zeroed();
