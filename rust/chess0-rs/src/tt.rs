//! Lockless 4-way XOR-keyed transposition table (64-byte buckets).
//! - wasm32: 100% all-zero 32 MiB static table in `.bss` (0 bytes in `.wasm` binary, `no_std`).
//! - native: dynamically resizable `1..=4096 MiB` 64-byte-aligned table using Lemire fast-range
//!   indexing (`(hash as u128 * len as u128) >> 64`), zero-copy OS zero-page allocation, and
//!   lock-free `Relaxed` probe/store/prefetch for Lazy SMP (`Threads 1..=64`).
//! - TtSlot = key_xor:u64 + data:u64 (16B); 4 slots = exact 64B cache line.
//! - Stockfish-style XOR keying: probe is tear-safe under Relaxed races.

use crate::types::Move;
use core::sync::atomic::{AtomicU8, Ordering};

#[cfg(target_arch = "wasm32")]
use core::mem::MaybeUninit;

#[cfg(not(target_arch = "wasm32"))]
use core::sync::atomic::{AtomicPtr, AtomicUsize};

#[cfg(target_has_atomic = "64")]
use core::sync::atomic::AtomicU64;
#[cfg(not(target_has_atomic = "64"))]
use core::sync::atomic::AtomicU32;
#[cfg(all(feature = "wasm-smp", not(target_has_atomic = "64")))]
compile_error!("wasm-smp requires 64-bit atomics");

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

pub const BOUND_MASK: u8 = 3;
pub const HAS_EVAL_BIT: u8 = 4;
pub const TT_PV_BIT: u8 = 8;
pub const AGE_SHIFT: u8 = 4;
pub const AGE_MASK: u8 = 15;

pub const TT_WAYS: usize = 4;
pub const DEFAULT_HASH_MB: usize = 32;
pub const MAX_HASH_MB: usize = 4096;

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

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
pub const TT_BUCKET_BITS: usize = 20;
#[cfg(all(target_arch = "wasm32", not(feature = "wasm-smp")))]
pub const TT_BUCKET_BITS: usize = 19;
#[cfg(target_arch = "wasm32")]
pub const TT_BUCKETS: usize = 1 << TT_BUCKET_BITS;
#[cfg(target_arch = "wasm32")]
pub const TT_MASK: usize = TT_BUCKETS - 1;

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

#[cfg(target_arch = "wasm32")]
pub struct TranspositionTable {
    pub buckets: [TtBucket; TT_BUCKETS],
    pub age: AtomicU8,
}

#[cfg(not(target_arch = "wasm32"))]
#[repr(C, align(64))]
pub struct TranspositionTable {
    ptr: AtomicPtr<TtBucket>,
    len: AtomicUsize,
    _pad_ro: [u8; 48],
    pub age: AtomicU8,
    resize_lock: std::sync::Mutex<()>,
}

#[cfg(not(target_arch = "wasm32"))]
unsafe impl Sync for TranspositionTable {}

#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn bucket_index(hash: u64, len: usize) -> usize {
    (((hash as u128).wrapping_mul(len as u128)) >> 64) as usize
}

#[cfg(all(not(target_arch = "wasm32"), target_os = "linux"))]
extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: core::ffi::c_int) -> core::ffi::c_int;
}

#[cfg(not(target_arch = "wasm32"))]
const HUGE_PAGE_ALIGN: usize = 2 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
fn tt_layout(n_buckets: usize) -> std::alloc::Layout {
    let bytes = n_buckets
        .checked_mul(core::mem::size_of::<TtBucket>())
        .expect("valid TT byte size");
    #[cfg(target_os = "linux")]
    let align = if bytes >= HUGE_PAGE_ALIGN {
        HUGE_PAGE_ALIGN
    } else {
        core::mem::align_of::<TtBucket>()
    };
    #[cfg(not(target_os = "linux"))]
    let align = core::mem::align_of::<TtBucket>();
    std::alloc::Layout::from_size_align(bytes, align).expect("valid TT layout")
}

#[cfg(not(target_arch = "wasm32"))]
fn alloc_buckets(n_buckets: usize) -> *mut TtBucket {
    let layout = tt_layout(n_buckets);
    let raw = unsafe { std::alloc::alloc(layout) };
    if raw.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    #[cfg(target_os = "linux")]
    if layout.size() >= HUGE_PAGE_ALIGN {
        const MADV_HUGEPAGE: core::ffi::c_int = 14;
        unsafe {
            let _ = madvise(raw as *mut core::ffi::c_void, layout.size(), MADV_HUGEPAGE);
        }
    }
    unsafe {
        core::ptr::write_bytes(raw, 0, layout.size());
    }
    raw as *mut TtBucket
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn dealloc_buckets(ptr: *mut TtBucket, n_buckets: usize) {
    if !ptr.is_null() && n_buckets > 0 {
        let layout = tt_layout(n_buckets);
        std::alloc::dealloc(ptr as *mut u8, layout);
    }
}

impl TranspositionTable {
    /// Strict all-zero const initializer (lives in `.bss` on wasm32; lazy-allocated on native).
    pub const fn zeroed() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                buckets: unsafe { MaybeUninit::<[TtBucket; TT_BUCKETS]>::zeroed().assume_init() },
                age: AtomicU8::new(0),
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                ptr: AtomicPtr::new(core::ptr::null_mut()),
                len: AtomicUsize::new(0),
                _pad_ro: [0; 48],
                age: AtomicU8::new(0),
                resize_lock: std::sync::Mutex::new(()),
            }
        }
    }

    #[inline(always)]
    pub fn ensure_init(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.ptr.load(Ordering::Acquire).is_null() {
                self.resize_mb(DEFAULT_HASH_MB);
            }
        }
    }

    pub fn resize_mb(&self, mb: usize) {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = mb;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let clamped = mb.clamp(1, MAX_HASH_MB);
            let n_buckets = (clamped.saturating_mul(1024 * 1024) / core::mem::size_of::<TtBucket>()).max(1024);
            let _guard = self.resize_lock.lock().unwrap();
            let old_ptr = self.ptr.load(Ordering::Relaxed);
            let old_len = self.len.load(Ordering::Relaxed);
            if !old_ptr.is_null() && old_len == n_buckets {
                self.clear_locked(old_ptr, old_len);
                return;
            }
            let new_ptr = alloc_buckets(n_buckets);
            self.len.store(n_buckets, Ordering::Release);
            self.ptr.store(new_ptr, Ordering::Release);
            self.age.store(1, Ordering::Release);
            if !old_ptr.is_null() {
                unsafe { dealloc_buckets(old_ptr, old_len) };
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn clear_locked(&self, ptr: *mut TtBucket, len: usize) {
        for b in 0..len {
            let bucket = unsafe { &*ptr.add(b) };
            for slot in bucket.slots.iter() {
                slot.key_xor.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
        }
        self.age.store(1, Ordering::Relaxed);
    }

    #[inline(always)]
    fn cur_age(&self) -> u8 {
        let a = self.age.load(Ordering::Relaxed) & AGE_MASK;
        if a == 0 {
            1
        } else {
            a
        }
    }

    pub fn clear(&self) {
        #[cfg(target_arch = "wasm32")]
        {
            for bucket in self.buckets.iter() {
                for slot in bucket.slots.iter() {
                    slot.key_xor.store(0, Ordering::Relaxed);
                    slot.data.store(0, Ordering::Relaxed);
                }
            }
            self.age.store(1, Ordering::Relaxed);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.ensure_init();
            let _guard = self.resize_lock.lock().unwrap();
            let ptr = self.ptr.load(Ordering::Acquire);
            let len = self.len.load(Ordering::Acquire);
            if !ptr.is_null() && len > 0 {
                self.clear_locked(ptr, len);
            }
        }
    }

    #[inline(always)]
    pub fn new_search(&self) {
        self.ensure_init();
        let mut cur = self.age.load(Ordering::Relaxed);
        loop {
            let masked = cur & AGE_MASK;
            let next = if masked == 0 || masked >= AGE_MASK { 1 } else { masked + 1 };
            match self.age.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let ptr = self.ptr.load(Ordering::Relaxed);
            let len = self.len.load(Ordering::Relaxed);
            if !ptr.is_null() && len > 0 {
                let idx = bucket_index(hash, len);
                let p = ptr.add(idx) as *const i8;
                core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline(always)]
    fn bucket_ref(&self, hash: u64) -> Option<&TtBucket> {
        #[cfg(target_arch = "wasm32")]
        {
            let idx = (hash as usize) & TT_MASK;
            Some(unsafe { self.buckets.get_unchecked(idx) })
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ptr = self.ptr.load(Ordering::Relaxed);
            let len = self.len.load(Ordering::Relaxed);
            if ptr.is_null() || len == 0 {
                return None;
            }
            let idx = bucket_index(hash, len);
            Some(unsafe { &*ptr.add(idx) })
        }
    }

    #[inline(always)]
    pub fn probe(&self, hash: u64, ply: i32) -> Option<TtHit> {
        let _ = ply;
        let bucket = self.bucket_ref(hash)?;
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
        let Some(bucket) = self.bucket_ref(hash) else {
            return;
        };
        let cur_age = self.cur_age();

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
            let quality = (hit.depth as i32) - age_diff * 4
                + if hit.is_pv() || hit.bound() == BOUND_EXACT { 2 } else { 0 };
            if quality < worst_quality {
                worst_quality = quality;
                replace_idx = i;
                same_key = false;
                old = hit;
            }
        }

        if same_key
            && old.age() == cur_age
            && ((bound != BOUND_EXACT && depth < old.depth - 3) || (depth == 0 && old.depth >= 4))
        {
            if mv != Move::NULL && old.mv == 0 {
                let (kept_eval, kept_has_eval) = if has_eval {
                    (static_eval, true)
                } else if old.has_eval() {
                    (old.static_eval, true)
                } else {
                    (0, false)
                };
                let kept_pv = tt_pv || old.is_pv();
                let gen_bound = (cur_age << AGE_SHIFT)
                    | (if kept_pv { TT_PV_BIT } else { 0 })
                    | (if kept_has_eval { HAS_EVAL_BIT } else { 0 })
                    | (old.bound() & BOUND_MASK);
                let d = pack_data(mv.0, old.score, kept_eval, old.depth, gen_bound);
                let slot = unsafe { bucket.slots.get_unchecked(replace_idx) };
                slot.key_xor.store(hash ^ d, Ordering::Relaxed);
                slot.data.store(d, Ordering::Relaxed);
            }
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
        #[cfg(target_arch = "wasm32")]
        {
            let cur_age = self.cur_age();
            let mut filled = 0usize;
            let sample = 250usize.min(TT_BUCKETS);
            for b in 0..sample {
                let bucket = unsafe { self.buckets.get_unchecked(b) };
                for i in 0..TT_WAYS {
                    let d = unsafe { bucket.slots.get_unchecked(i) }
                        .data
                        .load(Ordering::Relaxed);
                    if d != 0 && unpack_data(d).age() == cur_age {
                        filled += 1;
                    }
                }
            }
            filled * 1000 / (sample * TT_WAYS)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ptr = self.ptr.load(Ordering::Acquire);
            let len = self.len.load(Ordering::Acquire);
            if ptr.is_null() || len == 0 {
                return 0;
            }
            let cur_age = self.cur_age();
            let mut filled = 0usize;
            let sample = 250usize.min(len);
            for b in 0..sample {
                let bucket = unsafe { &*ptr.add(b) };
                for i in 0..TT_WAYS {
                    let d = unsafe { bucket.slots.get_unchecked(i) }
                        .data
                        .load(Ordering::Relaxed);
                    if d != 0 && unpack_data(d).age() == cur_age {
                        filled += 1;
                    }
                }
            }
            filled * 1000 / (sample * TT_WAYS)
        }
    }
}

/// Shared lockless TT. Static 32 MiB `.bss` on wasm32; dynamic 1..=4096 MiB on native.
pub static SHARED_TT: TranspositionTable = TranspositionTable::zeroed();
