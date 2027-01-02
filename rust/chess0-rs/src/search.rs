//! High-Speed Modern Alpha-Beta Search (#![no_std] + 100% .bss zero-initialized):
//! - Zero-init ScoreBuf & QuietBuf (eliminates ~1.2 KiB stack memset per node)
//! - Shared lockless 4-way XOR-keyed atomic TT (32 MiB) with static_eval caching
//! - TT-first staged move picking (skips gen_legal on TT cutoffs)
//! - HalfK32 + 64-slot Finny Tables + Lazy i16 SIMD NNUE
//! - 5-Table + Continuation Correction History (Pawn + W/B Non-Pawn + Minor + Major + Cont)
//! - CutNode-aware LMR, IIR, Razoring, RFP, NMP, ProbCut, guarded !IS_PV pruning
//! - Singular + Double + Negative Extensions, Multi-Cut

use crate::board::{Board, NnueDelta, SEE_VAL};
use crate::eval::eval_pesto_stm;
use crate::movegen::{checkers_and_pinned_pub, gen_captures_cp, gen_legal, gen_quiets_cp};
use crate::nnue::{nnue_loaded, AccStack, MAX_ACC_PLY};
use crate::params;
use crate::tt::{SHARED_TT, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER};
use crate::types::*;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;

pub const MAX_PLY: usize = 96;
pub const INF: i32 = 30000;
pub const MATE: i32 = 29000;
pub const MATE_BOUND: i32 = 28000;
pub const HASH_HIST_CAP: usize = 2048;
const HASH_HIST_KEEP: usize = 512;

const CORR_BITS: usize = 14;
const CORR_SIZE: usize = 1 << CORR_BITS;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = 256 * CORR_GRAIN;

const VOL_CACHE_SIZE: usize = 4096;
const VOL_CACHE_MASK: usize = VOL_CACHE_SIZE - 1;

const HIST_MAX: i32 = 16384;
const LMP_COUNTS: [usize; 5] = [0, 4, 8, 14, 22];

struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T> Sync for SyncCell<T> {}
impl<T> SyncCell<T> {
    const fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

/// Zero-init-cost score array (eliminates 1 KiB memset per search/qsearch node).
struct ScoreBuf {
    data: [MaybeUninit<i32>; 256],
}

impl ScoreBuf {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            data: [MaybeUninit::uninit(); 256],
        }
    }
    #[inline(always)]
    fn set(&mut self, i: usize, val: i32) {
        unsafe {
            self.data.get_unchecked_mut(i).write(val);
        }
    }
    #[inline(always)]
    fn get(&self, i: usize) -> i32 {
        unsafe { self.data.get_unchecked(i).assume_init() }
    }
    #[inline(always)]
    fn swap(&mut self, a: usize, b: usize) {
        self.data.swap(a, b);
    }
}

#[derive(Copy, Clone, Default)]
pub struct SearchLimits {
    pub max_depth: i32,
    pub soft_ms: u64,
    pub hard_ms: u64,
    pub max_nodes: u64,
}

#[derive(Copy, Clone)]
pub struct SearchInfo {
    pub depth: i32,
    pub seldepth: i32,
    pub score: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: [Move; MAX_PLY],
    pub pv_len: usize,
}

#[derive(Copy, Clone)]
pub struct SearchResult {
    pub best_move: Move,
    pub score: i32,
    pub depth: i32,
    pub seldepth: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: [Move; MAX_PLY],
    pub pv_len: usize,
}

#[derive(Copy, Clone)]
pub struct MultiPvEntry {
    pub score: i32,
    pub pv: [Move; MAX_PLY],
    pub pv_len: usize,
}

impl MultiPvEntry {
    pub const fn empty() -> Self {
        Self {
            score: 0,
            pv: [Move::NULL; MAX_PLY],
            pv_len: 0,
        }
    }
}

pub struct EngineState {
    pub acc: AccStack,
    pub lmr: [[i32; 64]; 64],
    pub lmr_epoch: u32,

    pub root_excluded: [Move; 4],
    pub root_excluded_len: usize,

    pub history: [[[[i16; 4]; 64]; 64]; 2],
    pub cont_hist_1: [[i16; 384]; 768],
    pub cont_hist_2: [[i16; 384]; 768],
    pub cap_hist: [[i16; 6]; 768],
    pub killers: [[Move; 2]; MAX_PLY],
    pub counter_moves: [[[Move; 64]; 64]; 2],

    pub pawn_corr: [[i32; CORR_SIZE]; 2],
    pub np_corr: [[[i32; CORR_SIZE]; 2]; 2],
    pub minor_corr: [[i32; CORR_SIZE]; 2],
    pub major_corr: [[i32; CORR_SIZE]; 2],
    pub cont_corr: [i32; 768],

    pub static_eval: [i32; MAX_PLY],
    pub excluded: [Move; MAX_PLY],
    pub ply_move: [Move; MAX_PLY],
    /// 0 = none, 1..=768 = (color * 6 + pc) * 64 + to + 1
    pub ply_pt1: [u16; MAX_PLY],
    pub pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pub pv_len: [usize; MAX_PLY],

    pub hash_hist: [u64; HASH_HIST_CAP],
    pub game_ply: usize,
    pub plies_from_null: [u16; MAX_PLY],
    pub double_exts: [u8; MAX_PLY],
    pub nmp_min_ply: i32,

    pub nodes: u64,
    pub root_node_counts: [u64; 4096],
    pub seldepth: i32,
    pub root_depth: i32,
    pub stopped: bool,
    /// 0 = none, 1..=251 = vol_cp + 1 (keeps static struct all-zero -> .bss!)
    pub root_vol_x: i32,
    pub vol_cache: [u32; VOL_CACHE_SIZE],
    /// 0 = unlimited (keeps static struct 100% all-zero -> .bss!)
    pub hard_deadline_ms: u64,
    pub max_nodes: u64,
    pub now_fn: Option<fn() -> u64>,
    /// 0 = main thread, 1..N = Lazy SMP helpers
    pub thread_id: u16,
    pub external_stop: Option<fn() -> bool>,
    pub ponder_active: Option<fn() -> bool>,
    pub ponder_hit_pending: bool,
    pub ponder_hit_ms: u64,
    pub saved_hard_ms: u64,
}

pub const MAX_WASM_THREADS: usize = 8;

impl EngineState {
    pub const fn zeroed() -> Self {
        Self {
            acc: AccStack::zeroed(),
            lmr: [[0; 64]; 64],
            lmr_epoch: 0,
            root_excluded: [Move::NULL; 4],
            root_excluded_len: 0,
            history: [[[[0; 4]; 64]; 64]; 2],
            cont_hist_1: [[0; 384]; 768],
            cont_hist_2: [[0; 384]; 768],
            cap_hist: [[0; 6]; 768],
            killers: [[Move::NULL; 2]; MAX_PLY],
            counter_moves: [[[Move::NULL; 64]; 64]; 2],
            pawn_corr: [[0; CORR_SIZE]; 2],
            np_corr: [[[0; CORR_SIZE]; 2]; 2],
            minor_corr: [[0; CORR_SIZE]; 2],
            major_corr: [[0; CORR_SIZE]; 2],
            cont_corr: [0; 768],
            static_eval: [0; MAX_PLY],
            excluded: [Move::NULL; MAX_PLY],
            ply_move: [Move::NULL; MAX_PLY],
            ply_pt1: [0; MAX_PLY],
            pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            hash_hist: [0; HASH_HIST_CAP],
            game_ply: 0,
            plies_from_null: [0; MAX_PLY],
            double_exts: [0; MAX_PLY],
            nmp_min_ply: 0,
            nodes: 0,
            root_node_counts: [0; 4096],
            seldepth: 0,
            root_depth: 0,
            stopped: false,
            root_vol_x: 0,
            vol_cache: [0; VOL_CACHE_SIZE],
            hard_deadline_ms: 0,
            max_nodes: 0,
            now_fn: None,
            thread_id: 0,
            external_stop: None,
            ponder_active: None,
            ponder_hit_pending: false,
            ponder_hit_ms: 0,
            saved_hard_ms: 0,
        }
    }
}

/// 100% all-zero static initializer -> 0 bytes in .wasm binary!
#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
static ENGINES: SyncCell<[EngineState; MAX_WASM_THREADS]> = SyncCell::new([
    EngineState::zeroed(),
    EngineState::zeroed(),
    EngineState::zeroed(),
    EngineState::zeroed(),
    EngineState::zeroed(),
    EngineState::zeroed(),
    EngineState::zeroed(),
    EngineState::zeroed(),
]);

#[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
static ENGINE: SyncCell<EngineState> = SyncCell::new(EngineState::zeroed());

#[inline(always)]
pub fn engine_mut() -> &'static mut EngineState {
    engine_mut_for(0)
}

#[inline(always)]
pub fn engine_mut_for(tid: usize) -> &'static mut EngineState {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        let idx = tid.min(MAX_WASM_THREADS - 1);
        unsafe { &mut (*ENGINES.get())[idx] }
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        let _ = tid;
        unsafe { &mut *ENGINE.get() }
    }
}

fn approx_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let mant_bits = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(mant_bits);
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 / 7.0)));
    (exp as f64) * 0.693_147_180_559_945_3 + ln_m
}

impl EngineState {
    pub fn init(&mut self) {
        SHARED_TT.ensure_init();
        let cur_epoch = params::lmr_epoch();
        if self.lmr_epoch == cur_epoch {
            return;
        }
        let base = (params::lmr_base() as f64) * 0.001;
        let div = (params::lmr_div() as f64) * 0.001;
        for d in 1..64usize {
            for m in 1..64usize {
                let r = (base + approx_ln(d as f64) * approx_ln(m as f64) / div) * 1024.0;
                self.lmr[d][m] = r as i32;
            }
        }
        if SHARED_TT.age.load(core::sync::atomic::Ordering::Relaxed) == 0 {
            SHARED_TT
                .age
                .store(1, core::sync::atomic::Ordering::Relaxed);
        }
        self.lmr_epoch = cur_epoch;
    }

    pub fn new_game_local(&mut self) {
        self.init();
        unsafe {
            core::ptr::write_bytes(&mut self.history as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.cont_hist_1 as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.cont_hist_2 as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.cap_hist as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.killers as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.counter_moves as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.pawn_corr as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.np_corr as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.minor_corr as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.major_corr as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.cont_corr as *mut _, 0, 1);
            core::ptr::write_bytes(&mut self.vol_cache as *mut _, 0, 1);
        }
        self.game_ply = 0;
        self.plies_from_null = [0; MAX_PLY];
        self.double_exts = [0; MAX_PLY];
        self.nmp_min_ply = 0;
    }

    pub fn new_game(&mut self) {
        self.new_game_local();
        // Native Lazy SMP shares one TT: only the main thread may wipe it.
        // WASM workers each own a private module instance / TT, so every worker clears.
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-smp")))]
        SHARED_TT.clear();
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-smp"))]
        if self.thread_id == 0 {
            SHARED_TT.clear();
        }
    }

    pub fn set_game_history(&mut self, hashes: &[u64]) {
        if hashes.len() <= HASH_HIST_CAP {
            let n = hashes.len();
            self.hash_hist[..n].copy_from_slice(hashes);
            self.game_ply = n;
        } else {
            self.hash_hist[..HASH_HIST_KEEP]
                .copy_from_slice(&hashes[hashes.len() - HASH_HIST_KEEP..]);
            self.game_ply = HASH_HIST_KEEP;
        }
    }

    #[inline(always)]
    fn record_hash(&mut self, ply: usize, hash: u64) -> usize {
        let mut idx = self.game_ply + ply;
        if idx >= HASH_HIST_CAP {
            self.hash_hist
                .copy_within(HASH_HIST_CAP - HASH_HIST_KEEP..HASH_HIST_CAP, 0);
            let drop = HASH_HIST_CAP - HASH_HIST_KEEP;
            self.game_ply = self.game_ply.saturating_sub(drop);
            idx = self.game_ply + ply;
            if idx >= HASH_HIST_CAP {
                idx = HASH_HIST_CAP - 1;
            }
        }
        self.hash_hist[idx] = hash;
        idx
    }

    #[inline(always)]
    fn now_ms(&self) -> u64 {
        match self.now_fn {
            Some(f) => f(),
            None => 0,
        }
    }

    #[inline(always)]
    fn is_root_excluded(&self, mv: Move) -> bool {
        for i in 0..self.root_excluded_len {
            if self.root_excluded[i] == mv {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn check_limits(&mut self) -> bool {
        if (self.nodes & 1023) == 0 {
            #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
            crate::smp_publish_nodes(self.thread_id as usize, self.nodes);
            if let Some(cb) = self.external_stop {
                if cb() {
                    self.stopped = true;
                    return true;
                }
            }
            let pondering = self.ponder_active.is_some_and(|f| f());
            if !pondering {
                if self.ponder_hit_pending {
                    self.ponder_hit_pending = false;
                    let now = self.now_ms();
                    self.ponder_hit_ms = now;
                    self.hard_deadline_ms = if self.saved_hard_ms > 0 {
                        now.saturating_add(self.saved_hard_ms).max(1)
                    } else {
                        0
                    };
                }
                if self.max_nodes != 0 && self.nodes >= self.max_nodes {
                    self.stopped = true;
                    return true;
                }
                if self.hard_deadline_ms != 0 && self.now_ms() >= self.hard_deadline_ms {
                    self.stopped = true;
                    return true;
                }
            }
        } else if self.max_nodes != 0
            && self.nodes >= self.max_nodes
            && !self.ponder_active.is_some_and(|f| f())
        {
            self.stopped = true;
            return true;
        }
        false
    }

    #[inline(always)]
    fn is_repetition(&self, hash: u64, halfmove: u16, cur_idx: usize, ply: usize) -> bool {
        let limit = (halfmove as usize)
            .min(self.plies_from_null[ply] as usize)
            .min(cur_idx);
        let start = cur_idx - limit;
        let mut i = cur_idx;
        let mut pre_root_hits = 0u8;
        while i >= start + 2 {
            i -= 2;
            if unsafe { *self.hash_hist.get_unchecked(i) } == hash {
                if i >= self.game_ply {
                    return true;
                }
                pre_root_hits += 1;
                if pre_root_hits >= 2 {
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    fn corr_at(&self, b: &Board, ply: usize) -> i32 {
        let us = b.stm as usize;
        let p_idx = (b.pawn_hash as usize) & CORR_MASK;
        let w_idx = (b.non_pawn_hash[WHITE] as usize) & CORR_MASK;
        let b_idx = (b.non_pawn_hash[BLACK] as usize) & CORR_MASK;
        let mi_idx = (b.minor_hash as usize) & CORR_MASK;
        let ma_idx = (b.major_hash as usize) & CORR_MASK;
        let prev1 = if ply >= 1 { self.ply_pt1[ply - 1] as usize } else { 0 };
        let mut sum = unsafe {
            ((*self.pawn_corr.get_unchecked(us).get_unchecked(p_idx) * params::corr_pawn_w()) >> 7)
                + ((*self.np_corr.get_unchecked(us).get_unchecked(WHITE).get_unchecked(w_idx) * params::corr_np_w()) >> 7)
                + ((*self.np_corr.get_unchecked(us).get_unchecked(BLACK).get_unchecked(b_idx) * params::corr_np_w()) >> 7)
                + ((*self.minor_corr.get_unchecked(us).get_unchecked(mi_idx) * params::corr_minor_w()) >> 7)
                + ((*self.major_corr.get_unchecked(us).get_unchecked(ma_idx) * params::corr_major_w()) >> 7)
        };
        if prev1 > 0 {
            sum += (unsafe { *self.cont_corr.get_unchecked(prev1 - 1) } * params::corr_cont_w()) >> 7;
        }
        (sum / CORR_GRAIN).clamp(-350, 350)
    }

    #[inline(always)]
    fn gravity_corr(entry: &mut i32, delta: i32) {
        let cur = *entry;
        let next = cur + delta - (((cur as i64) * (delta.abs() as i64)) / (CORR_MAX as i64)) as i32;
        *entry = next.clamp(-CORR_MAX, CORR_MAX);
    }

    #[inline(always)]
    fn update_corr(&mut self, b: &Board, ply: usize, diff: i32, depth: i32) {
        let us = b.stm as usize;
        let w = (depth + 1).min(16);
        let d = (diff.clamp(-256, 256) * w).clamp(-CORR_MAX / 4, CORR_MAX / 4);

        let p_idx = (b.pawn_hash as usize) & CORR_MASK;
        let pe = unsafe { self.pawn_corr.get_unchecked_mut(us).get_unchecked_mut(p_idx) };
        Self::gravity_corr(pe, d);

        let w_idx = (b.non_pawn_hash[WHITE] as usize) & CORR_MASK;
        let we = unsafe {
            self.np_corr
                .get_unchecked_mut(us)
                .get_unchecked_mut(WHITE)
                .get_unchecked_mut(w_idx)
        };
        Self::gravity_corr(we, d);

        let b_idx = (b.non_pawn_hash[BLACK] as usize) & CORR_MASK;
        let be = unsafe {
            self.np_corr
                .get_unchecked_mut(us)
                .get_unchecked_mut(BLACK)
                .get_unchecked_mut(b_idx)
        };
        Self::gravity_corr(be, d);

        let mi_idx = (b.minor_hash as usize) & CORR_MASK;
        let mie = unsafe { self.minor_corr.get_unchecked_mut(us).get_unchecked_mut(mi_idx) };
        Self::gravity_corr(mie, d);

        let ma_idx = (b.major_hash as usize) & CORR_MASK;
        let mae = unsafe { self.major_corr.get_unchecked_mut(us).get_unchecked_mut(ma_idx) };
        Self::gravity_corr(mae, d);

        let prev1 = if ply >= 1 { self.ply_pt1[ply - 1] as usize } else { 0 };
        if prev1 > 0 {
            let ce = unsafe { self.cont_corr.get_unchecked_mut(prev1 - 1) };
            Self::gravity_corr(ce, d);
        }
    }

    #[inline(always)]
    fn eval_raw(&mut self, b: &Board, ply: usize) -> i32 {
        if nnue_loaded() {
            let p = if ply < MAX_ACC_PLY { ply } else { MAX_ACC_PLY - 1 };
            self.acc.eval_stm(p, b)
        } else {
            eval_pesto_stm(b)
        }
    }

    #[inline(always)]
    fn eval_raw_with_vol(&mut self, b: &Board, ply: usize) -> (i32, i32) {
        if nnue_loaded() {
            let p = if ply < MAX_ACC_PLY { ply } else { MAX_ACC_PLY - 1 };
            self.acc.eval_stm_with_vol(p, b)
        } else {
            (eval_pesto_stm(b), -1)
        }
    }

    #[inline(always)]
    fn probe_vol_cache(&self, hash: u64) -> i32 {
        let entry = unsafe { *self.vol_cache.get_unchecked((hash as usize) & VOL_CACHE_MASK) };
        let tag = (hash >> 40) as u32;
        if (entry >> 8) == tag && (entry & 0xFF) != 0 {
            (entry & 0xFF) as i32 - 1
        } else {
            -1
        }
    }

    #[inline(always)]
    fn store_vol_cache(&mut self, hash: u64, vol_cp: i32) {
        if vol_cp >= 0 {
            let tag = (hash >> 40) as u32;
            let v = ((vol_cp.clamp(0, 250) + 1) as u32) & 0xFF;
            unsafe {
                *self.vol_cache.get_unchecked_mut((hash as usize) & VOL_CACHE_MASK) = (tag << 8) | v;
            }
        }
    }

    #[inline(always)]
    fn threat_idx(threats: u64, from: usize, to: usize) -> usize {
        ((((threats >> from) & 1) << 1) | ((threats >> to) & 1)) as usize
    }

    #[inline(always)]
    fn gravity_update(entry: &mut i16, bonus: i32) {
        let cur = *entry as i32;
        let next = cur + bonus - (cur * bonus.abs()) / HIST_MAX;
        *entry = next.clamp(-HIST_MAX, HIST_MAX) as i16;
    }

    #[inline(always)]
    fn update_quiet_histories(
        &mut self,
        b: &Board,
        best_move: Move,
        ply: usize,
        depth: i32,
        quiets: &[MaybeUninit<Move>],
        quiet_count: usize,
        threats: u64,
    ) {
        let us = b.stm as usize;
        let bonus = (depth * depth * 16).min(1600);
        let prev1 = if ply >= 1 { self.ply_pt1[ply - 1] as usize } else { 0 };
        let prev2 = if ply >= 2 { self.ply_pt1[ply - 2] as usize } else { 0 };
        let prev4 = if ply >= 4 { self.ply_pt1[ply - 4] as usize } else { 0 };

        let bf = best_move.from();
        let bt = best_move.to();
        let bpc = b.mailbox[bf] as usize;
        let bpt = bpc * 64 + bt;
        let bti = Self::threat_idx(threats, bf, bt);
        Self::gravity_update(&mut self.history[us][bf][bt][bti], bonus);
        if prev1 > 0 {
            Self::gravity_update(&mut self.cont_hist_1[prev1 - 1][bpt], bonus);
        }
        if prev2 > 0 {
            Self::gravity_update(&mut self.cont_hist_2[prev2 - 1][bpt], bonus >> 1);
        }
        if prev4 > 0 {
            Self::gravity_update(&mut self.cont_hist_2[prev4 - 1][bpt], bonus >> 2);
        }

        if ply >= 1 && self.ply_move[ply - 1] != Move::NULL {
            let pm = self.ply_move[ply - 1];
            self.counter_moves[us][pm.from()][pm.to()] = best_move;
        }

        let malus = -bonus;
        for idx in 0..quiet_count {
            let qm = unsafe { quiets.get_unchecked(idx).assume_init() };
            if qm == best_move {
                continue;
            }
            let qf = qm.from();
            let qt = qm.to();
            let qpc = b.mailbox[qf] as usize;
            let qpt = qpc * 64 + qt;
            let qti = Self::threat_idx(threats, qf, qt);
            Self::gravity_update(&mut self.history[us][qf][qt][qti], malus);
            if prev1 > 0 {
                Self::gravity_update(&mut self.cont_hist_1[prev1 - 1][qpt], malus);
            }
            if prev2 > 0 {
                Self::gravity_update(&mut self.cont_hist_2[prev2 - 1][qpt], malus >> 1);
            }
            if prev4 > 0 {
                Self::gravity_update(&mut self.cont_hist_2[prev4 - 1][qpt], malus >> 2);
            }
        }
    }

    #[inline(always)]
    fn update_cap_histories(
        &mut self,
        b: &Board,
        pc: usize,
        to: usize,
        cap_pc: usize,
        depth: i32,
        caps: &[MaybeUninit<(u8, u8, u8)>],
        cap_count: usize,
    ) {
        let bonus = (depth * depth * 12).min(1200);
        let us = b.stm as usize;
        Self::gravity_update(&mut self.cap_hist[(us * 6 + pc) * 64 + to][cap_pc], bonus);
        let malus = -bonus;
        for idx in 0..cap_count {
            let (cpc, cto, ccap) = unsafe { caps.get_unchecked(idx).assume_init() };
            if cpc as usize == pc && cto as usize == to && ccap as usize == cap_pc {
                continue;
            }
            Self::gravity_update(
                &mut self.cap_hist[(us * 6 + cpc as usize) * 64 + cto as usize][ccap as usize],
                malus,
            );
        }
    }

    /// Ultra-lean capture scorer for QSearch & Stage 1 (zero killer/counter/pawn-threat/cont-hist work).
    #[inline(always)]
    fn score_captures(&self, b: &Board, list: &MoveList, scores: &mut ScoreBuf, tt_move: Move) {
        let us = b.stm as usize;
        for i in 0..list.len {
            let m = list.get(i);
            if m == tt_move {
                scores.set(i, 1 << 30);
                continue;
            }
            let from = m.from();
            let to = m.to();
            let pc = (unsafe { *b.mailbox.get_unchecked(from) }) as usize;
            let is_cap = m.is_capture();
            let is_promo = m.is_promo();
            let cap_pc = if m.flags() == FLAG_EP {
                PAWN as usize
            } else if is_cap {
                (unsafe { *b.mailbox.get_unchecked(to) }) as usize
            } else {
                PAWN as usize
            };
            let victim_val = if is_cap { SEE_VAL[cap_pc] } else { 0 };
            let promo_val = if is_promo { SEE_VAL[m.promo_piece() as usize] } else { 0 };
            let mvv_lva = victim_val * 16 - SEE_VAL[pc] + promo_val * 8;
            let ch = self.cap_hist[(us * 6 + pc) * 64 + to][cap_pc.min(5)] as i32 >> 3;
            scores.set(i, (1 << 27) + mvv_lva + ch);
        }
    }

    /// Quiet scorer for Stage 3 (called ONLY when TT, Good Captures, and Killers/Counter failed to cut off).
    #[inline(always)]
    fn score_quiets(
        &self,
        b: &Board,
        list: &MoveList,
        scores: &mut ScoreBuf,
        ply: usize,
        threats: u64,
        pawn_threats: u64,
    ) {
        let us = b.stm as usize;
        let prev1 = if ply >= 1 { self.ply_pt1[ply - 1] as usize } else { 0 };
        let prev2 = if ply >= 2 { self.ply_pt1[ply - 2] as usize } else { 0 };
        let prev4 = if ply >= 4 { self.ply_pt1[ply - 4] as usize } else { 0 };

        for i in 0..list.len {
            let m = list.get(i);
            let from = m.from();
            let to = m.to();
            let pc = (unsafe { *b.mailbox.get_unchecked(from) }) as usize;
            if m.is_promo() {
                let promo_val = SEE_VAL[m.promo_piece() as usize];
                scores.set(i, (1 << 26) + promo_val * 8);
                continue;
            }
            let pt = pc * 64 + to;
            let ti = Self::threat_idx(threats, from, to);
            let mut s = self.history[us][from][to][ti] as i32;
            if prev1 > 0 {
                s += self.cont_hist_1[prev1 - 1][pt] as i32;
            }
            if prev2 > 0 {
                s += (self.cont_hist_2[prev2 - 1][pt] as i32) >> 1;
            }
            if prev4 > 0 {
                s += (self.cont_hist_2[prev4 - 1][pt] as i32) >> 2;
            }
            if pc != PAWN as usize {
                if ((pawn_threats >> from) & 1) != 0 && ((pawn_threats >> to) & 1) == 0 {
                    s += 3500;
                } else if ((pawn_threats >> to) & 1) != 0 {
                    s -= 3500;
                }
            }
            scores.set(i, s);
        }
    }

    fn score_moves(
        &self,
        b: &Board,
        list: &MoveList,
        scores: &mut ScoreBuf,
        tt_move: Move,
        ply: usize,
        _in_qs: bool,
    ) {
        let us = b.stm as usize;
        let k1 = self.killers[ply][0];
        let k2 = self.killers[ply][1];
        let counter = if ply >= 1 && self.ply_move[ply - 1] != Move::NULL {
            let pm = self.ply_move[ply - 1];
            self.counter_moves[us][pm.from()][pm.to()]
        } else {
            Move::NULL
        };
        let prev1 = if ply >= 1 { self.ply_pt1[ply - 1] as usize } else { 0 };
        let prev2 = if ply >= 2 { self.ply_pt1[ply - 2] as usize } else { 0 };
        let prev4 = if ply >= 4 { self.ply_pt1[ply - 4] as usize } else { 0 };
        let pawn_threats = b.pawn_attacks_bb(us ^ 1);
        let threats = b.attacks_bb(us ^ 1);

        for i in 0..list.len {
            let m = list.get(i);
            if m == tt_move {
                scores.set(i, 1 << 30);
                continue;
            }
            let from = m.from();
            let to = m.to();
            let pc = (unsafe { *b.mailbox.get_unchecked(from) }) as usize;
            let is_cap = m.is_capture();
            let is_promo = m.is_promo();

            if is_cap || is_promo {
                let cap_pc = if m.flags() == FLAG_EP {
                    PAWN as usize
                } else if is_cap {
                    (unsafe { *b.mailbox.get_unchecked(to) }) as usize
                } else {
                    PAWN as usize
                };
                let victim_val = if is_cap { SEE_VAL[cap_pc] } else { 0 };
                let promo_val = if is_promo { SEE_VAL[m.promo_piece() as usize] } else { 0 };
                let mvv_lva = victim_val * 16 - SEE_VAL[pc] + promo_val * 8;
                let ch = self.cap_hist[(us * 6 + pc) * 64 + to][cap_pc.min(5)] as i32 >> 3;

                scores.set(i, (1 << 27) + mvv_lva + ch);
            } else if m == k1 {
                scores.set(i, 1 << 25);
            } else if m == k2 {
                scores.set(i, (1 << 25) - 1);
            } else if m == counter {
                scores.set(i, (1 << 25) - 2);
            } else {
                let pt = pc * 64 + to;
                let mut s = self.history[us][from][to][Self::threat_idx(threats, from, to)] as i32;
                if prev1 > 0 {
                    s += self.cont_hist_1[prev1 - 1][pt] as i32;
                }
                if prev2 > 0 {
                    s += (self.cont_hist_2[prev2 - 1][pt] as i32) >> 1;
                }
                if prev4 > 0 {
                    s += (self.cont_hist_2[prev4 - 1][pt] as i32) >> 2;
                }
                if pc != PAWN as usize {
                    if ((pawn_threats >> from) & 1) != 0 && ((pawn_threats >> to) & 1) == 0 {
                        s += 3500;
                    } else if ((pawn_threats >> to) & 1) != 0 {
                        s -= 3500;
                    }
                }
                scores.set(i, s);
            }
        }
    }

    #[inline(always)]
    fn pick_best(list: &mut MoveList, scores: &mut ScoreBuf, idx: usize) -> (Move, i32) {
        let mut best = idx;
        let mut best_s = scores.get(idx);
        for j in (idx + 1)..list.len {
            let sj = scores.get(j);
            if sj > best_s {
                best_s = sj;
                best = j;
            }
        }
        if best != idx {
            list.moves.swap(idx, best);
            scores.swap(idx, best);
        }
        (list.get(idx), best_s)
    }

    fn qsearch(&mut self, b: &mut Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.check_limits() {
            return 0;
        }
        if ply as i32 > self.seldepth {
            self.seldepth = ply as i32;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval_raw(b, ply) + self.corr_at(b, ply);
        }

        let hist_idx = self.record_hash(ply, b.hash);
        if ply > 0
            && (b.is_insufficient_material()
                || self.is_repetition(b.hash, b.halfmove, hist_idx, ply))
        {
            return 0;
        }

        let (checkers, pinned) = checkers_and_pinned_pub(b);
        let checked = checkers != 0;
        if ply > 0 && b.halfmove >= 100 && !checked {
            return 0;
        }
        let alpha_orig = alpha;

        let mut tt_move = Move::NULL;
        let mut tt_has_eval = false;
        let mut tt_eval = 0i16;
        if let Some(tte) = SHARED_TT.probe(b.hash, ply as i32) {
            tt_move = Move(tte.mv);
            tt_has_eval = tte.has_eval();
            tt_eval = tte.static_eval;
            let mut s = tte.score as i32;
            if s > MATE_BOUND {
                s -= ply as i32;
            } else if s < -MATE_BOUND {
                s += ply as i32;
            }
            let bound = tte.bound();
            if bound == BOUND_EXACT
                || (bound == BOUND_LOWER && s >= beta)
                || (bound == BOUND_UPPER && s <= alpha)
            {
                return s;
            }
        }

        let mut best_score = -INF;
        let mut raw_eval = 0i16;
        let mut has_raw_eval = false;

        if !checked {
            let re = if tt_has_eval {
                tt_eval as i32
            } else {
                self.eval_raw(b, ply)
            };
            raw_eval = re.clamp(-30000, 30000) as i16;
            has_raw_eval = true;
            best_score = re + self.corr_at(b, ply);
            if best_score >= beta {
                return best_score;
            }
            if best_score > alpha {
                alpha = best_score;
            }
        }

        let mut list = MoveList::new();
        gen_captures_cp(b, &mut list, checkers, pinned);
        if list.len == 0 {
            return if checked { -MATE + (ply as i32) } else { best_score };
        }

        let mut scores = ScoreBuf::new();
        if checked {
            self.score_moves(b, &list, &mut scores, tt_move, ply, true);
        } else {
            self.score_captures(b, &list, &mut scores, tt_move);
        }

        let mut best_move = Move::NULL;
        let next_ply = ply + 1;

        for i in 0..list.len {
            let (mv, _) = Self::pick_best(&mut list, &mut scores, i);

            if !checked {
                let cap_val = if mv.flags() == FLAG_EP {
                    SEE_VAL[PAWN as usize]
                } else if mv.is_capture() {
                    SEE_VAL[b.mailbox[mv.to()] as usize]
                } else {
                    0
                };
                let promo_val = if mv.is_promo() {
                    SEE_VAL[mv.promo_piece() as usize] - SEE_VAL[PAWN as usize]
                } else {
                    0
                };
                if best_score + cap_val + promo_val + 180 <= alpha {
                    continue;
                }
                if !mv.is_promo() && !b.see_ge(mv, 0) {
                    continue;
                }
            }

            let mut delta = NnueDelta::default();
            let undo = b.make_undo_delta(mv, Some(&mut delta));
            SHARED_TT.prefetch(b.hash);
            if next_ply < MAX_ACC_PLY {
                self.acc.entries[next_ply].delta = delta;
                self.acc.entries[next_ply].computed_pair = [false, false];
            }
            if next_ply < MAX_PLY {
                self.plies_from_null[next_ply] =
                    self.plies_from_null[ply].saturating_add(1).min(b.halfmove);
                self.double_exts[next_ply] = self.double_exts[ply];
            }
            let score = -self.qsearch(b, -beta, -alpha, next_ply);
            b.unmake_undo(mv, undo);

            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        let mut store_s = best_score;
        if store_s > MATE_BOUND {
            store_s += ply as i32;
        } else if store_s < -MATE_BOUND {
            store_s -= ply as i32;
        }
        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if best_score > alpha_orig {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        SHARED_TT.store(
            b.hash,
            best_move,
            store_s.clamp(-31000, 31000) as i16,
            raw_eval,
            has_raw_eval,
            0,
            bound,
            false,
        );
        best_score
    }

    fn negamax<const IS_PV: bool>(
        &mut self,
        b: &mut Board,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        can_null: bool,
        cut_node: bool,
    ) -> i32 {
        if self.stopped {
            return 0;
        }
        self.nodes += 1;
        if self.check_limits() {
            return 0;
        }
        if ply as i32 > self.seldepth {
            self.seldepth = ply as i32;
        }
        if IS_PV {
            self.pv_len[ply] = 0;
        }

        if ply >= MAX_PLY - 2 {
            return self.eval_raw(b, ply) + self.corr_at(b, ply);
        }

        let is_root = ply == 0;
        let excluded_mv = self.excluded[ply];
        let hist_idx = self.record_hash(ply, b.hash);

        if !is_root {
            if b.is_insufficient_material()
                || self.is_repetition(b.hash, b.halfmove, hist_idx, ply)
            {
                return 0;
            }
            let mate_a = -MATE + (ply as i32);
            let mate_b = MATE - (ply as i32) - 1;
            if alpha < mate_a {
                alpha = mate_a;
            }
            if beta > mate_b {
                beta = mate_b;
            }
            if alpha >= beta {
                return alpha;
            }
        }

        let (checkers, pinned) = checkers_and_pinned_pub(b);
        let checked = checkers != 0;
        if !is_root && b.halfmove >= 100 {
            if !checked {
                return 0;
            }
            let mut ev_list = MoveList::new();
            gen_captures_cp(b, &mut ev_list, checkers, pinned);
            return if ev_list.len == 0 {
                -MATE + (ply as i32)
            } else {
                0
            };
        }
        if checked && excluded_mv == Move::NULL && depth < MAX_PLY as i32 - 4 {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(b, alpha, beta, ply);
        }

        // TT Probe
        let mut tt_hit = false;
        let mut tt_move = Move::NULL;
        let mut tt_score = 0i32;
        let mut tt_depth = 0i32;
        let mut tt_bound = 0u8;
        let mut tt_has_eval = false;
        let mut tt_eval = 0i16;
        let mut tt_was_pv = false;

        if excluded_mv == Move::NULL {
            if let Some(tte) = SHARED_TT.probe(b.hash, ply as i32) {
                tt_hit = true;
                tt_move = Move(tte.mv);
                tt_depth = tte.depth as i32;
                tt_bound = tte.bound();
                tt_has_eval = tte.has_eval();
                tt_eval = tte.static_eval;
                tt_was_pv = tte.is_pv();
                tt_score = tte.score as i32;
                if tt_score > MATE_BOUND {
                    tt_score -= ply as i32;
                } else if tt_score < -MATE_BOUND {
                    tt_score += ply as i32;
                }
                if !IS_PV && !is_root && tt_depth >= depth {
                    if tt_bound == BOUND_EXACT
                        || (tt_bound == BOUND_LOWER && tt_score >= beta)
                        || (tt_bound == BOUND_UPPER && tt_score <= alpha)
                    {
                        if tt_bound == BOUND_LOWER
                            && tt_score >= beta
                            && tt_move != Move::NULL
                            && !tt_move.is_capture()
                            && !tt_move.is_promo()
                            && b.is_legal_tt_move(tt_move)
                        {
                            let us = b.stm as usize;
                            let bonus = (depth * 10).min(240);
                            let ti = Self::threat_idx(b.attacks_bb(us ^ 1), tt_move.from(), tt_move.to());
                            Self::gravity_update(
                                &mut self.history[us][tt_move.from()][tt_move.to()][ti],
                                bonus,
                            );
                        }
                        return tt_score;
                    }
                }
            }
        }
        let tt_pv = IS_PV || tt_was_pv;

        let mut raw_eval = 0i16;
        let mut has_raw_eval = false;
        let mut static_eval = 0i32;
        let mut eval_score = 0i32;
        let mut improving = false;
        let mut vol_cp = -1i32;

        if !checked {
            let need_vol = (depth >= 2 || is_root) && crate::nnue::nnue_has_volatility();
            let (re, vc) = if tt_has_eval {
                if need_vol {
                    let cached_v = self.probe_vol_cache(b.hash);
                    if cached_v >= 0 || !is_root {
                        (tt_eval as i32, cached_v)
                    } else {
                        let (e, v) = self.eval_raw_with_vol(b, ply);
                        self.store_vol_cache(b.hash, v);
                        (e, v)
                    }
                } else {
                    (tt_eval as i32, -1)
                }
            } else if need_vol {
                let (e, v) = self.eval_raw_with_vol(b, ply);
                if v >= 0 {
                    self.store_vol_cache(b.hash, v);
                }
                (e, v)
            } else {
                (self.eval_raw(b, ply), -1)
            };
            vol_cp = vc;
            if is_root && vc >= 0 {
                self.root_vol_x = vc + 1;
            }
            raw_eval = re.clamp(-30000, 30000) as i16;
            has_raw_eval = true;
            static_eval = re + self.corr_at(b, ply);
            self.static_eval[ply] = static_eval;
            improving = if ply >= 2 && self.static_eval[ply - 2] != -INF {
                static_eval > self.static_eval[ply - 2]
            } else if ply >= 4 && self.static_eval[ply - 4] != -INF {
                static_eval > self.static_eval[ply - 4]
            } else {
                false
            };
            eval_score = static_eval;

            if tt_hit && tt_score.abs() < MATE_BOUND {
                if tt_bound == BOUND_EXACT
                    || (tt_bound == BOUND_LOWER && tt_score > eval_score)
                    || (tt_bound == BOUND_UPPER && tt_score < eval_score)
                {
                    eval_score = tt_score;
                }
            }
        } else {
            self.static_eval[ply] = -INF;
        }

        let vol_norm = if vol_cp >= 0 { ((vol_cp - 35) / 10).clamp(-3, 5) } else { 0 };

        let us = b.stm as usize;
        let mut list = MoveList::new();
        let mut scores = ScoreBuf::new();

        // Pre-move-loop forward pruning (strictly non-PV)
        if !IS_PV && !checked && !is_root && excluded_mv == Move::NULL {
            // 1. Razoring
            if depth <= 2 && eval_score + params::razor_mult() * depth <= alpha && alpha > -MATE_BOUND {
                let qv = self.qsearch(b, alpha, alpha + 1, ply);
                if self.stopped {
                    return 0;
                }
                if qv <= alpha {
                    return qv;
                }
            }

            // 2. Reverse Futility Pruning
            let mut rfp_margin = (if improving { params::rfp_imp() } else { params::rfp_nonimp() }) * depth
                + if tt_pv { params::rfp_ttpv() } else { 0 };
            if vol_norm != 0 {
                rfp_margin = (rfp_margin + vol_norm * params::rfp_vol_w()).max(20 * depth);
            }
            if depth <= 7 && eval_score - rfp_margin >= beta && beta.abs() < MATE_BOUND {
                return eval_score;
            }

            // 3. Null-Move Pruning
            if can_null
                && depth >= 3
                && eval_score >= beta
                && beta.abs() < MATE_BOUND
                && (ply as i32) >= self.nmp_min_ply
                && b.has_non_pawn_material(b.stm as usize)
            {
                let r = 3 + (depth >> 2) + ((eval_score - beta) / params::nmp_eval_div()).clamp(0, 3);
                self.ply_move[ply] = Move::NULL;
                self.ply_pt1[ply] = 0;
                let (oh, oep) = b.make_null();
                SHARED_TT.prefetch(b.hash);
                let next_ply = ply + 1;
                if next_ply < MAX_ACC_PLY {
                    self.acc.entries[next_ply].delta = NnueDelta::default();
                    self.acc.entries[next_ply].computed_pair = [false, false];
                }
                if next_ply < MAX_PLY {
                    self.plies_from_null[next_ply] = 0;
                    self.double_exts[next_ply] = self.double_exts[ply];
                }
                let ns = -self.negamax::<false>(
                    b,
                    depth - r,
                    -beta,
                    -beta + 1,
                    next_ply,
                    false,
                    !cut_node,
                );
                b.unmake_null(oh, oep);
                if self.stopped {
                    return 0;
                }
                if ns >= beta {
                    let mut verified = true;
                    if depth >= 14 && (ply as i32) < self.root_depth * 2 {
                        let prev_min = self.nmp_min_ply;
                        self.nmp_min_ply = (ply as i32) + (3 * (depth - r)) / 4;
                        let v = self.negamax::<false>(b, depth - r, beta - 1, beta, ply, false, false);
                        self.nmp_min_ply = prev_min;
                        if self.stopped {
                            return 0;
                        }
                        verified = v >= beta;
                    }
                    if verified {
                        return if ns >= MATE_BOUND { beta } else { ns };
                    }
                }
            }

            // 4. ProbCut (reuses node MoveList/ScoreBuf, zero redundant pin gen, TT-gated + TT-stored)
            let pb_beta = beta + params::probcut_margin();
            if depth >= 5
                && beta.abs() < MATE_BOUND
                && !(tt_hit && tt_depth >= depth - 3 && tt_bound != BOUND_LOWER && tt_score < pb_beta)
            {
                gen_captures_cp(b, &mut list, 0, pinned);
                self.score_captures(b, &list, &mut scores, tt_move);
                let next_ply = ply + 1;
                for i in 0..list.len {
                    let (m, _) = Self::pick_best(&mut list, &mut scores, i);
                    if !b.see_ge(m, pb_beta - static_eval) {
                        continue;
                    }
                    let pc = b.mailbox[m.from()] as usize;
                    self.ply_move[ply] = m;
                    self.ply_pt1[ply] = ((us * 6 + pc) * 64 + m.to() + 1) as u16;
                    let mut delta = NnueDelta::default();
                    let undo = b.make_undo_delta(m, Some(&mut delta));
                    SHARED_TT.prefetch(b.hash);
                    if next_ply < MAX_ACC_PLY {
                        self.acc.entries[next_ply].delta = delta;
                        self.acc.entries[next_ply].computed_pair = [false, false];
                    }
                    if next_ply < MAX_PLY {
                        self.plies_from_null[next_ply] =
                            self.plies_from_null[ply].saturating_add(1).min(b.halfmove);
                        self.double_exts[next_ply] = self.double_exts[ply];
                    }
                    let mut s = -self.qsearch(b, -pb_beta, -pb_beta + 1, next_ply);
                    if s >= pb_beta {
                        s = -self.negamax::<false>(
                            b,
                            depth - 4,
                            -pb_beta,
                            -pb_beta + 1,
                            next_ply,
                            false,
                            !cut_node,
                        );
                    }
                    b.unmake_undo(m, undo);
                    if self.stopped {
                        return 0;
                    }
                    if s >= pb_beta {
                        let mut store_s = s;
                        if store_s > MATE_BOUND {
                            store_s += ply as i32;
                        } else if store_s < -MATE_BOUND {
                            store_s -= ply as i32;
                        }
                        SHARED_TT.store(
                            b.hash,
                            m,
                            store_s.clamp(-31000, 31000) as i16,
                            raw_eval,
                            has_raw_eval,
                            (depth - 3).clamp(0, 127) as i8,
                            BOUND_LOWER,
                            tt_pv,
                        );
                        return s;
                    }
                }
            }
        }

        // IIR (non-root)
        if !is_root && depth >= 4 && tt_move == Move::NULL && excluded_mv == Move::NULL {
            depth -= 1;
        }

        if ply + 1 < MAX_PLY {
            self.killers[ply + 1] = [Move::NULL; 2];
        }

        let alpha_orig = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut moves_searched = 0usize;
        let mut quiets = [MaybeUninit::<Move>::uninit(); 64];
        let mut quiet_count = 0usize;
        let mut caps = [MaybeUninit::<(u8, u8, u8)>::uninit(); 32];
        let mut cap_count = 0usize;
        let next_ply = ply + 1;
        let pawn_threats = b.pawn_attacks_bb(us ^ 1);
        let mut threats = 0u64;
        let mut threats_init = false;
        let tt_capture = tt_move != Move::NULL && (tt_move.is_capture() || tt_move.is_promo());

        // Stage 0: TT move first (skips gen_legal completely on TT cutoffs!)
        let mut tried_tt = Move::NULL;
        if tt_move != Move::NULL && tt_move != excluded_mv && (!is_root || !self.is_root_excluded(tt_move)) && b.is_legal_tt_move(tt_move) {
            tried_tt = tt_move;

            let mut ext = 0i32;
            if !is_root
                && excluded_mv == Move::NULL
                && depth >= 7
                && tt_depth >= depth - 3
                && (tt_bound == BOUND_LOWER || tt_bound == BOUND_EXACT)
                && tt_score.abs() < MATE_BOUND
                && ply + 2 < MAX_PLY
            {
                let s_beta = (tt_score - (depth * params::sing_beta_mult_x10()) / 10).max(-MATE_BOUND);
                let s_depth = (depth - 1) >> 1;
                let saved_k = self.killers[ply];
                let saved_se = self.static_eval[ply];
                let saved_pm = self.ply_move[ply];
                let saved_pt1 = self.ply_pt1[ply];
                self.excluded[ply] = tt_move;
                let s_score = self.negamax::<false>(
                    b,
                    s_depth,
                    s_beta - 1,
                    s_beta,
                    ply,
                    false,
                    cut_node,
                );
                self.excluded[ply] = Move::NULL;
                self.killers[ply] = saved_k;
                self.static_eval[ply] = saved_se;
                self.ply_move[ply] = saved_pm;
                self.ply_pt1[ply] = saved_pt1;
                if self.stopped {
                    return 0;
                }
                if s_score < s_beta {
                    ext = 1;
                    if !IS_PV
                        && s_score < s_beta - params::sing_dext_margin()
                        && (ply as i32) < self.root_depth * 2
                        && self.double_exts[ply] < 6
                    {
                        ext = 2;
                    }
                } else if s_beta >= beta {
                    return s_beta;
                } else if tt_score >= beta {
                    ext = -1;
                }
            }

            let is_quiet = !tt_move.is_capture() && !tt_move.is_promo();
            let from = tt_move.from();
            let to = tt_move.to();
            let pc = b.mailbox[from] as usize;
            let cap_pc = if tt_move.flags() == FLAG_EP {
                PAWN as usize
            } else if tt_move.is_capture() {
                b.mailbox[to] as usize
            } else {
                NONE as usize
            };

            self.ply_move[ply] = tt_move;
            self.ply_pt1[ply] = ((us * 6 + pc) * 64 + to + 1) as u16;

            let mut delta = NnueDelta::default();
            let undo = b.make_undo_delta(tt_move, Some(&mut delta));
            SHARED_TT.prefetch(b.hash);
            if next_ply < MAX_ACC_PLY {
                self.acc.entries[next_ply].delta = delta;
                self.acc.entries[next_ply].computed_pair = [false, false];
            }
            if next_ply < MAX_PLY {
                self.plies_from_null[next_ply] =
                    self.plies_from_null[ply].saturating_add(1).min(b.halfmove);
                self.double_exts[next_ply] = self.double_exts[ply] + u8::from(ext == 2);
            }

            let root_nodes_start = self.nodes;
            let new_depth = depth - 1 + ext;
            if IS_PV {
                self.pv_len[next_ply] = 0;
            }
            let score = -self.negamax::<IS_PV>(
                b,
                new_depth,
                -beta,
                -alpha,
                next_ply,
                true,
                if IS_PV { false } else { !cut_node },
            );
            b.unmake_undo(tt_move, undo);
            if is_root {
                self.root_node_counts[(from << 6) | to] += self.nodes.saturating_sub(root_nodes_start);
            }
            if self.stopped {
                return 0;
            }

            moves_searched = 1;
            if is_quiet && quiet_count < 64 {
                unsafe { quiets.get_unchecked_mut(quiet_count).write(tt_move); }
                quiet_count += 1;
            } else if cap_pc < 6 && cap_count < 32 {
                unsafe {
                    caps.get_unchecked_mut(cap_count)
                        .write((pc as u8, to as u8, cap_pc as u8));
                }
                cap_count += 1;
            }

            best_score = score;
            best_move = tt_move;
            if score > alpha {
                alpha = score;
                if IS_PV && excluded_mv == Move::NULL {
                    self.pv_table[ply][0] = tt_move;
                    let clen = self.pv_len[next_ply];
                    for j in 0..clen {
                        self.pv_table[ply][1 + j] = self.pv_table[next_ply][j];
                    }
                    self.pv_len[ply] = clen + 1;
                }
                if alpha >= beta {
                    if is_quiet {
                        if self.killers[ply][0] != tt_move {
                            self.killers[ply][1] = self.killers[ply][0];
                            self.killers[ply][0] = tt_move;
                        }
                        if !threats_init {
                            threats = b.attacks_bb(us ^ 1);
                        }
                        self.update_quiet_histories(b, tt_move, ply, depth, &quiets, quiet_count, threats);
                    } else if cap_pc < 6 {
                        self.update_cap_histories(b, pc, to, cap_pc, depth, &caps, cap_count);
                    }

                    if excluded_mv == Move::NULL && (!is_root || self.root_excluded_len == 0) {
                        let mut store_s = best_score;
                        if store_s > MATE_BOUND {
                            store_s += ply as i32;
                        } else if store_s < -MATE_BOUND {
                            store_s -= ply as i32;
                        }
                        SHARED_TT.store(
                            b.hash,
                            best_move,
                            store_s.clamp(-31000, 31000) as i16,
                            raw_eval,
                            has_raw_eval,
                            depth.clamp(0, 127) as i8,
                            BOUND_LOWER,
                            tt_pv,
                        );
                        if !checked
                            && is_quiet
                            && !(best_score <= static_eval)
                            && best_score.abs() < MATE_BOUND
                            && static_eval.abs() < MATE_BOUND
                        {
                            self.update_corr(b, ply, best_score - static_eval, depth);
                        }
                    }
                    return best_score;
                }
            }
        }

        // True Staged Move Generation (single reused MoveList + ScoreBuf -> -1.75 KiB/ply stack):
        //   !checked: Stage 1 Good Captures -> Stage 2 Killers/Counter -> Stage 3 Quiets -> Stage 4 Bad Captures
        //    checked: Stage 5 All Evasions
        let mut stage: u8 = if checked { 5 } else { 1 };
        let mut stage_init = false;
        let mut skip_quiets = false;
        let promo_rank = if us == WHITE { 0x00FF_0000_0000_0000u64 } else { 0x0000_0000_0000_FF00u64 };
        let has_promo_pawn = (b.pieces[PAWN as usize] & b.colors[us] & promo_rank) != 0;
        let mut idx: usize = 0;
        let mut bad_caps: [MaybeUninit<(Move, i32)>; 64] = [MaybeUninit::uninit(); 64];
        let mut bad_len: usize = 0;
        let mut bad_idx: usize = 0;
        let mut special_moves: [(Move, i32); 3] = [(Move::NULL, 0); 3];
        let mut special_len: usize = 0;
        let mut special_idx: usize = 0;
        let mut any_legal = tried_tt != Move::NULL;

        loop {
            let (mv, m_score) = match stage {
                1 => {
                    if !stage_init {
                        stage_init = true;
                        idx = 0;
                        gen_captures_cp(b, &mut list, 0, pinned);
                        if list.len > 0 {
                            any_legal = true;
                            self.score_captures(b, &list, &mut scores, Move::NULL);
                        }
                    }
                    let mut picked: Option<(Move, i32)> = None;
                    while idx < list.len {
                        let (cand, cs) = Self::pick_best(&mut list, &mut scores, idx);
                        idx += 1;
                        if cand == tried_tt
                            || cand == excluded_mv
                            || (is_root && self.is_root_excluded(cand))
                        {
                            continue;
                        }
                        if cand.is_capture() && !cand.is_promo() {
                            let from_pc = (unsafe { *b.mailbox.get_unchecked(cand.from()) }) as usize;
                            let cap_pc = if cand.flags() == FLAG_EP {
                                PAWN as usize
                            } else {
                                (unsafe { *b.mailbox.get_unchecked(cand.to()) }) as usize
                            };
                            if SEE_VAL[from_pc] > SEE_VAL[cap_pc] && !b.see_ge(cand, 0) {
                                if bad_len < 64 {
                                    let payload = cs - (1 << 27);
                                    unsafe {
                                        bad_caps
                                            .get_unchecked_mut(bad_len)
                                            .write((cand, -(1 << 20) + payload));
                                    }
                                    bad_len += 1;
                                }
                                continue;
                            }
                        }
                        picked = Some((cand, cs));
                        break;
                    }
                    if let Some(pair) = picked {
                        pair
                    } else {
                        stage = 2;
                        stage_init = false;
                        continue;
                    }
                }
                2 => {
                    if skip_quiets {
                        stage = if has_promo_pawn { 3 } else { 4 };
                        stage_init = false;
                        continue;
                    }
                    if !stage_init {
                        stage_init = true;
                        let k1 = self.killers[ply][0];
                        let k2 = self.killers[ply][1];
                        let counter = if ply >= 1 && self.ply_move[ply - 1] != Move::NULL {
                            let pm = self.ply_move[ply - 1];
                            self.counter_moves[us][pm.from()][pm.to()]
                        } else {
                            Move::NULL
                        };
                        for (sm, sc) in [
                            (k1, 1 << 25),
                            (k2, (1 << 25) - 1),
                            (counter, (1 << 25) - 2),
                        ] {
                            if sm == Move::NULL
                                || sm.is_capture()
                                || sm.is_promo()
                                || sm == tried_tt
                                || sm == excluded_mv
                                || (is_root && self.is_root_excluded(sm))
                            {
                                continue;
                            }
                            let mut dup = false;
                            for j in 0..special_len {
                                if special_moves[j].0 == sm {
                                    dup = true;
                                    break;
                                }
                            }
                            if !dup && b.is_legal_tt_move(sm) {
                                special_moves[special_len] = (sm, sc);
                                special_len += 1;
                                any_legal = true;
                            }
                        }
                    }
                    if special_idx < special_len {
                        let pair = special_moves[special_idx];
                        special_idx += 1;
                        pair
                    } else {
                        stage = 3;
                        stage_init = false;
                        continue;
                    }
                }
                3 => {
                    if !stage_init {
                        stage_init = true;
                        if skip_quiets && !has_promo_pawn {
                            stage = 4;
                            continue;
                        }
                        idx = 0;
                        gen_quiets_cp(b, &mut list, pinned);
                        if list.len > 0 {
                            any_legal = true;
                            if !threats_init {
                                threats = b.attacks_bb(us ^ 1);
                                threats_init = true;
                            }
                            self.score_quiets(b, &list, &mut scores, ply, threats, pawn_threats);
                        }
                    }
                    let mut picked: Option<(Move, i32)> = None;
                    while idx < list.len {
                        let (cand, cs) = Self::pick_best(&mut list, &mut scores, idx);
                        idx += 1;
                        if skip_quiets && !cand.is_promo() {
                            // Promos are scored >= (1 << 26) and picked first; all remaining moves are quiets.
                            idx = list.len;
                            break;
                        }
                        if cand == tried_tt
                            || cand == excluded_mv
                            || (is_root && self.is_root_excluded(cand))
                        {
                            continue;
                        }
                        let mut dup = false;
                        for j in 0..special_len {
                            if special_moves[j].0 == cand {
                                dup = true;
                                break;
                            }
                        }
                        if dup {
                            continue;
                        }
                        picked = Some((cand, cs));
                        break;
                    }
                    if let Some(pair) = picked {
                        pair
                    } else {
                        stage = 4;
                        continue;
                    }
                }
                4 => {
                    if bad_idx < bad_len {
                        let pair = unsafe { bad_caps.get_unchecked(bad_idx).assume_init() };
                        bad_idx += 1;
                        pair
                    } else {
                        break;
                    }
                }
                _ => {
                    if !stage_init {
                        stage_init = true;
                        idx = 0;
                        gen_captures_cp(b, &mut list, checkers, pinned);
                        if list.len == 0 {
                            return -MATE + (ply as i32);
                        }
                        any_legal = true;
                        self.score_moves(b, &list, &mut scores, Move::NULL, ply, false);
                    }
                    let mut picked: Option<(Move, i32)> = None;
                    while idx < list.len {
                        let (cand, cs) = Self::pick_best(&mut list, &mut scores, idx);
                        idx += 1;
                        if cand == tried_tt
                            || cand == excluded_mv
                            || (is_root && self.is_root_excluded(cand))
                        {
                            continue;
                        }
                        picked = Some((cand, cs));
                        break;
                    }
                    if let Some(pair) = picked {
                        pair
                    } else {
                        break;
                    }
                }
            };

            let is_quiet = !mv.is_capture() && !mv.is_promo();
            let from = mv.from();
            let to = mv.to();
            let pc = b.mailbox[from] as usize;
            let gives_chk = b.gives_check(mv);
            let pt_bonus = if is_quiet && m_score < (1 << 24) && pc != PAWN as usize {
                if ((pawn_threats >> from) & 1) != 0 && ((pawn_threats >> to) & 1) == 0 {
                    3500
                } else if ((pawn_threats >> to) & 1) != 0 {
                    -3500
                } else {
                    0
                }
            } else {
                0
            };
            let raw_hist = m_score - pt_bonus;

            if !IS_PV && !is_root && !checked && !gives_chk && moves_searched > 0 && best_score > -MATE_BOUND {
                if is_quiet {
                    if depth <= 4 {
                        let lim = if improving {
                            LMP_COUNTS[depth as usize]
                        } else {
                            (LMP_COUNTS[depth as usize] >> 1) + 2
                        };
                        if quiet_count >= lim && m_score < (1 << 24) {
                            skip_quiets = true;
                            continue;
                        }
                    }
                    let fut_margin = params::fut_base()
                        + params::fut_lin() * depth
                        + (params::fut_quad() * depth * (depth - 1)) / 2;
                    if depth <= 5
                        && eval_score + fut_margin <= alpha
                        && alpha.abs() < MATE_BOUND
                    {
                        skip_quiets = true;
                        continue;
                    }
                    if depth <= 3 && raw_hist < -params::hist_prune_mult() * depth {
                        continue;
                    }
                    if depth <= 6 && !b.see_ge(mv, -params::see_quiet_mult() * depth) {
                        continue;
                    }
                } else if depth <= 4
                    && m_score < 0
                    && !mv.is_promo()
                    && !b.see_ge(mv, -80 * depth * depth)
                {
                    continue;
                }
            }

            let cap_pc = if mv.flags() == FLAG_EP {
                PAWN as usize
            } else if mv.is_capture() {
                b.mailbox[to] as usize
            } else {
                NONE as usize
            };

            self.ply_move[ply] = mv;
            self.ply_pt1[ply] = ((us * 6 + pc) * 64 + to + 1) as u16;

            let mut delta = NnueDelta::default();
            let undo = b.make_undo_delta(mv, Some(&mut delta));
            SHARED_TT.prefetch(b.hash);
            if next_ply < MAX_ACC_PLY {
                self.acc.entries[next_ply].delta = delta;
                self.acc.entries[next_ply].computed_pair = [false, false];
            }
            if next_ply < MAX_PLY {
                self.plies_from_null[next_ply] =
                    self.plies_from_null[ply].saturating_add(1).min(b.halfmove);
                self.double_exts[next_ply] = self.double_exts[ply];
            }

            moves_searched += 1;
            if is_quiet && quiet_count < 64 {
                unsafe { quiets.get_unchecked_mut(quiet_count).write(mv); }
                quiet_count += 1;
            } else if cap_pc < 6 && cap_count < 32 {
                unsafe {
                    caps.get_unchecked_mut(cap_count)
                        .write((pc as u8, to as u8, cap_pc as u8));
                }
                cap_count += 1;
            }

            let root_nodes_start = self.nodes;
            let new_depth = depth - 1;
            let mut score: i32;

            if moves_searched == 1 {
                if IS_PV {
                    self.pv_len[next_ply] = 0;
                }
                score = -self.negamax::<IS_PV>(
                    b,
                    new_depth,
                    -beta,
                    -alpha,
                    next_ply,
                    true,
                    if IS_PV { false } else { !cut_node },
                );
            } else {
                let mut reduce = 0i32;
                if depth >= 3 && moves_searched > 2 && is_quiet && !checked {
                    let d = (depth as usize).min(63);
                    let m_idx = moves_searched.min(63);
                    let mut r = self.lmr[d][m_idx];
                    if tt_pv {
                        r -= params::lmr_ttpv();
                    }
                    if IS_PV {
                        r -= params::lmr_pv();
                    }
                    if cut_node {
                        r += params::lmr_cut();
                    }
                    if !improving {
                        r += params::lmr_nonimp();
                    }
                    if tt_capture {
                        r += params::lmr_ttcap();
                    }
                    if vol_norm != 0 {
                        r -= vol_norm * params::lmr_vol_w();
                    }
                    if m_score >= (1 << 25) - 2 {
                        r -= 1024;
                    } else {
                        r -= (raw_hist * 1024) / params::lmr_hist_div();
                    }
                    if gives_chk {
                        r -= 1024;
                    }
                    if pc != PAWN as usize {
                        if ((pawn_threats >> from) & 1) != 0 && ((pawn_threats >> to) & 1) == 0 {
                            r -= 1024;
                        } else if ((pawn_threats >> to) & 1) != 0 {
                            r += 1024;
                        }
                    }
                    reduce = (r >> 10).clamp(0, (new_depth - 1).max(0));
                } else if !is_quiet && !mv.is_promo() && depth >= 3 && moves_searched > 2 && !checked {
                    let d = (depth as usize).min(63);
                    let m_idx = moves_searched.min(63);
                    let ch = if cap_pc < 6 {
                        self.cap_hist[(us * 6 + pc) * 64 + to][cap_pc] as i32
                    } else {
                        0
                    };
                    let mut r = self.lmr[d][m_idx] - 1024 + (if m_score < 0 { 1024 } else { 0 }) - (ch * 1024) / params::lmr_cap_hist_div();
                    if tt_pv {
                        r -= params::lmr_ttpv();
                    }
                    if cut_node {
                        r += params::lmr_cut();
                    }
                    reduce = (r >> 10).clamp(0, (new_depth - 1).max(0));
                }

                score = -self.negamax::<false>(
                    b,
                    new_depth - reduce,
                    -alpha - 1,
                    -alpha,
                    next_ply,
                    true,
                    true,
                );
                let mut pv_depth = new_depth;
                if score > alpha && reduce > 0 {
                    let do_deeper = score > best_score + params::lmr_deeper_margin() + 2 * new_depth;
                    let do_shallower = score < best_score + new_depth;
                    if do_deeper {
                        pv_depth = new_depth + 1;
                    }
                    let research_depth = (new_depth + i32::from(do_deeper) - i32::from(do_shallower)).max(1);
                    score = -self.negamax::<false>(
                        b,
                        research_depth,
                        -alpha - 1,
                        -alpha,
                        next_ply,
                        true,
                        !cut_node,
                    );
                }
                if IS_PV && score > alpha && score < beta {
                    self.pv_len[next_ply] = 0;
                    score = -self.negamax::<true>(
                        b,
                        pv_depth,
                        -beta,
                        -alpha,
                        next_ply,
                        true,
                        false,
                    );
                }
            }

            b.unmake_undo(mv, undo);
            if is_root {
                self.root_node_counts[(from << 6) | to] += self.nodes.saturating_sub(root_nodes_start);
            }
            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if IS_PV && excluded_mv == Move::NULL {
                        self.pv_table[ply][0] = mv;
                        let clen = self.pv_len[next_ply];
                        for j in 0..clen {
                            self.pv_table[ply][1 + j] = self.pv_table[next_ply][j];
                        }
                        self.pv_len[ply] = clen + 1;
                    }
                    if alpha >= beta {
                        if is_quiet {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            if !threats_init {
                                threats = b.attacks_bb(us ^ 1);
                            }
                            self.update_quiet_histories(b, mv, ply, depth, &quiets, quiet_count, threats);
                        } else if cap_pc < 6 {
                            self.update_cap_histories(b, pc, to, cap_pc, depth, &caps, cap_count);
                        }
                        break;
                    }
                }
            }
        }

        if !any_legal {
            return if checked { -MATE + (ply as i32) } else { 0 };
        }

        if moves_searched == 0 {
            return if excluded_mv != Move::NULL {
                alpha
            } else if checked {
                -MATE + (ply as i32)
            } else {
                0
            };
        }

        if excluded_mv == Move::NULL && (!is_root || self.root_excluded_len == 0) {
            let mut store_s = best_score;
            if store_s > MATE_BOUND {
                store_s += ply as i32;
            } else if store_s < -MATE_BOUND {
                store_s -= ply as i32;
            }
            let bound = if best_score >= beta {
                BOUND_LOWER
            } else if best_score > alpha_orig {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            SHARED_TT.store(
                b.hash,
                best_move,
                store_s.clamp(-31000, 31000) as i16,
                raw_eval,
                has_raw_eval,
                depth.clamp(0, 127) as i8,
                bound,
                tt_pv,
            );

            let best_is_quiet = best_move == Move::NULL
                || (!best_move.is_capture() && !best_move.is_promo());
            let corr_bound_ok = !(best_score >= beta && best_score <= static_eval)
                && !(best_score <= alpha_orig && best_score >= static_eval);
            if !checked
                && best_is_quiet
                && corr_bound_ok
                && best_score.abs() < MATE_BOUND
                && static_eval.abs() < MATE_BOUND
            {
                self.update_corr(b, ply, best_score - static_eval, depth);
            }
        }

        best_score
    }

    pub fn search<F>(
        &mut self,
        b: &mut Board,
        limits: SearchLimits,
        now_fn: Option<fn() -> u64>,
        mut on_info: F,
    ) -> SearchResult
    where
        F: FnMut(&SearchInfo),
    {
        self.init();
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-smp")))]
        SHARED_TT.new_search();
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-smp"))]
        if self.thread_id == 0 {
            SHARED_TT.new_search();
        }
        self.now_fn = now_fn;
        let start_ms = self.now_ms();
        let init_pondering = self.ponder_active.is_some_and(|f| f());
        self.ponder_hit_pending = init_pondering;
        self.ponder_hit_ms = 0;
        self.saved_hard_ms = limits.hard_ms;
        self.hard_deadline_ms = if !init_pondering && limits.hard_ms > 0 {
            start_ms.saturating_add(limits.hard_ms).max(1)
        } else {
            0
        };
        let mut active_start_ms = start_ms;
        let mut soft_deadline_ms = if !init_pondering && limits.soft_ms > 0 {
            start_ms.saturating_add(limits.soft_ms).max(1)
        } else {
            0
        };
        let mut ponder_resumed = !init_pondering;
        self.max_nodes = limits.max_nodes;
        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.root_vol_x = 0;
        self.root_excluded = [Move::NULL; 4];
        self.root_excluded_len = 0;
        self.excluded = [Move::NULL; MAX_PLY];
        self.ply_move = [Move::NULL; MAX_PLY];
        self.ply_pt1 = [0; MAX_PLY];
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.plies_from_null[0] = b.halfmove;
        self.double_exts[0] = 0;
        self.nmp_min_ply = 0;
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    for th in 0..4 {
                        let v = self.history[c][f][t][th];
                        self.history[c][f][t][th] = v - (v >> 3);
                    }
                }
            }
        }

        self.acc.reset_root(b);

        let mut root_list = MoveList::new();
        gen_legal(b, &mut root_list);
        for i in 0..root_list.len {
            let rm = root_list.get(i);
            self.root_node_counts[(rm.from() << 6) | rm.to()] = 0;
        }
        if root_list.len == 0 {
            return SearchResult {
                best_move: Move::NULL,
                score: 0,
                depth: 0,
                seldepth: 0,
                nodes: 0,
                time_ms: 0,
                pv: [Move::NULL; MAX_PLY],
                pv_len: 0,
            };
        }

        let mut best_move = root_list.get(0);
        let mut best_score = 0i32;
        let mut best_pv = [Move::NULL; MAX_PLY];
        best_pv[0] = best_move;
        let mut best_pv_len = 1usize;
        let mut completed_depth = 0i32;

        let max_depth = if limits.max_depth > 0 {
            limits.max_depth.min(MAX_PLY as i32 - 4)
        } else {
            MAX_PLY as i32 - 4
        };
        let mut prev_best_move = Move::NULL;
        let mut prev_best_score = 0i32;
        let mut bm_stability = 0u32;

        for depth in 1..=max_depth {
            if self.thread_id > 0 && depth >= 4 && ((depth as u16 + self.thread_id) % 3 == 0) {
                continue;
            }
            self.root_depth = depth;
            self.seldepth = 0;

            let mut delta = params::asp_delta();
            if self.thread_id > 0 {
                delta += (self.thread_id as i32 & 3) * 6;
            }
            let (mut alpha, mut beta) = if depth >= 5 && best_score.abs() < MATE_BOUND {
                (best_score - delta, best_score + delta)
            } else {
                (-INF, INF)
            };

            let mut score: i32;
            loop {
                score = self.negamax::<true>(b, depth, alpha, beta, 0, true, false);
                if self.stopped {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (alpha - delta).max(-INF);
                    delta = delta + (delta >> 1);
                    if delta > 1500 {
                        alpha = -INF;
                    }
                } else if score >= beta {
                    if self.pv_len[0] > 0 && self.pv_table[0][0] != Move::NULL {
                        best_move = self.pv_table[0][0];
                        best_pv_len = self.pv_len[0];
                        best_pv[..best_pv_len].copy_from_slice(&self.pv_table[0][..best_pv_len]);
                    }
                    beta = (beta + delta).min(INF);
                    delta = delta + (delta >> 1);
                    if delta > 1500 {
                        beta = INF;
                    }
                } else {
                    break;
                }
            }

            if self.stopped {
                break;
            }

            completed_depth = depth;
            best_score = score;
            if self.pv_len[0] > 0 && self.pv_table[0][0] != Move::NULL {
                best_move = self.pv_table[0][0];
                best_pv_len = self.pv_len[0];
                best_pv[..best_pv_len].copy_from_slice(&self.pv_table[0][..best_pv_len]);
            }
            if depth >= 2 {
                if best_move == prev_best_move {
                    bm_stability = (bm_stability + 1).min(8);
                } else {
                    bm_stability = 0;
                }
            }
            let score_drop = if depth >= 6 { prev_best_score - best_score } else { 0 };
            prev_best_move = best_move;
            prev_best_score = best_score;

            let elapsed = self.now_ms().saturating_sub(start_ms);
            let info = SearchInfo {
                depth,
                seldepth: self.seldepth,
                score: best_score,
                nodes: self.nodes,
                time_ms: elapsed,
                pv: best_pv,
                pv_len: best_pv_len,
            };
            if self.thread_id == 0 {
                on_info(&info);
            }

            let pondering_now = self.ponder_active.is_some_and(|f| f());
            if !pondering_now {
                if self.ponder_hit_pending {
                    self.ponder_hit_pending = false;
                    let now = self.now_ms();
                    self.ponder_hit_ms = now;
                    self.hard_deadline_ms = if self.saved_hard_ms > 0 {
                        now.saturating_add(self.saved_hard_ms).max(1)
                    } else {
                        0
                    };
                }
                if !ponder_resumed {
                    ponder_resumed = true;
                    active_start_ms = if self.ponder_hit_ms != 0 {
                        self.ponder_hit_ms
                    } else {
                        self.now_ms()
                    };
                    soft_deadline_ms = if limits.soft_ms > 0 {
                        active_start_ms.saturating_add(limits.soft_ms).max(1)
                    } else {
                        0
                    };
                }
                if root_list.len == 1 && depth >= 4 && limits.max_depth == 0 {
                    break;
                }
                if best_score.abs() > MATE_BOUND && depth >= 4 && limits.max_depth == 0 {
                    break;
                }
                if soft_deadline_ms != 0 {
                    let now = self.now_ms();
                    if limits.soft_ms > 0 && limits.hard_ms > limits.soft_ms && depth >= 5 {
                        let bm_nodes = self.root_node_counts[(best_move.from() << 6) | best_move.to()];
                        let bm_frac = (bm_nodes as f64) / (self.nodes.max(1) as f64);
                        let node_base = (params::tm_node_base() as f64) * 0.01;
                        let node_slope = (params::tm_node_slope() as f64) * 0.01;
                        let node_scale = if depth >= 7 {
                            (node_base - node_slope * bm_frac).clamp(0.55, node_base)
                        } else {
                            1.0
                        };
                        let stab_scale = match bm_stability {
                            0 => 1.25,
                            1 => 1.05,
                            2 => 0.94,
                            3 => 0.85,
                            _ => 0.78,
                        };
                        let drop_scale = if score_drop > 15 {
                            1.0 + (score_drop.min(120) as f64) * (params::tm_drop_scale() as f64) * 0.0001
                        } else {
                            1.0
                        };
                        let vol_scale = if self.root_vol_x > 0 {
                            let rvol = self.root_vol_x - 1;
                            (1.0 + ((rvol - 30) as f64) * (params::tm_vol_w() as f64) * 0.0001).clamp(0.85, 1.35)
                        } else {
                            1.0
                        };
                        let eff_soft = ((limits.soft_ms as f64) * node_scale * stab_scale * drop_scale * vol_scale)
                            .clamp((limits.soft_ms as f64) * 0.35, (limits.hard_ms as f64) * 0.85)
                            as u64;
                        if now.saturating_sub(active_start_ms) >= eff_soft {
                            break;
                        }
                    } else if now >= soft_deadline_ms {
                        break;
                    }
                }
            }
        }

        SearchResult {
            best_move,
            score: best_score,
            depth: completed_depth,
            seldepth: self.seldepth,
            nodes: self.nodes,
            time_ms: self.now_ms().saturating_sub(start_ms),
            pv: best_pv,
            pv_len: best_pv_len,
        }
    }

    /// Multi-PV iterative deepening (1..=4 lines). When `multi_pv <= 1`, delegates to `search`.
    /// Writes completed lines sorted by score into `out_lines[0..count]` and returns `(SearchResult, count)`.
    pub fn search_multipv<F>(
        &mut self,
        b: &mut Board,
        limits: SearchLimits,
        multi_pv: usize,
        now_fn: Option<fn() -> u64>,
        out_lines: &mut [MultiPvEntry; 4],
        mut on_line: F,
    ) -> (SearchResult, usize)
    where
        F: FnMut(usize, &SearchInfo),
    {
        self.root_excluded = [Move::NULL; 4];
        self.root_excluded_len = 0;

        if multi_pv <= 1 {
            let res = self.search(b, limits, now_fn, |info| on_line(0, info));
            out_lines[0] = MultiPvEntry {
                score: res.score,
                pv: res.pv,
                pv_len: res.pv_len,
            };
            let cnt = if res.best_move != Move::NULL { 1 } else { 0 };
            return (res, cnt);
        }

        self.init();
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm-smp")))]
        SHARED_TT.new_search();
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-smp"))]
        if self.thread_id == 0 {
            SHARED_TT.new_search();
        }
        self.now_fn = now_fn;
        let start_ms = self.now_ms();
        self.hard_deadline_ms = if limits.hard_ms > 0 {
            start_ms.saturating_add(limits.hard_ms).max(1)
        } else {
            0
        };
        let soft_deadline_ms = if limits.soft_ms > 0 {
            start_ms.saturating_add(limits.soft_ms).max(1)
        } else {
            0
        };
        self.max_nodes = limits.max_nodes;
        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.excluded = [Move::NULL; MAX_PLY];
        self.ply_move = [Move::NULL; MAX_PLY];
        self.ply_pt1 = [0; MAX_PLY];
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.plies_from_null[0] = b.halfmove;
        self.double_exts[0] = 0;
        self.nmp_min_ply = 0;

        self.acc.reset_root(b);

        let mut root_list = MoveList::new();
        gen_legal(b, &mut root_list);
        if root_list.len == 0 {
            return (
                SearchResult {
                    best_move: Move::NULL,
                    score: 0,
                    depth: 0,
                    seldepth: 0,
                    nodes: 0,
                    time_ms: 0,
                    pv: [Move::NULL; MAX_PLY],
                    pv_len: 0,
                },
                0,
            );
        }

        let k = multi_pv.min(4).min(root_list.len);
        for i in 0..k {
            out_lines[i] = MultiPvEntry::empty();
            out_lines[i].pv[0] = root_list.get(i);
            out_lines[i].pv_len = 1;
        }

        let mut completed_depth = 0i32;
        let max_depth = if limits.max_depth > 0 {
            limits.max_depth.min(MAX_PLY as i32 - 4)
        } else {
            MAX_PLY as i32 - 4
        };

        for depth in 1..=max_depth {
            if self.thread_id > 0 && depth >= 4 && ((depth as u16 + self.thread_id) % 3 == 0) {
                continue;
            }
            self.root_depth = depth;
            self.seldepth = 0;
            self.root_excluded = [Move::NULL; 4];
            self.root_excluded_len = 0;

            let mut iter_lines = [MultiPvEntry::empty(); 4];
            let mut iter_done = 0usize;

            for rank in 0..k {
                let score = self.negamax::<true>(b, depth, -INF, INF, 0, true, false);
                if self.stopped {
                    break;
                }
                if self.pv_len[0] == 0 || self.pv_table[0][0] == Move::NULL {
                    break;
                }
                let mv = self.pv_table[0][0];
                let len = self.pv_len[0];
                iter_lines[rank].score = score;
                iter_lines[rank].pv_len = len;
                iter_lines[rank].pv[..len].copy_from_slice(&self.pv_table[0][..len]);
                self.root_excluded[rank] = mv;
                self.root_excluded_len = rank + 1;
                iter_done = rank + 1;
            }

            self.root_excluded = [Move::NULL; 4];
            self.root_excluded_len = 0;

            if self.stopped && iter_done < k {
                // Keep completed rank-0 improvement if we finished at least line #1 at depth 1
                if completed_depth == 0 && iter_done > 0 {
                    for i in 0..iter_done {
                        out_lines[i] = iter_lines[i];
                    }
                    completed_depth = depth;
                }
                break;
            }

            // Sort completed lines descending by score
            for i in 0..iter_done {
                for j in (i + 1)..iter_done {
                    if iter_lines[j].score > iter_lines[i].score {
                        iter_lines.swap(i, j);
                    }
                }
            }
            for i in 0..iter_done {
                out_lines[i] = iter_lines[i];
            }
            completed_depth = depth;

            let elapsed = self.now_ms().saturating_sub(start_ms);
            if self.thread_id == 0 {
                for rank in 0..iter_done {
                    let info = SearchInfo {
                        depth,
                        seldepth: self.seldepth,
                        score: out_lines[rank].score,
                        nodes: self.nodes,
                        time_ms: elapsed,
                        pv: out_lines[rank].pv,
                        pv_len: out_lines[rank].pv_len,
                    };
                    on_line(rank, &info);
                }
            }

            if root_list.len == 1 && depth >= 4 && limits.max_depth == 0 {
                break;
            }
            if out_lines[0].score.abs() > MATE_BOUND && depth >= 4 && limits.max_depth == 0 {
                break;
            }
            if soft_deadline_ms != 0 && self.now_ms() >= soft_deadline_ms {
                break;
            }
        }

        let res = SearchResult {
            best_move: out_lines[0].pv[0],
            score: out_lines[0].score,
            depth: completed_depth,
            seldepth: self.seldepth,
            nodes: self.nodes,
            time_ms: self.now_ms().saturating_sub(start_ms),
            pv: out_lines[0].pv,
            pv_len: out_lines[0].pv_len,
        };
        let mut completed_k = 0usize;
        for i in 0..k {
            if out_lines[i].pv_len > 0 && out_lines[i].pv[0] != Move::NULL {
                completed_k += 1;
            } else {
                break;
            }
        }
        (res, completed_k)
    }
}
