//! Modern alpha-beta search engine (#![no_std] compatible):
//! - 4-way cache-line-aligned TT with static_eval caching & hardware prefetch
//! - TT-first staged move picking (skips gen_legal on TT cutoffs)
//! - Lazy i16 SIMD NNUE with NNZ L2 zero-skipping (PeSTO fallback if unloaded)
//! - 3-Table Correction History (Pawn + White Non-Pawn + Black Non-Pawn)
//! - CutNode-aware LMR, IIR, Razoring, RFP, NMP, ProbCut, guarded !IS_PV pruning
//! - Singular + Double + Negative Extensions & Multi-Cut
//! - Butterfly + 1-Ply & 2-Ply Continuation History + Capture History

use crate::board::{Board, NnueDelta, SEE_VAL};
use crate::eval::eval_pesto_stm;
use crate::movegen::{gen_captures, gen_legal};
use crate::nnue::{nnue_loaded, AccStack, MAX_ACC_PLY};
use crate::tt::{TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER, EVAL_NONE};
use crate::types::*;
use core::cell::UnsafeCell;

pub const MAX_PLY: usize = 96;
pub const INF: i32 = 30000;
pub const MATE: i32 = 29000;
pub const MATE_BOUND: i32 = 28000;

const CORR_BITS: usize = 14;
const CORR_SIZE: usize = 1 << CORR_BITS;
const CORR_MASK: usize = CORR_SIZE - 1;
const CORR_GRAIN: i32 = 256;
const CORR_MAX: i32 = 256 * CORR_GRAIN;

const HIST_MAX: i32 = 16384;
const FUTILITY_MARGIN: [i32; 6] = [0, 105, 210, 325, 450, 580];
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

pub struct EngineState {
    pub tt: TranspositionTable,
    pub acc: AccStack,
    pub lmr: [[i32; 64]; 64],
    pub lmr_init: bool,

    // Histories
    pub history: [[[i16; 64]; 64]; 2],
    pub cont_hist: [[i16; 384]; 384], // piece_to = (color*6 + pc)*64 + to -> actually 768x768? Use 384 = pc*64 + to (same-side/opp compact)
    pub cap_hist: [[i16; 6]; 768],
    pub killers: [[Move; 2]; MAX_PLY],
    pub counter_moves: [[[Move; 64]; 64]; 2],

    // 3-Table Correction History
    pub pawn_corr: [[i32; CORR_SIZE]; 2],
    pub np_corr: [[[i32; CORR_SIZE]; 2]; 2],

    // Search stack
    pub static_eval: [i32; MAX_PLY],
    pub excluded: [Move; MAX_PLY],
    pub ply_move: [Move; MAX_PLY],
    pub ply_pt: [usize; MAX_PLY], // 0..383 or 384 = none
    pub pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pub pv_len: [usize; MAX_PLY],

    // Game + search hash stack for repetition detection
    pub hash_hist: [u64; 1024],
    pub game_ply: usize,

    // Control & counters
    pub nodes: u64,
    pub seldepth: i32,
    pub root_depth: i32,
    pub stopped: bool,
    pub hard_deadline_ms: u64,
    pub max_nodes: u64,
    pub now_fn: Option<fn() -> u64>,
}

static ENGINE: SyncCell<EngineState> = SyncCell::new(EngineState {
    tt: TranspositionTable::new(),
    acc: AccStack::new(),
    lmr: [[0; 64]; 64],
    lmr_init: false,
    history: [[[0; 64]; 64]; 2],
    cont_hist: [[0; 384]; 384],
    cap_hist: [[0; 6]; 768],
    killers: [[Move::NULL; 2]; MAX_PLY],
    counter_moves: [[[Move::NULL; 64]; 64]; 2],
    pawn_corr: [[0; CORR_SIZE]; 2],
    np_corr: [[[0; CORR_SIZE]; 2]; 2],
    static_eval: [0; MAX_PLY],
    excluded: [Move::NULL; MAX_PLY],
    ply_move: [Move::NULL; MAX_PLY],
    ply_pt: [384; MAX_PLY],
    pv_table: [[Move::NULL; MAX_PLY]; MAX_PLY],
    pv_len: [0; MAX_PLY],
    hash_hist: [0; 1024],
    game_ply: 0,
    nodes: 0,
    seldepth: 0,
    root_depth: 0,
    stopped: false,
    hard_deadline_ms: u64::MAX,
    max_nodes: u64::MAX,
    now_fn: None,
});

#[inline(always)]
pub fn engine_mut() -> &'static mut EngineState {
    unsafe { &mut *ENGINE.get() }
}

/// Pure #![no_std] natural logarithm approximation (accurate to <1e-3 for x >= 1).
fn approx_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let mant_bits = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000;
    let m = f64::from_bits(mant_bits); // in [1.0, 2.0)
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0 * y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 / 7.0)));
    (exp as f64) * 0.693_147_180_559_945_3 + ln_m
}

impl EngineState {
    pub fn init(&mut self) {
        if self.lmr_init {
            return;
        }
        for d in 1..64usize {
            for m in 1..64usize {
                let r = 0.75 + approx_ln(d as f64) * approx_ln(m as f64) / 2.25;
                self.lmr[d][m] = r as i32;
            }
        }
        self.lmr_init = true;
    }

    pub fn new_game(&mut self) {
        self.init();
        self.tt.clear();
        self.history = [[[0; 64]; 64]; 2];
        self.cont_hist = [[0; 384]; 384];
        self.cap_hist = [[0; 6]; 768];
        self.killers = [[Move::NULL; 2]; MAX_PLY];
        self.counter_moves = [[[Move::NULL; 64]; 64]; 2];
        self.pawn_corr = [[0; CORR_SIZE]; 2];
        self.np_corr = [[[0; CORR_SIZE]; 2]; 2];
        self.game_ply = 0;
    }

    pub fn set_game_history(&mut self, hashes: &[u64]) {
        let n = if hashes.len() > 900 { 900 } else { hashes.len() };
        self.hash_hist[..n].copy_from_slice(&hashes[..n]);
        self.game_ply = n;
    }

    #[inline(always)]
    fn now_ms(&self) -> u64 {
        match self.now_fn {
            Some(f) => f(),
            None => 0,
        }
    }

    #[inline(always)]
    fn check_limits(&mut self) -> bool {
        if self.nodes >= self.max_nodes {
            self.stopped = true;
            return true;
        }
        if (self.nodes & 2047) == 0 && self.hard_deadline_ms != u64::MAX {
            if self.now_ms() >= self.hard_deadline_ms {
                self.stopped = true;
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn is_repetition(&self, hash: u64, halfmove: u16, cur_idx: usize) -> bool {
        let back = (halfmove as usize).min(cur_idx);
        let start = cur_idx - back;
        let mut i = cur_idx;
        while i >= start + 2 {
            i -= 2;
            if unsafe { *self.hash_hist.get_unchecked(i) } == hash {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn corr_at(&self, b: &Board) -> i32 {
        let us = b.stm as usize;
        let p_idx = (b.pawn_hash as usize) & CORR_MASK;
        let w_idx = (b.non_pawn_hash[WHITE] as usize) & CORR_MASK;
        let b_idx = (b.non_pawn_hash[BLACK] as usize) & CORR_MASK;
        let sum = unsafe {
            *self.pawn_corr.get_unchecked(us).get_unchecked(p_idx)
                + (*self.np_corr.get_unchecked(us).get_unchecked(WHITE).get_unchecked(w_idx) >> 1)
                + (*self.np_corr.get_unchecked(us).get_unchecked(BLACK).get_unchecked(b_idx) >> 1)
        };
        (sum / CORR_GRAIN).clamp(-300, 300)
    }

    #[inline(always)]
    fn update_corr(&mut self, b: &Board, diff: i32, depth: i32) {
        let us = b.stm as usize;
        let w = (depth + 1).min(16);
        let d = diff.clamp(-512, 512) * w;

        let p_idx = (b.pawn_hash as usize) & CORR_MASK;
        let pe = unsafe { self.pawn_corr.get_unchecked_mut(us).get_unchecked_mut(p_idx) };
        *pe = (*pe + d).clamp(-CORR_MAX, CORR_MAX);

        let w_idx = (b.non_pawn_hash[WHITE] as usize) & CORR_MASK;
        let we = unsafe {
            self.np_corr
                .get_unchecked_mut(us)
                .get_unchecked_mut(WHITE)
                .get_unchecked_mut(w_idx)
        };
        *we = (*we + d).clamp(-CORR_MAX, CORR_MAX);

        let b_idx = (b.non_pawn_hash[BLACK] as usize) & CORR_MASK;
        let be = unsafe {
            self.np_corr
                .get_unchecked_mut(us)
                .get_unchecked_mut(BLACK)
                .get_unchecked_mut(b_idx)
        };
        *be = (*be + d).clamp(-CORR_MAX, CORR_MAX);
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
        quiets: &[Move],
    ) {
        let us = b.stm as usize;
        let bonus = (depth * depth * 16).min(1600);
        let prev1 = if ply >= 1 { self.ply_pt[ply - 1] } else { 384 };
        let prev2 = if ply >= 2 { self.ply_pt[ply - 2] } else { 384 };

        let bf = best_move.from();
        let bt = best_move.to();
        let bpc = b.mailbox[bf] as usize;
        let bpt = bpc * 64 + bt;
        Self::gravity_update(&mut self.history[us][bf][bt], bonus);
        if prev1 < 384 {
            Self::gravity_update(&mut self.cont_hist[prev1][bpt], bonus);
        }
        if prev2 < 384 {
            Self::gravity_update(&mut self.cont_hist[prev2][bpt], bonus >> 1);
        }

        if ply >= 1 && self.ply_move[ply - 1] != Move::NULL {
            let pm = self.ply_move[ply - 1];
            self.counter_moves[us][pm.from()][pm.to()] = best_move;
        }

        let malus = -bonus;
        for &qm in quiets {
            if qm == best_move {
                continue;
            }
            let qf = qm.from();
            let qt = qm.to();
            let qpc = b.mailbox[qf] as usize;
            let qpt = qpc * 64 + qt;
            Self::gravity_update(&mut self.history[us][qf][qt], malus);
            if prev1 < 384 {
                Self::gravity_update(&mut self.cont_hist[prev1][qpt], malus);
            }
            if prev2 < 384 {
                Self::gravity_update(&mut self.cont_hist[prev2][qpt], malus >> 1);
            }
        }
    }

    fn score_moves(
        &self,
        b: &Board,
        list: &MoveList,
        scores: &mut [i32; 256],
        tt_move: Move,
        ply: usize,
        in_qs: bool,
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
        let prev1 = if ply >= 1 { self.ply_pt[ply - 1] } else { 384 };
        let prev2 = if ply >= 2 { self.ply_pt[ply - 2] } else { 384 };

        for i in 0..list.len {
            let m = list.get(i);
            if m == tt_move {
                scores[i] = 1 << 30;
                continue;
            }
            let from = m.from();
            let to = m.to();
            let pc = unsafe { *b.mailbox.get_unchecked(from) } as usize;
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

                if in_qs || SEE_VAL[pc] <= victim_val || b.see_ge(m, 0) {
                    scores[i] = (1 << 27) + mvv_lva + ch;
                } else {
                    scores[i] = -(1 << 20) + mvv_lva + ch;
                }
            } else if m == k1 {
                scores[i] = 1 << 25;
            } else if m == k2 {
                scores[i] = (1 << 25) - 1;
            } else if m == counter {
                scores[i] = (1 << 25) - 2;
            } else {
                let pt = pc * 64 + to;
                let mut s = self.history[us][from][to] as i32;
                if prev1 < 384 {
                    s += self.cont_hist[prev1][pt] as i32;
                }
                if prev2 < 384 {
                    s += (self.cont_hist[prev2][pt] as i32) >> 1;
                }
                scores[i] = s;
            }
        }
    }

    #[inline(always)]
    fn pick_best(list: &mut MoveList, scores: &mut [i32; 256], idx: usize) -> (Move, i32) {
        let mut best = idx;
        let mut best_s = scores[idx];
        for j in (idx + 1)..list.len {
            if scores[j] > best_s {
                best_s = scores[j];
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
            return self.eval_raw(b, ply) + self.corr_at(b);
        }

        let checked = b.in_check();
        let alpha_orig = alpha;

        // TT probe
        let mut tt_move = Move::NULL;
        let mut tt_eval = EVAL_NONE;
        if let Some(tte) = self.tt.probe(b.hash) {
            tt_move = Move(tte.mv);
            tt_eval = tte.static_eval;
            let mut s = tte.score as i32;
            if s > MATE_BOUND {
                s -= ply as i32;
            } else if s < -MATE_BOUND {
                s += ply as i32;
            }
            let bound = tte.gen_bound & 3;
            if bound == BOUND_EXACT
                || (bound == BOUND_LOWER && s >= beta)
                || (bound == BOUND_UPPER && s <= alpha)
            {
                return s;
            }
        }

        let mut best_score = -INF;
        let mut raw_eval = EVAL_NONE;

        if !checked {
            let static_eval = if tt_eval != EVAL_NONE {
                raw_eval = tt_eval;
                (tt_eval as i32) + self.corr_at(b)
            } else {
                let re = self.eval_raw(b, ply);
                raw_eval = re.clamp(-30000, 30000) as i16;
                re + self.corr_at(b)
            };
            best_score = static_eval;
            if best_score >= beta {
                return best_score;
            }
            if best_score > alpha {
                alpha = best_score;
            }
        }

        let mut list = MoveList::new();
        gen_captures(b, &mut list);
        if checked && list.len == 0 {
            return -MATE + (ply as i32);
        }

        let mut scores = [0i32; 256];
        self.score_moves(b, &list, &mut scores, tt_move, ply, true);

        let mut best_move = Move::NULL;
        let next_ply = ply + 1;

        for i in 0..list.len {
            let (mv, _) = Self::pick_best(&mut list, &mut scores, i);

            if !checked {
                // Delta pruning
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
                // Bitboard SEE pruning for non-promo captures
                if !mv.is_promo() && !b.see_ge(mv, 0) {
                    continue;
                }
            }

            let mut delta = NnueDelta::default();
            let undo = b.make_undo_delta(mv, Some(&mut delta));
            self.tt.prefetch(b.hash);
            if next_ply < MAX_ACC_PLY {
                self.acc.entries[next_ply].delta = delta;
                self.acc.entries[next_ply].computed = false;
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
        self.tt.store(
            b.hash,
            best_move,
            store_s.clamp(-31000, 31000) as i16,
            raw_eval,
            0,
            bound,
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
        self.pv_len[ply] = 0;

        if ply >= MAX_PLY - 2 {
            return self.eval_raw(b, ply) + self.corr_at(b);
        }

        let is_root = ply == 0;
        let excluded_mv = self.excluded[ply];
        let hist_idx = self.game_ply + ply;
        if hist_idx < self.hash_hist.len() {
            self.hash_hist[hist_idx] = b.hash;
        }

        if !is_root {
            if b.halfmove >= 100
                || b.is_insufficient_material()
                || self.is_repetition(b.hash, b.halfmove, hist_idx)
            {
                return 0;
            }
            // Mate distance pruning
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

        let checked = b.in_check();
        if checked && depth < MAX_PLY as i32 - 4 {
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
        let mut tt_eval = EVAL_NONE;

        if excluded_mv == Move::NULL {
            if let Some(tte) = self.tt.probe(b.hash) {
                tt_hit = true;
                tt_move = Move(tte.mv);
                tt_depth = tte.depth as i32;
                tt_bound = tte.gen_bound & 3;
                tt_eval = tte.static_eval;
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
                        return tt_score;
                    }
                }
            }
        }

        // Static Eval (reusing cached TT raw eval when available!) + 3-Table Correction History
        let mut raw_eval = EVAL_NONE;
        let mut static_eval = 0i32;
        let mut eval_score = 0i32;
        let mut improving = false;

        if !checked {
            let re = if tt_eval != EVAL_NONE {
                tt_eval as i32
            } else {
                self.eval_raw(b, ply)
            };
            raw_eval = re.clamp(-30000, 30000) as i16;
            static_eval = re + self.corr_at(b);
            self.static_eval[ply] = static_eval;
            improving = ply >= 2 && static_eval > self.static_eval[ply - 2];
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

        // Pre-move-loop forward pruning (strictly non-PV, not in check, non-root, no excluded)
        if !IS_PV && !checked && !is_root && excluded_mv == Move::NULL {
            // 1. Razoring
            if depth <= 2 && eval_score + 185 * depth <= alpha && alpha > -MATE_BOUND {
                let qv = self.qsearch(b, alpha, alpha + 1, ply);
                if self.stopped {
                    return 0;
                }
                if qv <= alpha {
                    return qv;
                }
            }

            // 2. Reverse Futility Pruning
            let rfp_margin = (if improving { 65 } else { 85 }) * depth;
            if depth <= 7 && eval_score - rfp_margin >= beta && beta.abs() < MATE_BOUND {
                return eval_score;
            }

            // 3. Null-Move Pruning
            if can_null
                && depth >= 3
                && eval_score >= beta
                && b.has_non_pawn_material(b.stm as usize)
            {
                let r = 3 + (depth >> 2) + ((eval_score - beta) / 180).clamp(0, 3);
                self.ply_move[ply] = Move::NULL;
                self.ply_pt[ply] = 384;
                let (oh, oep) = b.make_null();
                self.tt.prefetch(b.hash);
                let next_ply = ply + 1;
                if next_ply < MAX_ACC_PLY {
                    self.acc.entries[next_ply].delta = NnueDelta::default();
                    self.acc.entries[next_ply].computed = false;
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
                    return if ns >= MATE_BOUND { beta } else { ns };
                }
            }

            // 4. ProbCut
            if depth >= 5 && beta.abs() < MATE_BOUND {
                let pb_beta = beta + 185;
                let mut pb_list = MoveList::new();
                gen_captures(b, &mut pb_list);
                let mut pb_scores = [0i32; 256];
                self.score_moves(b, &pb_list, &mut pb_scores, tt_move, ply, true);
                let next_ply = ply + 1;
                for i in 0..pb_list.len {
                    let (m, _) = Self::pick_best(&mut pb_list, &mut pb_scores, i);
                    if !b.see_ge(m, pb_beta - static_eval) {
                        continue;
                    }
                    let pc = b.mailbox[m.from()] as usize;
                    self.ply_move[ply] = m;
                    self.ply_pt[ply] = pc * 64 + m.to();
                    let mut delta = NnueDelta::default();
                    let undo = b.make_undo_delta(m, Some(&mut delta));
                    self.tt.prefetch(b.hash);
                    if next_ply < MAX_ACC_PLY {
                        self.acc.entries[next_ply].delta = delta;
                        self.acc.entries[next_ply].computed = false;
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
                        return s;
                    }
                }
            }
        }

        // Internal Iterative Reduction (non-root)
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
        let mut quiets = [Move::NULL; 64];
        let mut quiet_count = 0usize;
        let next_ply = ply + 1;

        // Stage 0: Try TT move BEFORE generating moves (skips gen_legal on ~50%+ of cut nodes!)
        let mut tried_tt = Move::NULL;
        if tt_move != Move::NULL && tt_move != excluded_mv && b.is_legal_tt_move(tt_move) {
            tried_tt = tt_move;

            // Singular / Double / Negative Extensions on TT move
            let mut ext = 0i32;
            if !is_root
                && excluded_mv == Move::NULL
                && depth >= 7
                && tt_depth >= depth - 3
                && (tt_bound == BOUND_LOWER || tt_bound == BOUND_EXACT)
                && tt_score.abs() < MATE_BOUND
                && ply + 2 < MAX_PLY
            {
                let s_beta = (tt_score - depth * 2).max(-MATE_BOUND);
                let s_depth = (depth - 1) >> 1;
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
                if self.stopped {
                    return 0;
                }
                if s_score < s_beta {
                    ext = 1;
                    if !IS_PV && s_score < s_beta - 25 && (ply as i32) < self.root_depth * 2 {
                        ext = 2;
                    }
                } else if s_beta >= beta {
                    return s_beta; // Multi-Cut
                } else if tt_score >= beta {
                    ext = -1; // Negative Extension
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
            self.ply_pt[ply] = pc * 64 + to;

            let mut delta = NnueDelta::default();
            let undo = b.make_undo_delta(tt_move, Some(&mut delta));
            self.tt.prefetch(b.hash);
            if next_ply < MAX_ACC_PLY {
                self.acc.entries[next_ply].delta = delta;
                self.acc.entries[next_ply].computed = false;
            }

            let new_depth = depth - 1 + ext;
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
            if self.stopped {
                return 0;
            }

            moves_searched = 1;
            if is_quiet && quiet_count < 64 {
                quiets[quiet_count] = tt_move;
                quiet_count += 1;
            }

            best_score = score;
            best_move = tt_move;
            if score > alpha {
                alpha = score;
                if excluded_mv == Move::NULL {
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
                        self.update_quiet_histories(b, tt_move, ply, depth, &quiets[..quiet_count]);
                    } else if cap_pc < 6 {
                        let bonus = (depth * depth * 12).min(1200);
                        let us = b.stm as usize;
                        Self::gravity_update(&mut self.cap_hist[(us * 6 + pc) * 64 + to][cap_pc], bonus);
                    }

                    // Store TT & corrhist on early TT beta cutoff — gen_legal completely skipped!
                    if excluded_mv == Move::NULL {
                        let mut store_s = best_score;
                        if store_s > MATE_BOUND {
                            store_s += ply as i32;
                        } else if store_s < -MATE_BOUND {
                            store_s -= ply as i32;
                        }
                        self.tt.store(
                            b.hash,
                            best_move,
                            store_s.clamp(-31000, 31000) as i16,
                            raw_eval,
                            depth.clamp(0, 127) as i8,
                            BOUND_LOWER,
                        );
                        if !checked
                            && is_quiet
                            && !(best_score <= static_eval)
                            && best_score.abs() < MATE_BOUND
                            && static_eval.abs() < MATE_BOUND
                        {
                            self.update_corr(b, best_score - static_eval, depth);
                        }
                    }
                    return best_score;
                }
            }
        }

        // Stage 1: Generate all remaining strictly legal moves
        let mut list = MoveList::new();
        gen_legal(b, &mut list);
        if list.len == 0 {
            return if checked { -MATE + (ply as i32) } else { 0 };
        }

        let mut scores = [0i32; 256];
        self.score_moves(b, &list, &mut scores, Move::NULL, ply, false);

        for i in 0..list.len {
            let (mv, m_score) = Self::pick_best(&mut list, &mut scores, i);
            if mv == tried_tt || mv == excluded_mv {
                continue;
            }

            let is_quiet = !mv.is_capture() && !mv.is_promo();

            // Forward pruning (strictly non-PV, after >= 1 move searched)
            if !IS_PV && !is_root && !checked && moves_searched > 0 && best_score > -MATE_BOUND {
                if is_quiet {
                    // LMP
                    if depth <= 4 {
                        let lim = if improving {
                            LMP_COUNTS[depth as usize]
                        } else {
                            (LMP_COUNTS[depth as usize] >> 1) + 2
                        };
                        if quiet_count >= lim && m_score < (1 << 24) {
                            continue;
                        }
                    }
                    // Futility pruning
                    if depth <= 5
                        && eval_score + FUTILITY_MARGIN[depth as usize] <= alpha
                        && alpha.abs() < MATE_BOUND
                    {
                        continue;
                    }
                    // History pruning
                    if depth <= 3 && m_score < -2048 * depth {
                        continue;
                    }
                    // Quiet SEE pruning
                    if depth <= 6 && !b.see_ge(mv, -18 * depth) {
                        continue;
                    }
                } else {
                    // Bad capture SEE pruning
                    if depth <= 4 && m_score < 0 {
                        continue;
                    }
                }
            }

            let from = mv.from();
            let to = mv.to();
            let pc = b.mailbox[from] as usize;
            let cap_pc = if mv.flags() == FLAG_EP {
                PAWN as usize
            } else if mv.is_capture() {
                b.mailbox[to] as usize
            } else {
                NONE as usize
            };

            self.ply_move[ply] = mv;
            self.ply_pt[ply] = pc * 64 + to;

            let mut delta = NnueDelta::default();
            let undo = b.make_undo_delta(mv, Some(&mut delta));
            self.tt.prefetch(b.hash);
            if next_ply < MAX_ACC_PLY {
                self.acc.entries[next_ply].delta = delta;
                self.acc.entries[next_ply].computed = false;
            }

            moves_searched += 1;
            if is_quiet && quiet_count < 64 {
                quiets[quiet_count] = mv;
                quiet_count += 1;
            }

            let new_depth = depth - 1;
            let mut score: i32;

            if moves_searched == 1 {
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
                    reduce = self.lmr[d][m_idx];
                    if IS_PV {
                        reduce -= 1;
                    }
                    if cut_node {
                        reduce += 1;
                    }
                    if !improving {
                        reduce += 1;
                    }
                    if m_score >= (1 << 25) - 2 {
                        reduce -= 1;
                    } else {
                        reduce -= m_score / 6000;
                    }
                    reduce = reduce.clamp(0, (new_depth - 1).max(0));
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
                if score > alpha && reduce > 0 {
                    score = -self.negamax::<false>(
                        b,
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        next_ply,
                        true,
                        !cut_node,
                    );
                }
                if IS_PV && score > alpha && score < beta {
                    score = -self.negamax::<true>(
                        b,
                        new_depth,
                        -beta,
                        -alpha,
                        next_ply,
                        true,
                        false,
                    );
                }
            }

            b.unmake_undo(mv, undo);
            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if excluded_mv == Move::NULL {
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
                            self.update_quiet_histories(b, mv, ply, depth, &quiets[..quiet_count]);
                        } else if cap_pc < 6 {
                            let bonus = (depth * depth * 12).min(1200);
                            let us = b.stm as usize;
                            Self::gravity_update(
                                &mut self.cap_hist[(us * 6 + pc) * 64 + to][cap_pc],
                                bonus,
                            );
                        }
                        break;
                    }
                }
            }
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

        if excluded_mv == Move::NULL {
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
            self.tt.store(
                b.hash,
                best_move,
                store_s.clamp(-31000, 31000) as i16,
                raw_eval,
                depth.clamp(0, 127) as i8,
                bound,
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
                self.update_corr(b, best_score - static_eval, depth);
            }
        }

        best_score
    }

    /// Top-level iterative deepening + aspiration windows.
    pub fn search<F>(&mut self, b: &mut Board, limits: SearchLimits, now_fn: Option<fn() -> u64>, mut on_info: F) -> SearchResult
    where
        F: FnMut(&SearchInfo),
    {
        self.init();
        self.tt.next_age();
        self.now_fn = now_fn;
        let start_ms = self.now_ms();
        self.hard_deadline_ms = if limits.hard_ms > 0 {
            start_ms.saturating_add(limits.hard_ms)
        } else {
            u64::MAX
        };
        let soft_deadline_ms = if limits.soft_ms > 0 {
            start_ms.saturating_add(limits.soft_ms)
        } else {
            u64::MAX
        };
        self.max_nodes = if limits.max_nodes > 0 {
            limits.max_nodes
        } else {
            u64::MAX
        };
        self.nodes = 0;
        self.seldepth = 0;
        self.stopped = false;
        self.excluded = [Move::NULL; MAX_PLY];
        self.ply_move = [Move::NULL; MAX_PLY];
        self.ply_pt = [384; MAX_PLY];
        self.killers = [[Move::NULL; 2]; MAX_PLY];

        // Gentle history & corrhist decay between searches
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] >>= 1;
                }
            }
            for i in 0..CORR_SIZE {
                self.pawn_corr[c][i] /= 2;
                self.np_corr[c][0][i] /= 2;
                self.np_corr[c][1][i] /= 2;
            }
        }

        self.acc.reset_root(b);

        // Quick fallback legal move in case time expires immediately
        let mut root_list = MoveList::new();
        gen_legal(b, &mut root_list);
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

        for depth in 1..=max_depth {
            self.root_depth = depth;
            self.seldepth = 0;

            let mut delta = 18i32;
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
                    alpha = (alpha - delta).max(-INF);
                    delta = delta + (delta >> 1);
                    if delta > 1500 {
                        alpha = -INF;
                    }
                } else if score >= beta {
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
            on_info(&info);

            // Only 1 legal move: break quickly after depth 4
            if root_list.len == 1 && depth >= 4 && limits.max_depth == 0 {
                break;
            }
            // Proven mate: stop early
            if best_score.abs() > MATE_BOUND && depth >= 4 && limits.max_depth == 0 {
                break;
            }
            if soft_deadline_ms != u64::MAX && self.now_ms() >= soft_deadline_ms {
                break;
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
}
