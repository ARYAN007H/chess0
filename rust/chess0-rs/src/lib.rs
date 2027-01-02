#![cfg_attr(target_arch = "wasm32", no_std)]
#![cfg_attr(all(target_arch = "wasm32", feature = "wasm-smp"), feature(stdarch_wasm_atomic_wait))]

pub mod attacks;
pub mod board;
pub mod eval;
pub mod movegen;
pub mod nnue;
pub mod params;
pub mod perft;
pub mod search;
pub mod tt;
pub mod types;
pub mod zobrist;

use crate::attacks::init_attacks;
use crate::board::Board;
use crate::movegen::gen_legal;
use crate::nnue::{
    clear_nnue, eval_nnue_white_pov, eval_nnue_white_pov_with_vol, load_nnue_bytes, nnue_loaded,
};
use crate::perft::{perft_bulk, perft_nobulk_undo, verify_cpw_suite};
use crate::search::{engine_mut, engine_mut_for, MultiPvEntry, SearchLimits, MAX_PLY};
#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
use crate::search::MAX_WASM_THREADS;
use crate::types::MoveList;
use core::cell::UnsafeCell;
#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    fn js_now_ms() -> f64;
    fn js_on_info(
        depth: i32,
        seldepth: i32,
        score: i32,
        nodes_lo: u32,
        nodes_hi: u32,
        time_ms: u32,
        pv_len: u32,
        rank: i32,
    );
    fn js_should_stop() -> u32;
}

#[cfg(target_arch = "wasm32")]
fn wasm_now_ms() -> u64 {
    unsafe { js_now_ms() as u64 }
}

#[cfg(target_arch = "wasm32")]
fn wasm_should_stop() -> bool {
    unsafe { js_should_stop() != 0 }
}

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

pub const MAX_NNUE_FILE_BYTES: usize = 26 * 1024 * 1024;
static NNUE_UPLOAD_BUF: SyncCell<[u8; MAX_NNUE_FILE_BYTES]> =
    SyncCell::new([0u8; MAX_NNUE_FILE_BYTES]);

const WORKER_HIST: usize = 2048;
const WORKER_HIST_KEEP: usize = 512;

struct WorkerSlot {
    io_buf: [u8; 4096],
    board: Board,
    hashes: [u64; WORKER_HIST],
    hash_len: usize,
    last_nodes: u64,
    last_score: i32,
    last_move: u32,
    last_depth: i32,
    last_seldepth: i32,
    last_time_ms: u32,
    pv_buf: [u16; MAX_PLY],
    multipv_lines: [MultiPvEntry; 4],
    multipv_count: usize,
}

impl WorkerSlot {
    const fn zeroed() -> Self {
        Self {
            io_buf: [0; 4096],
            board: Board {
                pieces: [0; 6],
                colors: [0; 2],
                mailbox: [0; 64],
                hash: 0,
                pawn_hash: 0,
                non_pawn_hash: [0; 2],
                minor_hash: 0,
                major_hash: 0,
                stm: 0,
                castling: 0,
                ep_sq: 0,
                _pad: 0,
                halfmove: 0,
                _pad2: 0,
            },
            hashes: [0; WORKER_HIST],
            hash_len: 0,
            last_nodes: 0,
            last_score: 0,
            last_move: 0,
            last_depth: 0,
            last_seldepth: 0,
            last_time_ms: 0,
            pv_buf: [0; MAX_PLY],
            multipv_lines: [MultiPvEntry::empty(); 4],
            multipv_count: 0,
        }
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
static WORKER_SLOTS: SyncCell<[WorkerSlot; MAX_WASM_THREADS]> = SyncCell::new([
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
    WorkerSlot::zeroed(),
]);

#[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
static WORKER_SLOT0: SyncCell<WorkerSlot> = SyncCell::new(WorkerSlot::zeroed());

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
const WORKER_STACK_BYTES: usize = 512 * 1024;

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[repr(C, align(16))]
struct AlignedWorkerStack([u8; WORKER_STACK_BYTES]);

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
static WORKER_STACKS: SyncCell<[AlignedWorkerStack; MAX_WASM_THREADS]> = SyncCell::new([
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
    AlignedWorkerStack([0; WORKER_STACK_BYTES]),
]);

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[repr(C, align(64))]
struct ThreadSlotCtrl {
    wake_seq: AtomicU32, // +0: dedicated per-helper futex wait/notify target
    online: AtomicU32,   // +1: 1 once helper entered wasm_helper_loop
    nodes: AtomicU64,    // +2..+3: published 64-bit thread nodes
    _pad: [u32; 12],     // pad to exact 64-byte cache line (16 u32 words)
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
impl ThreadSlotCtrl {
    const fn zeroed() -> Self {
        Self {
            wake_seq: AtomicU32::new(0),
            online: AtomicU32::new(0),
            nodes: AtomicU64::new(0),
            _pad: [0; 12],
        }
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[repr(C, align(64))]
struct SmpControl {
    // Cache line 0 (i32 words 0..15)
    external_stop: AtomicU32,  // word 0: written by JS main thread (0 = run, 1 = abort)
    external_gen: AtomicU32,   // word 1: written by JS main thread (monotonic search gen)
    helper_stop: AtomicU32,    // word 2: written by leader to stop helpers on search end
    active_helpers: AtomicU32, // word 3: exact join barrier (futex wait/notify target)
    shutdown: AtomicU32,       // word 4: written by JS main thread on terminate()
    cmd_max_depth: AtomicU32,  // word 5: max_depth for current search
    cmd_gen: AtomicU32,        // word 6: expected_gen for current search
    reset_seq: AtomicU32,      // word 7: bumped by leader on new_game/reset
    _pad0: [u32; 8],           // words 8..15 -> exact 64-byte cache line 0
    // Cache lines 1..8 (starting at word 16, stride 16 i32s per thread)
    threads: [ThreadSlotCtrl; MAX_WASM_THREADS],
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
static SMP_CTRL: SmpControl = SmpControl {
    external_stop: AtomicU32::new(0),
    external_gen: AtomicU32::new(0),
    helper_stop: AtomicU32::new(0),
    active_helpers: AtomicU32::new(0),
    shutdown: AtomicU32::new(0),
    cmd_max_depth: AtomicU32::new(0),
    cmd_gen: AtomicU32::new(0),
    reset_seq: AtomicU32::new(0),
    _pad0: [0; 8],
    threads: [
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
        ThreadSlotCtrl::zeroed(),
    ],
};

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
struct SharedRoot {
    board: Board,
    hashes: [u64; WORKER_HIST],
    hash_len: usize,
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
static SHARED_ROOT: SyncCell<SharedRoot> = SyncCell::new(SharedRoot {
    board: Board {
        pieces: [0; 6],
        colors: [0; 2],
        mailbox: [0; 64],
        hash: 0,
        pawn_hash: 0,
        non_pawn_hash: [0; 2],
        minor_hash: 0,
        major_hash: 0,
        stm: 0,
        castling: 0,
        ep_sq: 0,
        _pad: 0,
        halfmove: 0,
        _pad2: 0,
    },
    hashes: [0; WORKER_HIST],
    hash_len: 0,
});

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[inline(always)]
pub(crate) fn smp_publish_nodes(tid: usize, nodes: u64) {
    if tid < MAX_WASM_THREADS {
        let tc = &SMP_CTRL.threads[tid];
        tc.nodes.store(nodes, Ordering::Relaxed);
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[inline(always)]
fn smp_read_nodes(tid: usize) -> u64 {
    SMP_CTRL.threads[tid].nodes.load(Ordering::Relaxed)
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[inline(always)]
fn smp_sum_nodes(leader_nodes: u64) -> u64 {
    let mut total = leader_nodes;
    let mut t = 1usize;
    while t < MAX_WASM_THREADS {
        total = total.wrapping_add(smp_read_nodes(t));
        t += 1;
    }
    total
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[inline(always)]
fn smp_leader_should_stop() -> bool {
    if SMP_CTRL.external_stop.load(Ordering::Acquire) != 0
        || SMP_CTRL.shutdown.load(Ordering::Acquire) != 0
    {
        return true;
    }
    let expected = SMP_CTRL.cmd_gen.load(Ordering::Acquire);
    expected != 0 && SMP_CTRL.external_gen.load(Ordering::Acquire) != expected
}

#[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
#[inline(always)]
fn smp_helper_should_stop() -> bool {
    if SMP_CTRL.helper_stop.load(Ordering::Acquire) != 0
        || SMP_CTRL.external_stop.load(Ordering::Acquire) != 0
        || SMP_CTRL.shutdown.load(Ordering::Acquire) != 0
    {
        return true;
    }
    let expected = SMP_CTRL.cmd_gen.load(Ordering::Acquire);
    expected != 0 && SMP_CTRL.external_gen.load(Ordering::Acquire) != expected
}

#[inline(always)]
fn slot_mut(tid: u32) -> &'static mut WorkerSlot {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        let idx = (tid as usize).min(MAX_WASM_THREADS - 1);
        unsafe { &mut (*WORKER_SLOTS.get())[idx] }
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        let _ = tid;
        unsafe { &mut *WORKER_SLOT0.get() }
    }
}

#[no_mangle]
pub extern "C" fn wasm_is_shared_smp() -> u32 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        1
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        0
    }
}

#[no_mangle]
pub extern "C" fn wasm_has_relaxed_simd() -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "relaxed-simd"))]
    {
        1
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "relaxed-simd")))]
    {
        0
    }
}

#[no_mangle]
pub extern "C" fn wasm_max_threads() -> u32 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        MAX_WASM_THREADS as u32
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        1
    }
}

/// Leaf function returning the 16-byte-aligned top address of worker `tid`'s dedicated shadow stack.
/// JS sets `instance.exports.__stack_pointer.value = wasm_worker_stack_top(tid)` for `tid > 0`
/// immediately after instantiation, BEFORE calling any other export.
#[no_mangle]
pub extern "C" fn wasm_worker_stack_top(tid: u32) -> u32 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        if (tid as usize) >= MAX_WASM_THREADS {
            return 0;
        }
        let idx = tid as usize;
        let base = WORKER_STACKS.get() as usize;
        let top = base + (idx + 1) * WORKER_STACK_BYTES;
        (top & !15usize) as u32
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        let _ = tid;
        0
    }
}

#[no_mangle]
pub extern "C" fn wasm_init_t(tid: u32) {
    if tid == 0 {
        init_attacks();
    }
    let eng = engine_mut_for(tid as usize);
    eng.thread_id = tid.min(u16::MAX as u32) as u16;
    eng.init();
    #[cfg(target_arch = "wasm32")]
    {
        eng.external_stop = Some(wasm_should_stop);
    }
    let slot = slot_mut(tid);
    let b = Board::from_fen(Board::STARTPOS_FEN);
    slot.board = b;
    slot.hashes[0] = b.hash;
    slot.hash_len = 1;
}

#[no_mangle]
pub extern "C" fn wasm_init() {
    wasm_init_t(0);
}

#[no_mangle]
pub extern "C" fn wasm_set_thread_id(tid: u32) {
    engine_mut_for(tid as usize).thread_id = tid.min(u16::MAX as u32) as u16;
}

#[no_mangle]
pub extern "C" fn wasm_reset_engine_t(tid: u32) {
    if tid == 0 {
        init_attacks();
    }
    let eng = engine_mut_for(tid as usize);
    eng.thread_id = tid.min(u16::MAX as u32) as u16;
    eng.new_game();
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    if tid == 0 {
        SMP_CTRL.reset_seq.fetch_add(1, Ordering::Release);
    }
}

#[no_mangle]
pub extern "C" fn wasm_reset_engine() {
    wasm_reset_engine_t(0);
}

#[no_mangle]
pub extern "C" fn wasm_nnue_buf_ptr() -> *mut u8 {
    NNUE_UPLOAD_BUF.get() as *mut u8
}

#[no_mangle]
pub extern "C" fn wasm_io_buf_ptr_t(tid: u32) -> *mut u8 {
    slot_mut(tid).io_buf.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn wasm_io_buf_ptr() -> *mut u8 {
    wasm_io_buf_ptr_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_load_nnue(len: usize) -> i32 {
    if len == 0 || len > MAX_NNUE_FILE_BYTES {
        return -10;
    }
    let slice = unsafe { core::slice::from_raw_parts(NNUE_UPLOAD_BUF.get() as *const u8, len) };
    load_nnue_bytes(slice)
}

#[no_mangle]
pub extern "C" fn wasm_clear_nnue() {
    clear_nnue();
}

#[no_mangle]
pub extern "C" fn wasm_is_nnue_loaded() -> u32 {
    if nnue_loaded() { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn wasm_set_fen_t(tid: u32, len: usize) -> i32 {
    if tid == 0 {
        init_attacks();
    }
    if len == 0 || len > 4096 {
        return -1;
    }
    let slot = slot_mut(tid);
    let fen = match core::str::from_utf8(&slot.io_buf[..len]) {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let b = Board::from_fen(fen);
    slot.board = b;
    slot.hashes[0] = b.hash;
    slot.hash_len = 1;
    0
}

#[no_mangle]
pub extern "C" fn wasm_set_fen(len: usize) -> i32 {
    wasm_set_fen_t(0, len)
}

#[no_mangle]
pub extern "C" fn wasm_apply_uci_t(tid: u32, len: usize) -> i32 {
    if len < 4 || len > 5 {
        return 0;
    }
    let slot = slot_mut(tid);
    let mut uci_copy = [0u8; 5];
    uci_copy[..len].copy_from_slice(&slot.io_buf[..len]);
    let mut list = MoveList::new();
    gen_legal(&slot.board, &mut list);
    for i in 0..list.len {
        let m = list.get(i);
        let (mbuf, mlen) = m.to_uci_bytes();
        if mlen == len && &mbuf[..mlen] == &uci_copy[..len] {
            slot.board.make_undo(m);
            let mut hlen = slot.hash_len;
            if hlen >= WORKER_HIST {
                slot.hashes.copy_within(WORKER_HIST - WORKER_HIST_KEEP..WORKER_HIST, 0);
                hlen = WORKER_HIST_KEEP;
            }
            slot.hashes[hlen] = slot.board.hash;
            slot.hash_len = hlen + 1;
            return 1;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn wasm_apply_uci(len: usize) -> i32 {
    wasm_apply_uci_t(0, len)
}

#[no_mangle]
pub extern "C" fn wasm_search_t(tid: u32, max_depth: i32, movetime_ms: u32, multi_pv: u32) -> u64 {
    if tid == 0 {
        init_attacks();
    }
    let eng = engine_mut_for(tid as usize);
    eng.thread_id = tid.min(u16::MAX as u32) as u16;
    #[cfg(target_arch = "wasm32")]
    {
        eng.external_stop = Some(wasm_should_stop);
    }
    let slot = slot_mut(tid);
    let hlen = slot.hash_len;
    if hlen > 1 {
        eng.set_game_history(&slot.hashes[..hlen - 1]);
    } else {
        eng.set_game_history(&[]);
    }

    // In shared-memory Lazy SMP, helpers run single-PV full duration (stopped via shared stopFlag)
    // so they feed the shared 64 MiB TT at maximum speed without wasting time on multi-PV exclusions.
    let is_smp_helper = cfg!(all(target_arch = "wasm32", feature = "wasm-smp")) && tid > 0;
    let eff_multi_pv = if is_smp_helper { 1 } else { multi_pv.max(1) as usize };
    let soft_ms = if is_smp_helper || movetime_ms == 0 {
        0
    } else {
        ((movetime_ms as u64) * 80) / 100
    };
    let hard_ms = if is_smp_helper { 0 } else { movetime_ms as u64 };

    let limits = SearchLimits {
        max_depth,
        soft_ms,
        hard_ms,
        max_nodes: 0,
    };

    #[cfg(target_arch = "wasm32")]
    let now_opt: Option<fn() -> u64> = Some(wasm_now_ms);
    #[cfg(not(target_arch = "wasm32"))]
    let now_opt: Option<fn() -> u64> = None;

    let (res, count) = eng.search_multipv(
        &mut slot.board,
        limits,
        eff_multi_pv,
        now_opt,
        &mut slot.multipv_lines,
        |rank, info| {
            let n = info.pv_len.min(MAX_PLY);
            for i in 0..n {
                slot.pv_buf[i] = info.pv[i].0;
            }
            #[cfg(target_arch = "wasm32")]
            if !is_smp_helper {
                unsafe {
                    js_on_info(
                        info.depth,
                        info.seldepth,
                        info.score,
                        (info.nodes & 0xFFFF_FFFF) as u32,
                        (info.nodes >> 32) as u32,
                        info.time_ms as u32,
                        n as u32,
                        rank as i32,
                    );
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            let _ = (rank, info);
        },
    );

    slot.last_nodes = res.nodes;
    slot.last_score = res.score;
    slot.last_move = res.best_move.0 as u32;
    slot.last_depth = res.depth;
    slot.last_seldepth = res.seldepth;
    slot.last_time_ms = res.time_ms as u32;
    slot.multipv_count = count;
    res.nodes
}

#[no_mangle]
pub extern "C" fn wasm_search(max_depth: i32, movetime_ms: u32, multi_pv: u32) -> u64 {
    wasm_search_t(0, max_depth, movetime_ms, multi_pv)
}

#[no_mangle]
pub extern "C" fn wasm_smp_ctrl_ptr() -> *mut u32 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        &SMP_CTRL.external_stop as *const AtomicU32 as *mut u32
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        core::ptr::null_mut()
    }
}

#[no_mangle]
pub extern "C" fn wasm_smp_registered_helpers() -> u32 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        let mut count = 0u32;
        let mut t = 1usize;
        while t < MAX_WASM_THREADS {
            if SMP_CTRL.threads[t].online.load(Ordering::Acquire) != 0 {
                count += 1;
            }
            t += 1;
        }
        count
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        0
    }
}

#[no_mangle]
pub extern "C" fn wasm_smp_total_nodes() -> u64 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        smp_sum_nodes(smp_read_nodes(0))
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        slot_mut(0).last_nodes
    }
}

/// Persistent WASM-native Futex helper worker loop (`tid` in 1..MAX_WASM_THREADS).
/// Each helper parks on its own cache-line-isolated `wake_seq` futex (zero spurious
/// wakeups, zero ABA race, zero JS postMessage overhead).
#[no_mangle]
pub extern "C" fn wasm_helper_loop(tid: u32) {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        let t = tid as usize;
        if t == 0 || t >= MAX_WASM_THREADS {
            return;
        }
        let eng = engine_mut_for(t);
        eng.thread_id = t as u16;
        eng.init();
        eng.external_stop = Some(smp_helper_should_stop);

        let tc = &SMP_CTRL.threads[t];
        let mut last_seq = tc.wake_seq.load(Ordering::Acquire);
        let mut last_reset = SMP_CTRL.reset_seq.load(Ordering::Acquire);
        tc.online.store(1, Ordering::Release);

        loop {
            if SMP_CTRL.shutdown.load(Ordering::Acquire) != 0 {
                break;
            }
            let seq = tc.wake_seq.load(Ordering::Acquire);
            if seq == last_seq {
                unsafe {
                    core::arch::wasm32::memory_atomic_wait32(
                        &tc.wake_seq as *const AtomicU32 as *mut i32,
                        seq as i32,
                        -1,
                    );
                }
                continue;
            }
            last_seq = seq;

            if SMP_CTRL.shutdown.load(Ordering::Acquire) != 0 {
                break;
            }

            let cur_reset = SMP_CTRL.reset_seq.load(Ordering::Acquire);
            if cur_reset != last_reset {
                eng.new_game();
                last_reset = cur_reset;
            }

            let mut final_nodes = 0u64;
            if !smp_helper_should_stop() {
                let slot = slot_mut(tid);
                let (hlen, max_depth) = unsafe {
                    let root = &*SHARED_ROOT.get();
                    slot.board = root.board;
                    let hl = root.hash_len.min(WORKER_HIST);
                    if hl > 0 {
                        slot.hashes[..hl].copy_from_slice(&root.hashes[..hl]);
                    }
                    slot.hash_len = hl;
                    (hl, SMP_CTRL.cmd_max_depth.load(Ordering::Acquire) as i32)
                };
                if hlen > 1 {
                    eng.set_game_history(&slot.hashes[..hlen - 1]);
                } else {
                    eng.set_game_history(&[]);
                }
                eng.external_stop = Some(smp_helper_should_stop);

                let limits = SearchLimits {
                    max_depth,
                    soft_ms: 0,
                    hard_ms: 0,
                    max_nodes: 0,
                };
                let (res, _count) = eng.search_multipv(
                    &mut slot.board,
                    limits,
                    1,
                    None,
                    &mut slot.multipv_lines,
                    |_rank, _info| {},
                );
                final_nodes = res.nodes;
                slot.last_nodes = final_nodes;
            }

            smp_publish_nodes(t, final_nodes);
            let prev = SMP_CTRL.active_helpers.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                unsafe {
                    core::arch::wasm32::memory_atomic_notify(
                        &SMP_CTRL.active_helpers as *const AtomicU32 as *mut i32,
                        1,
                    );
                }
            }
        }

        tc.online.store(0, Ordering::Release);
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        let _ = tid;
    }
}

/// Leader entry point for WASM-native Futex Lazy SMP search (`tid = 0`).
#[no_mangle]
pub extern "C" fn wasm_search_smp(
    max_depth: i32,
    movetime_ms: u32,
    multi_pv: u32,
    helper_threads: u32,
    expected_gen: u32,
) -> u64 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        init_attacks();
        SMP_CTRL.cmd_gen.store(expected_gen, Ordering::Release);
        if smp_leader_should_stop() {
            let slot = slot_mut(0);
            slot.last_nodes = 0;
            slot.last_move = 0;
            slot.last_depth = 0;
            slot.last_seldepth = 0;
            slot.last_time_ms = 0;
            slot.multipv_count = 0;
            return 0;
        }

        let eng = engine_mut_for(0);
        eng.thread_id = 0;
        eng.external_stop = Some(smp_leader_should_stop);

        let slot = slot_mut(0);
        let hlen = slot.hash_len.min(WORKER_HIST);
        if hlen > 1 {
            eng.set_game_history(&slot.hashes[..hlen - 1]);
        } else {
            eng.set_game_history(&[]);
        }

        for t in 0..MAX_WASM_THREADS {
            smp_publish_nodes(t, 0);
        }

        let max_h = (helper_threads as usize).min(MAX_WASM_THREADS - 1);
        let mut selected = [false; MAX_WASM_THREADS];
        let mut helper_count = 0u32;
        let mut t = 1usize;
        while t <= max_h {
            if SMP_CTRL.threads[t].online.load(Ordering::Acquire) != 0 {
                selected[t] = true;
                helper_count += 1;
            }
            t += 1;
        }

        if helper_count > 0 {
            unsafe {
                let root = &mut *SHARED_ROOT.get();
                root.board = slot.board;
                if hlen > 0 {
                    root.hashes[..hlen].copy_from_slice(&slot.hashes[..hlen]);
                }
                root.hash_len = hlen;
            }
            SMP_CTRL.helper_stop.store(0, Ordering::Release);
            SMP_CTRL
                .cmd_max_depth
                .store(max_depth.max(0) as u32, Ordering::Release);
            SMP_CTRL.active_helpers.store(helper_count, Ordering::Release);
            let mut k = 1usize;
            while k <= max_h {
                if selected[k] {
                    let wake = &SMP_CTRL.threads[k].wake_seq;
                    wake.fetch_add(1, Ordering::AcqRel);
                    unsafe {
                        core::arch::wasm32::memory_atomic_notify(
                            wake as *const AtomicU32 as *mut i32,
                            1,
                        );
                    }
                }
                k += 1;
            }
        }

        let eff_multi_pv = multi_pv.max(1) as usize;
        let soft_ms = if movetime_ms == 0 {
            0
        } else {
            ((movetime_ms as u64) * 80) / 100
        };
        let limits = SearchLimits {
            max_depth,
            soft_ms,
            hard_ms: movetime_ms as u64,
            max_nodes: 0,
        };

        let (res, count) = eng.search_multipv(
            &mut slot.board,
            limits,
            eff_multi_pv,
            Some(wasm_now_ms),
            &mut slot.multipv_lines,
            |rank, info| {
                let n = info.pv_len.min(MAX_PLY);
                for i in 0..n {
                    slot.pv_buf[i] = info.pv[i].0;
                }
                smp_publish_nodes(0, info.nodes);
                let agg_nodes = smp_sum_nodes(info.nodes);
                unsafe {
                    js_on_info(
                        info.depth,
                        info.seldepth,
                        info.score,
                        (agg_nodes & 0xFFFF_FFFF) as u32,
                        (agg_nodes >> 32) as u32,
                        info.time_ms as u32,
                        n as u32,
                        rank as i32,
                    );
                }
            },
        );

        if helper_count > 0 {
            SMP_CTRL.helper_stop.store(1, Ordering::Release);
            loop {
                let rem = SMP_CTRL.active_helpers.load(Ordering::Acquire);
                if rem == 0 || SMP_CTRL.shutdown.load(Ordering::Acquire) != 0 {
                    break;
                }
                unsafe {
                    core::arch::wasm32::memory_atomic_wait32(
                        &SMP_CTRL.active_helpers as *const AtomicU32 as *mut i32,
                        rem as i32,
                        -1,
                    );
                }
            }
        }

        smp_publish_nodes(0, res.nodes);
        let total_nodes = smp_sum_nodes(res.nodes);
        slot.last_nodes = total_nodes;
        slot.last_score = res.score;
        slot.last_move = res.best_move.0 as u32;
        slot.last_depth = res.depth;
        slot.last_seldepth = res.seldepth;
        slot.last_time_ms = res.time_ms as u32;
        slot.multipv_count = count;
        total_nodes
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        let _ = (helper_threads, expected_gen);
        wasm_search_t(0, max_depth, movetime_ms, multi_pv)
    }
}

#[no_mangle]
pub extern "C" fn wasm_pv_ptr_t(tid: u32) -> *const u16 {
    #[cfg(all(target_arch = "wasm32", feature = "wasm-smp"))]
    {
        if (tid as usize) >= MAX_WASM_THREADS {
            return core::ptr::null();
        }
        unsafe { (*WORKER_SLOTS.get())[tid as usize].pv_buf.as_ptr() }
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wasm-smp")))]
    {
        let _ = tid;
        unsafe { (*WORKER_SLOT0.get()).pv_buf.as_ptr() }
    }
}

#[no_mangle]
pub extern "C" fn wasm_pv_ptr() -> *const u16 {
    wasm_pv_ptr_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_multipv_count_t(tid: u32) -> u32 {
    slot_mut(tid).multipv_count as u32
}

#[no_mangle]
pub extern "C" fn wasm_multipv_count() -> u32 {
    wasm_multipv_count_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_multipv_score_t(tid: u32, idx: u32) -> i32 {
    if (idx as usize) >= 4 {
        return 0;
    }
    slot_mut(tid).multipv_lines[idx as usize].score
}

#[no_mangle]
pub extern "C" fn wasm_multipv_score(idx: u32) -> i32 {
    wasm_multipv_score_t(0, idx)
}

#[no_mangle]
pub extern "C" fn wasm_multipv_pv_len_t(tid: u32, idx: u32) -> u32 {
    if (idx as usize) >= 4 {
        return 0;
    }
    slot_mut(tid).multipv_lines[idx as usize].pv_len as u32
}

#[no_mangle]
pub extern "C" fn wasm_multipv_pv_len(idx: u32) -> u32 {
    wasm_multipv_pv_len_t(0, idx)
}

#[no_mangle]
pub extern "C" fn wasm_multipv_pv_ptr_t(tid: u32, idx: u32) -> *const u16 {
    let slot = slot_mut(tid);
    if (idx as usize) >= 4 {
        return slot.pv_buf.as_ptr();
    }
    slot.multipv_lines[idx as usize].pv.as_ptr() as *const u16
}

#[no_mangle]
pub extern "C" fn wasm_multipv_pv_ptr(idx: u32) -> *const u16 {
    wasm_multipv_pv_ptr_t(0, idx)
}

#[no_mangle]
pub extern "C" fn wasm_last_depth_t(tid: u32) -> i32 {
    slot_mut(tid).last_depth
}

#[no_mangle]
pub extern "C" fn wasm_last_depth() -> i32 {
    wasm_last_depth_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_last_seldepth_t(tid: u32) -> i32 {
    slot_mut(tid).last_seldepth
}

#[no_mangle]
pub extern "C" fn wasm_last_seldepth() -> i32 {
    wasm_last_seldepth_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_last_time_ms_t(tid: u32) -> u32 {
    slot_mut(tid).last_time_ms
}

#[no_mangle]
pub extern "C" fn wasm_last_time_ms() -> u32 {
    wasm_last_time_ms_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_last_score_t(tid: u32) -> i32 {
    slot_mut(tid).last_score
}

#[no_mangle]
pub extern "C" fn wasm_last_score() -> i32 {
    wasm_last_score_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_last_move_t(tid: u32) -> u32 {
    slot_mut(tid).last_move
}

#[no_mangle]
pub extern "C" fn wasm_last_move() -> u32 {
    wasm_last_move_t(0)
}

#[no_mangle]
pub extern "C" fn wasm_verify_cpw() -> u32 {
    init_attacks();
    if verify_cpw_suite() { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn wasm_perft_startpos(depth: u32, bulk: u32) -> u64 {
    init_attacks();
    let mut b = Board::from_fen(Board::STARTPOS_FEN);
    if bulk != 0 {
        perft_bulk(&mut b, depth)
    } else {
        perft_nobulk_undo(&mut b, depth)
    }
}

#[no_mangle]
pub extern "C" fn wasm_perft_kiwipete(depth: u32, bulk: u32) -> u64 {
    init_attacks();
    let mut b = Board::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    );
    if bulk != 0 {
        perft_bulk(&mut b, depth)
    } else {
        perft_nobulk_undo(&mut b, depth)
    }
}

#[no_mangle]
pub extern "C" fn wasm_eval_bench_pos(pos_id: u32) -> i32 {
    init_attacks();
    let fen = match pos_id {
        0 => Board::STARTPOS_FEN,
        1 => "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        _ => "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    let b = Board::from_fen(fen);
    eval_nnue_white_pov(&b)
}

#[no_mangle]
pub extern "C" fn wasm_eval_bench_vol(idx: u32) -> i32 {
    init_attacks();
    let fens = [
        Board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    let fen = fens[(idx as usize) % fens.len()];
    let b = Board::from_fen(fen);
    eval_nnue_white_pov_with_vol(&b).1
}

#[no_mangle]
pub extern "C" fn wasm_bench_search_depth(pos_id: u32, depth: i32) -> u64 {
    init_attacks();
    let fen = match pos_id {
        0 => Board::STARTPOS_FEN,
        1 => "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        _ => "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    let mut b = Board::from_fen(fen);
    let eng = engine_mut();
    let res = eng.search(
        &mut b,
        SearchLimits {
            max_depth: depth,
            soft_ms: 0,
            hard_ms: 0,
            max_nodes: 0,
        },
        None,
        |_| {},
    );
    let slot = slot_mut(0);
    slot.last_nodes = res.nodes;
    slot.last_score = res.score;
    slot.last_move = res.best_move.0 as u32;
    res.nodes
}
