#![cfg_attr(target_arch = "wasm32", no_std)]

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
        let idx = (tid as usize).min(MAX_WASM_THREADS - 1);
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
pub extern "C" fn wasm_pv_ptr_t(tid: u32) -> *const u16 {
    slot_mut(tid).pv_buf.as_ptr()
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
