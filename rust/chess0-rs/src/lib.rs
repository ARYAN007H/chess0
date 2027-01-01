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
use crate::search::{engine_mut, MultiPvEntry, SearchLimits, MAX_PLY};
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
static IO_BUF: SyncCell<[u8; 4096]> = SyncCell::new([0u8; 4096]);

// Browser worker persistent board & game hash history (100% zero in .bss)
static WORKER_BOARD: SyncCell<Board> = SyncCell::new(Board {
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
});
static WORKER_HASHES: SyncCell<[u64; 2048]> = SyncCell::new([0; 2048]);
static WORKER_HASH_LEN: SyncCell<usize> = SyncCell::new(0);
const WORKER_HIST: usize = 2048;
const WORKER_HIST_KEEP: usize = 512;

static LAST_SEARCH_NODES: SyncCell<u64> = SyncCell::new(0);
static LAST_SEARCH_SCORE: SyncCell<i32> = SyncCell::new(0);
static LAST_SEARCH_MOVE: SyncCell<u32> = SyncCell::new(0);
static LAST_SEARCH_DEPTH: SyncCell<i32> = SyncCell::new(0);
static LAST_SEARCH_SELDEPTH: SyncCell<i32> = SyncCell::new(0);
static LAST_SEARCH_TIME_MS: SyncCell<u32> = SyncCell::new(0);
static LAST_PV_BUF: SyncCell<[u16; MAX_PLY]> = SyncCell::new([0; MAX_PLY]);
static LAST_MULTIPV_LINES: SyncCell<[MultiPvEntry; 4]> = SyncCell::new([MultiPvEntry::empty(); 4]);
static LAST_MULTIPV_COUNT: SyncCell<usize> = SyncCell::new(0);

#[no_mangle]
pub extern "C" fn wasm_init() {
    init_attacks();
    let eng = engine_mut();
    eng.init();
    #[cfg(target_arch = "wasm32")]
    {
        eng.external_stop = Some(wasm_should_stop);
    }
    unsafe {
        let b = Board::from_fen(Board::STARTPOS_FEN);
        *WORKER_BOARD.get() = b;
        (*WORKER_HASHES.get())[0] = b.hash;
        *WORKER_HASH_LEN.get() = 1;
    }
}

#[no_mangle]
pub extern "C" fn wasm_set_thread_id(tid: u32) {
    engine_mut().thread_id = tid.min(u16::MAX as u32) as u16;
}

#[no_mangle]
pub extern "C" fn wasm_reset_engine() {
    init_attacks();
    engine_mut().new_game();
}

#[no_mangle]
pub extern "C" fn wasm_nnue_buf_ptr() -> *mut u8 {
    NNUE_UPLOAD_BUF.get() as *mut u8
}

#[no_mangle]
pub extern "C" fn wasm_io_buf_ptr() -> *mut u8 {
    IO_BUF.get() as *mut u8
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

/// Parses FEN written to `wasm_io_buf_ptr()[..len]` and sets the persistent worker board.
#[no_mangle]
pub extern "C" fn wasm_set_fen(len: usize) -> i32 {
    init_attacks();
    if len == 0 || len > 4096 {
        return -1;
    }
    let bytes = unsafe { core::slice::from_raw_parts(IO_BUF.get() as *const u8, len) };
    let fen = match core::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let b = Board::from_fen(fen);
    unsafe {
        *WORKER_BOARD.get() = b;
        (*WORKER_HASHES.get())[0] = b.hash;
        *WORKER_HASH_LEN.get() = 1;
    }
    0
}

/// Applies a UCI move written to `wasm_io_buf_ptr()[..len]` to the persistent worker board.
/// Returns 1 if legal & applied, 0 otherwise.
#[no_mangle]
pub extern "C" fn wasm_apply_uci(len: usize) -> i32 {
    if len < 4 || len > 5 {
        return 0;
    }
    let uci = unsafe { core::slice::from_raw_parts(IO_BUF.get() as *const u8, len) };
    let b = unsafe { &mut *WORKER_BOARD.get() };
    let mut list = MoveList::new();
    gen_legal(b, &mut list);
    for i in 0..list.len {
        let m = list.get(i);
        let (mbuf, mlen) = m.to_uci_bytes();
        if mlen == len && &mbuf[..mlen] == uci {
            b.make_undo(m);
            unsafe {
                let mut hlen = *WORKER_HASH_LEN.get();
                if hlen >= WORKER_HIST {
                    let hashes = &mut *WORKER_HASHES.get();
                    hashes.copy_within(WORKER_HIST - WORKER_HIST_KEEP..WORKER_HIST, 0);
                    hlen = WORKER_HIST_KEEP;
                }
                (*WORKER_HASHES.get())[hlen] = b.hash;
                *WORKER_HASH_LEN.get() = hlen + 1;
            }
            return 1;
        }
    }
    0
}

/// Runs search on the persistent worker board with depth / movetime / multi_pv.
/// Streams live depth updates via `js_on_info` on wasm32. Returns total nodes searched.
#[no_mangle]
pub extern "C" fn wasm_search(max_depth: i32, movetime_ms: u32, multi_pv: u32) -> u64 {
    init_attacks();
    let eng = engine_mut();
    #[cfg(target_arch = "wasm32")]
    {
        eng.external_stop = Some(wasm_should_stop);
    }
    let b = unsafe { &mut *WORKER_BOARD.get() };
    let hlen = unsafe { *WORKER_HASH_LEN.get() };
    let hist = unsafe { core::slice::from_raw_parts(WORKER_HASHES.get() as *const u64, hlen) };
    if hlen > 1 {
        eng.set_game_history(&hist[..hlen - 1]);
    } else {
        eng.set_game_history(&[]);
    }

    let soft_ms = if movetime_ms > 0 {
        ((movetime_ms as u64) * 80) / 100
    } else {
        0
    };
    let hard_ms = movetime_ms as u64;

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

    let lines_buf = unsafe { &mut *LAST_MULTIPV_LINES.get() };
    let (res, count) = eng.search_multipv(
        b,
        limits,
        multi_pv.max(1) as usize,
        now_opt,
        lines_buf,
        |rank, info| {
            let pv_out = unsafe { &mut *LAST_PV_BUF.get() };
            let n = info.pv_len.min(MAX_PLY);
            for i in 0..n {
                pv_out[i] = info.pv[i].0;
            }
            #[cfg(target_arch = "wasm32")]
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
            #[cfg(not(target_arch = "wasm32"))]
            let _ = (rank, info);
        },
    );

    unsafe {
        *LAST_SEARCH_NODES.get() = res.nodes;
        *LAST_SEARCH_SCORE.get() = res.score;
        *LAST_SEARCH_MOVE.get() = res.best_move.0 as u32;
        *LAST_SEARCH_DEPTH.get() = res.depth;
        *LAST_SEARCH_SELDEPTH.get() = res.seldepth;
        *LAST_SEARCH_TIME_MS.get() = res.time_ms as u32;
        *LAST_MULTIPV_COUNT.get() = count;
    }
    res.nodes
}

#[no_mangle]
pub extern "C" fn wasm_pv_ptr() -> *const u16 {
    LAST_PV_BUF.get() as *const u16
}

#[no_mangle]
pub extern "C" fn wasm_multipv_count() -> u32 {
    unsafe { *LAST_MULTIPV_COUNT.get() as u32 }
}

#[no_mangle]
pub extern "C" fn wasm_multipv_score(idx: u32) -> i32 {
    if (idx as usize) >= 4 {
        return 0;
    }
    unsafe { (*LAST_MULTIPV_LINES.get())[idx as usize].score }
}

#[no_mangle]
pub extern "C" fn wasm_multipv_pv_len(idx: u32) -> u32 {
    if (idx as usize) >= 4 {
        return 0;
    }
    unsafe { (*LAST_MULTIPV_LINES.get())[idx as usize].pv_len as u32 }
}

#[no_mangle]
pub extern "C" fn wasm_multipv_pv_ptr(idx: u32) -> *const u16 {
    if (idx as usize) >= 4 {
        return LAST_PV_BUF.get() as *const u16;
    }
    unsafe { (*LAST_MULTIPV_LINES.get())[idx as usize].pv.as_ptr() as *const u16 }
}

#[no_mangle]
pub extern "C" fn wasm_last_depth() -> i32 {
    unsafe { *LAST_SEARCH_DEPTH.get() }
}

#[no_mangle]
pub extern "C" fn wasm_last_seldepth() -> i32 {
    unsafe { *LAST_SEARCH_SELDEPTH.get() }
}

#[no_mangle]
pub extern "C" fn wasm_last_time_ms() -> u32 {
    unsafe { *LAST_SEARCH_TIME_MS.get() }
}

#[no_mangle]
pub extern "C" fn wasm_last_score() -> i32 {
    unsafe { *LAST_SEARCH_SCORE.get() }
}

#[no_mangle]
pub extern "C" fn wasm_last_move() -> u32 {
    unsafe { *LAST_SEARCH_MOVE.get() }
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
    unsafe {
        *LAST_SEARCH_NODES.get() = res.nodes;
        *LAST_SEARCH_SCORE.get() = res.score;
        *LAST_SEARCH_MOVE.get() = res.best_move.0 as u32;
    }
    res.nodes
}
