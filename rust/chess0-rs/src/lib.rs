#![cfg_attr(target_arch = "wasm32", no_std)]

pub mod attacks;
pub mod board;
pub mod eval;
pub mod movegen;
pub mod nnue;
pub mod perft;
pub mod search;
pub mod tt;
pub mod types;
pub mod zobrist;

use crate::attacks::init_attacks;
use crate::board::Board;
use crate::nnue::{clear_nnue, eval_nnue_white_pov, load_nnue_bytes};
use crate::perft::{perft_bulk, perft_nobulk_undo, verify_cpw_suite};
use crate::search::{engine_mut, SearchLimits};
use core::cell::UnsafeCell;

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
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

/// 4 MiB upload buffer for zero-copy JS -> WASM NNUE weight loading.
pub const MAX_NNUE_FILE_BYTES: usize = 4 * 1024 * 1024;
static NNUE_UPLOAD_BUF: SyncCell<[u8; MAX_NNUE_FILE_BYTES]> =
    SyncCell::new([0u8; MAX_NNUE_FILE_BYTES]);
static LAST_SEARCH_NODES: SyncCell<u64> = SyncCell::new(0);
static LAST_SEARCH_SCORE: SyncCell<i32> = SyncCell::new(0);
static LAST_SEARCH_MOVE: SyncCell<u32> = SyncCell::new(0);

#[no_mangle]
pub extern "C" fn wasm_init() {
    init_attacks();
    engine_mut().init();
}

#[no_mangle]
pub extern "C" fn wasm_nnue_buf_ptr() -> *mut u8 {
    NNUE_UPLOAD_BUF.get() as *mut u8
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

/// Evaluates one of 3 standard benchmark positions (0=startpos, 1=kiwipete, 2=endgame) in white POV cp.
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

/// Searches benchmark position `pos_id` (0=startpos, 1=kiwipete, 2=endgame) to fixed `depth`.
/// Returns node count; read score/move via wasm_last_score() / wasm_last_move().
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
    eng.new_game();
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

#[no_mangle]
pub extern "C" fn wasm_last_score() -> i32 {
    unsafe { *LAST_SEARCH_SCORE.get() }
}

#[no_mangle]
pub extern "C" fn wasm_last_move() -> u32 {
    unsafe { *LAST_SEARCH_MOVE.get() }
}
