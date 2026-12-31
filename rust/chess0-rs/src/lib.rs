#![cfg_attr(target_arch = "wasm32", no_std)]

pub mod attacks;
pub mod board;
pub mod movegen;
pub mod perft;
pub mod types;
pub mod zobrist;

use crate::attacks::init_attacks;
use crate::board::Board;
use crate::perft::{perft_bulk, perft_nobulk_copy, perft_nobulk_undo, verify_cpw_suite};

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

#[no_mangle]
pub extern "C" fn wasm_init() {
    init_attacks();
}

#[no_mangle]
pub extern "C" fn wasm_verify_cpw() -> u32 {
    init_attacks();
    if verify_cpw_suite() { 1 } else { 0 }
}

/// mode: 0 = bulk (copy-make), 1 = nobulk copy-make, 2 = nobulk make/unmake
#[no_mangle]
pub extern "C" fn wasm_perft_startpos(depth: u32, mode: u32) -> u64 {
    init_attacks();
    let mut b = Board::from_fen(Board::STARTPOS_FEN);
    match mode {
        0 => perft_bulk(&b, depth),
        1 => perft_nobulk_copy(&b, depth),
        _ => perft_nobulk_undo(&mut b, depth),
    }
}

/// mode: 0 = bulk (copy-make), 1 = nobulk copy-make, 2 = nobulk make/unmake
#[no_mangle]
pub extern "C" fn wasm_perft_kiwipete(depth: u32, mode: u32) -> u64 {
    init_attacks();
    let mut b = Board::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    );
    match mode {
        0 => perft_bulk(&b, depth),
        1 => perft_nobulk_copy(&b, depth),
        _ => perft_nobulk_undo(&mut b, depth),
    }
}

// Standalone non-inlined probes for exact llvm-mca microarchitecture roofline proofs (native only).
#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[inline(never)]
pub extern "C" fn probe_make_copy(b: &Board, mv: types::Move) -> Board {
    b.make_copy(mv)
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[inline(never)]
pub extern "C" fn probe_make_unmake(b: &mut Board, mv: types::Move) {
    let u = b.make_undo(mv);
    core::hint::black_box(b.hash);
    b.unmake_undo(mv, u);
}

#[cfg(not(target_arch = "wasm32"))]
#[no_mangle]
#[inline(never)]
pub extern "C" fn probe_gen_legal_white(b: &Board, list: &mut types::MoveList) -> usize {
    movegen::gen_legal_side::<{ types::WHITE }>(b, list);
    list.len
}
