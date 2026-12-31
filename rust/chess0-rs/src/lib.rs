pub mod attacks;
pub mod board;
pub mod movegen;
pub mod perft;
pub mod types;
pub mod zobrist;

use crate::attacks::init_attacks;
use crate::board::Board;
use crate::perft::{perft_bulk, perft_nobulk, verify_cpw_suite};

#[no_mangle]
pub extern "C" fn wasm_init() {
    init_attacks();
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
        perft_nobulk(&mut b, depth)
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
        perft_nobulk(&mut b, depth)
    }
}
