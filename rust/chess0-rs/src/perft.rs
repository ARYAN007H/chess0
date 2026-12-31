use crate::board::Board;
use crate::movegen::gen_legal;
use crate::types::MoveList;

/// Mode 0: Bulk-counting legal perft using Copy-Make at internal nodes.
pub fn perft_bulk(b: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    gen_legal(b, &mut list);
    if depth == 1 {
        return list.len as u64;
    }
    let mut nodes = 0u64;
    for i in 0..list.len {
        let next = b.make_copy(list.get(i));
        nodes += perft_bulk(&next, depth - 1);
    }
    nodes
}

/// Mode 1: Non-bulk perft using Copy-Make at every leaf (zero unmake_move).
pub fn perft_nobulk_copy(b: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    gen_legal(b, &mut list);
    let mut nodes = 0u64;
    for i in 0..list.len {
        let next = b.make_copy(list.get(i));
        nodes += perft_nobulk_copy(&next, depth - 1);
    }
    nodes
}

/// Mode 2: Non-bulk perft using In-Place Make + Stack Undo + Unmake at every leaf.
pub fn perft_nobulk_undo(b: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    gen_legal(b, &mut list);
    let mut nodes = 0u64;
    for i in 0..list.len {
        let m = list.get(i);
        let u = b.make_undo(m);
        nodes += perft_nobulk_undo(b, depth - 1);
        b.unmake_undo(m, u);
    }
    nodes
}

pub struct PerftCase {
    pub name: &'static str,
    pub fen: &'static str,
    pub depth: u32,
    pub expected: u64,
}

pub const CPW_SUITE: &[PerftCase] = &[
    PerftCase {
        name: "startpos-d5",
        fen: Board::STARTPOS_FEN,
        depth: 5,
        expected: 4_865_609,
    },
    PerftCase {
        name: "kiwipete-d4",
        fen: "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        depth: 4,
        expected: 4_085_603,
    },
    PerftCase {
        name: "pos3-ep-pins-d5",
        fen: "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        depth: 5,
        expected: 674_624,
    },
    PerftCase {
        name: "pos4-castle-promo-d4",
        fen: "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        depth: 4,
        expected: 422_333,
    },
    PerftCase {
        name: "pos5-talkchess-d4",
        fen: "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        depth: 4,
        expected: 2_103_487,
    },
    PerftCase {
        name: "pos6-edwards-d4",
        fen: "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        depth: 4,
        expected: 3_894_594,
    },
];

pub fn verify_cpw_suite() -> bool {
    for case in CPW_SUITE {
        let mut b = Board::from_fen(case.fen);
        let init_hash = b.hash;
        let init_pawn_hash = b.pawn_hash;
        let got_copy = perft_bulk(&b, case.depth);
        if got_copy != case.expected {
            return false;
        }
        // Also verify Make/Unmake reversibility at depth - 1
        let got_undo = perft_nobulk_undo(&mut b, case.depth.saturating_sub(1));
        if got_undo == 0 || b.hash != init_hash || b.pawn_hash != init_pawn_hash {
            return false;
        }
    }
    true
}
