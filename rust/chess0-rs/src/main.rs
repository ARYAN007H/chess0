use chess0_rs::attacks::init_attacks;
use chess0_rs::board::Board;
use chess0_rs::perft::{perft_bulk, perft_nobulk, CPW_SUITE};
use std::env;
use std::time::Instant;

fn run_case(label: &str, fen: &str, depth: u32, expected: Option<u64>, bulk: bool) {
    let mut b = Board::from_fen(fen);
    let h0 = b.hash;
    let ph0 = b.pawn_hash;
    let t0 = Instant::now();
    let nodes = if bulk {
        perft_bulk(&mut b, depth)
    } else {
        perft_nobulk(&mut b, depth)
    };
    let dt = t0.elapsed().as_secs_f64();
    let mnps = (nodes as f64 / dt) / 1e6;
    let ns_per_leaf = (dt * 1e9) / (nodes as f64);
    assert_eq!(b.hash, h0, "Zobrist hash mismatch after unmake on {}", label);
    assert_eq!(b.pawn_hash, ph0, "Pawn hash mismatch after unmake on {}", label);
    if let Some(exp) = expected {
        assert_eq!(nodes, exp, "PERFT MISMATCH on {}: got {}, expected {}", label, nodes, exp);
    }
    println!(
        "{:<24} depth={} {:<6} nodes={:>12}  time={:>7.3}s  {:>7.2} M/s  {:>6.2} ns/node",
        label,
        depth,
        if bulk { "bulk" } else { "nobulk" },
        nodes,
        dt,
        mnps,
        ns_per_leaf
    );
}

fn main() {
    init_attacks();
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match cmd {
        "suite" => {
            for c in CPW_SUITE {
                run_case(c.name, c.fen, c.depth, Some(c.expected), true);
            }
            println!("CPW PERFT SUITE: ALL 6 PASS");
        }
        "bench" => {
            for c in CPW_SUITE {
                run_case(c.name, c.fen, c.depth, Some(c.expected), true);
            }
            println!("--- Heavy Benchmarks ---");
            run_case("startpos-d6", Board::STARTPOS_FEN, 6, Some(119_060_324), true);
            run_case("startpos-d6", Board::STARTPOS_FEN, 6, Some(119_060_324), false);
            run_case(
                "kiwipete-d5",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                5,
                Some(193_690_690),
                true,
            );
            run_case(
                "kiwipete-d5",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                5,
                Some(193_690_690),
                false,
            );
        }
        "perft6-nobulk" => {
            run_case("startpos-d6", Board::STARTPOS_FEN, 6, Some(119_060_324), false);
        }
        "perft6-bulk" => {
            run_case("startpos-d6", Board::STARTPOS_FEN, 6, Some(119_060_324), true);
        }
        _ => {
            eprintln!("Usage: chess0-cli [suite|bench|perft6-bulk|perft6-nobulk]");
            std::process::exit(1);
        }
    }
}
