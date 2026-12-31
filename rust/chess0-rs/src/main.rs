use chess0_rs::attacks::init_attacks;
use chess0_rs::board::Board;
use chess0_rs::perft::{perft_bulk, perft_nobulk_copy, perft_nobulk_undo, CPW_SUITE};
use std::env;
use std::time::Instant;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn rdtsc() -> u64 {
    0
}

fn run_case(label: &str, fen: &str, depth: u32, expected: Option<u64>, mode: u32) {
    let mut b = Board::from_fen(fen);
    let h0 = b.hash;
    let ph0 = b.pawn_hash;
    let c0 = rdtsc();
    let t0 = Instant::now();
    let nodes = match mode {
        0 => perft_bulk(&b, depth),
        1 => perft_nobulk_copy(&b, depth),
        _ => perft_nobulk_undo(&mut b, depth),
    };
    let dt = t0.elapsed().as_secs_f64();
    let c1 = rdtsc();
    let cyc = c1.wrapping_sub(c0);
    let mnps = (nodes as f64 / dt) / 1e6;
    let ns_per_node = (dt * 1e9) / (nodes as f64);
    let cyc_per_node = (cyc as f64) / (nodes as f64);
    let mode_str = match mode {
        0 => "bulk",
        1 => "copy",
        _ => "undo",
    };
    assert_eq!(b.hash, h0, "Zobrist hash mismatch after unmake on {}", label);
    assert_eq!(b.pawn_hash, ph0, "Pawn hash mismatch after unmake on {}", label);
    if let Some(exp) = expected {
        assert_eq!(nodes, exp, "PERFT MISMATCH on {}: got {}, expected {}", label, nodes, exp);
    }
    println!(
        "{:<22} d={} {:<4} nodes={:>11}  time={:>6.3}s  {:>7.2} M/s  {:>6.2} ns/n  {:>6.2} tsc-cyc/n",
        label, depth, mode_str, nodes, dt, mnps, ns_per_node, cyc_per_node
    );
}

fn main() {
    init_attacks();
    // Calibrate TSC frequency
    let c0 = rdtsc();
    let t0 = Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(50));
    let dt = t0.elapsed().as_secs_f64();
    let tsc_ghz = (rdtsc().wrapping_sub(c0) as f64) / dt / 1e9;
    println!(
        "Board size: {} bytes (align {}), TSC nominal freq: {:.3} GHz",
        core::mem::size_of::<Board>(),
        core::mem::align_of::<Board>(),
        tsc_ghz
    );

    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match cmd {
        "suite" => {
            for c in CPW_SUITE {
                run_case(c.name, c.fen, c.depth, Some(c.expected), 0);
            }
            println!("CPW PERFT SUITE: ALL 6 PASS");
        }
        "bench" => {
            for c in CPW_SUITE {
                run_case(c.name, c.fen, c.depth, Some(c.expected), 0);
            }
            println!("--- Heavy Benchmarks (Bulk vs Copy-Make vs Make-Unmake) ---");
            for mode in [0u32, 1, 2] {
                run_case("startpos-d6", Board::STARTPOS_FEN, 6, Some(119_060_324), mode);
            }
            for mode in [0u32, 1, 2] {
                run_case(
                    "kiwipete-d5",
                    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                    5,
                    Some(193_690_690),
                    mode,
                );
            }
        }
        _ => {
            eprintln!("Usage: chess0-cli [suite|bench]");
            std::process::exit(1);
        }
    }
}
