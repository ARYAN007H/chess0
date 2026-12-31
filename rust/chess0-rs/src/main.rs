use chess0_rs::attacks::init_attacks;
use chess0_rs::board::Board;
use chess0_rs::movegen::gen_legal;
use chess0_rs::nnue::{clear_nnue, eval_nnue_white_pov, load_nnue_bytes, nnue_loaded};
use chess0_rs::perft::{perft_bulk, perft_nobulk_undo, CPW_SUITE};
use chess0_rs::search::{engine_mut, SearchLimits, MATE, MATE_BOUND};
use chess0_rs::types::{Move, MoveList, WHITE};
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::OnceLock;
use std::time::Instant;

static START_TIME: OnceLock<Instant> = OnceLock::new();

fn now_ms() -> u64 {
    START_TIME
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64
}

fn move_to_uci(m: Move) -> String {
    if m == Move::NULL {
        return "(none)".to_string();
    }
    let (buf, len) = m.to_uci_bytes();
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

fn parse_uci_move(b: &Board, uci: &str) -> Option<Move> {
    let mut list = MoveList::new();
    gen_legal(b, &mut list);
    for i in 0..list.len {
        let m = list.get(i);
        if move_to_uci(m) == uci {
            return Some(m);
        }
    }
    None
}

fn format_score(score: i32) -> String {
    if score > MATE_BOUND {
        let plies = MATE - score;
        format!("mate {}", (plies + 1) / 2)
    } else if score < -MATE_BOUND {
        let plies = MATE + score;
        format!("mate -{}", (plies + 1) / 2)
    } else {
        format!("cp {}", score)
    }
}

fn try_load_nnue(path: &str) -> bool {
    match fs::read(path) {
        Ok(bytes) => load_nnue_bytes(&bytes) == 0,
        Err(_) => false,
    }
}

fn run_bench(depth: i32, use_nnue: bool) {
    let positions = [
        ("startpos", Board::STARTPOS_FEN),
        ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
        ("endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ];
    let eng = engine_mut();
    let mut total_nodes = 0u64;
    let t_all = Instant::now();
    println!(
        "=== Native Rust Search Bench (eval={}, depth={}) ===",
        if use_nnue && nnue_loaded() { "NNUE" } else { "PeSTO" },
        depth
    );
    for (name, fen) in positions {
        let mut b = Board::from_fen(fen);
        eng.new_game();
        let t0 = Instant::now();
        let res = eng.search(
            &mut b,
            SearchLimits {
                max_depth: depth,
                soft_ms: 0,
                hard_ms: 0,
                max_nodes: 0,
            },
            Some(now_ms),
            |_| {},
        );
        let dt = t0.elapsed().as_secs_f64();
        let nps = (res.nodes as f64 / dt.max(1e-6)) / 1e6;
        total_nodes += res.nodes;
        println!(
            "{:<10} d={:>2}/{:<2} nodes={:>10} time={:>6.3}s  {:>6.2} M/s  score={:>6}  best={}",
            name,
            res.depth,
            res.seldepth,
            res.nodes,
            dt,
            nps,
            format_score(res.score),
            move_to_uci(res.best_move)
        );
    }
    let dt_all = t_all.elapsed().as_secs_f64();
    println!(
        "TOTAL      nodes={:>10} time={:>6.3}s  {:>6.2} M/s",
        total_nodes,
        dt_all,
        (total_nodes as f64 / dt_all.max(1e-6)) / 1e6
    );
}

fn run_nnue_parity(path: &str) {
    let bytes = fs::read(path).expect("failed to read nnue file");
    let rc = load_nnue_bytes(&bytes);
    assert_eq!(rc, 0, "load_nnue_bytes failed with {}", rc);

    let fens = [
        Board::STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ];
    for fen in fens {
        let b = Board::from_fen(fen);
        println!("PARITY {} | {}", eval_nnue_white_pov(&b), fen);
    }

    // Also verify lazy accumulator stack matches fresh full recompute across a 24-ply sequence!
    let mut b = Board::from_fen(Board::STARTPOS_FEN);
    let eng = engine_mut();
    eng.acc.reset_root(&b);
    let line = [
        "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6",
        "b1c3", "a7a6", "f1e2", "e7e5", "d4b3", "f8e7", "e1g1", "e8g8",
        "c1e3", "c8e6", "f2f4", "e5f4", "e3f4", "b8c6", "g1h1", "d6d5",
    ];
    for (ply, uci) in line.iter().enumerate() {
        let mv = parse_uci_move(&b, uci).expect("illegal parity move");
        let mut delta = chess0_rs::board::NnueDelta::default();
        b.make_undo_delta(mv, Some(&mut delta));
        eng.acc.entries[ply + 1].delta = delta;
        eng.acc.entries[ply + 1].computed = false;

        // Deliberately skip calling eval on odd plies to test multi-ply lazy resolution!
        if ply % 2 == 1 {
            let lazy_stm = eng.acc.eval_stm(ply + 1, &b);
            let lazy_wpov = if b.stm as usize == WHITE { lazy_stm } else { -lazy_stm };
            let fresh_wpov = eval_nnue_white_pov(&b);
            assert_eq!(
                lazy_wpov, fresh_wpov,
                "LAZY ACC MISMATCH at ply {}: lazy={} fresh={}",
                ply + 1,
                lazy_wpov,
                fresh_wpov
            );
            println!("LINE_PLY {} {} {}", ply + 1, uci, lazy_wpov);
        }
    }
    println!("LAZY_PARITY_OK");
}

fn run_uci(mut use_nnue: bool, mut eval_file: String) {
    if use_nnue {
        if !try_load_nnue(&eval_file) {
            clear_nnue();
        }
    } else {
        clear_nnue();
    }

    let eng = engine_mut();
    eng.new_game();

    let mut board = Board::from_fen(Board::STARTPOS_FEN);
    let mut game_hashes: Vec<u64> = vec![board.hash];

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        match tokens[0] {
            "uci" => {
                let _ = writeln!(stdout, "id name Chess0-rs M2.2");
                let _ = writeln!(stdout, "id author Aryan Chaudhary");
                let _ = writeln!(stdout, "option name Hash type spin default 32 min 32 max 32");
                let _ = writeln!(
                    stdout,
                    "option name UseNNUE type check default {}",
                    if use_nnue { "true" } else { "false" }
                );
                let _ = writeln!(stdout, "option name EvalFile type string default {}", eval_file);
                let _ = writeln!(stdout, "uciok");
                let _ = stdout.flush();
            }
            "setoption" => {
                if let (Some(ni), Some(vi)) = (
                    tokens.iter().position(|&t| t == "name"),
                    tokens.iter().position(|&t| t == "value"),
                ) {
                    if vi > ni + 1 {
                        let name = tokens[ni + 1..vi].join(" ").to_lowercase();
                        let val = tokens[vi + 1..].join(" ");
                        if name == "usennue" {
                            use_nnue = val.eq_ignore_ascii_case("true");
                            if use_nnue {
                                if !try_load_nnue(&eval_file) {
                                    clear_nnue();
                                }
                            } else {
                                clear_nnue();
                            }
                        } else if name == "evalfile" {
                            eval_file = val;
                            if use_nnue && !try_load_nnue(&eval_file) {
                                clear_nnue();
                            }
                        }
                    }
                }
            }
            "isready" => {
                let _ = writeln!(stdout, "readyok");
                let _ = stdout.flush();
            }
            "ucinewgame" => {
                eng.new_game();
                board = Board::from_fen(Board::STARTPOS_FEN);
                game_hashes.clear();
                game_hashes.push(board.hash);
            }
            "position" => {
                let mut idx = 1usize;
                if idx < tokens.len() && tokens[idx] == "startpos" {
                    board = Board::from_fen(Board::STARTPOS_FEN);
                    idx += 1;
                } else if idx < tokens.len() && tokens[idx] == "fen" {
                    idx += 1;
                    let fen_start = idx;
                    while idx < tokens.len() && tokens[idx] != "moves" {
                        idx += 1;
                    }
                    let fen = tokens[fen_start..idx].join(" ");
                    board = Board::from_fen(&fen);
                }
                game_hashes.clear();
                game_hashes.push(board.hash);

                if idx < tokens.len() && tokens[idx] == "moves" {
                    idx += 1;
                    while idx < tokens.len() {
                        if let Some(mv) = parse_uci_move(&board, tokens[idx]) {
                            board.make_undo(mv);
                            game_hashes.push(board.hash);
                        }
                        idx += 1;
                    }
                }
            }
            "go" => {
                let mut depth = 0i32;
                let mut movetime = 0u64;
                let mut wtime: Option<u64> = None;
                let mut btime: Option<u64> = None;
                let mut winc = 0u64;
                let mut binc = 0u64;
                let mut movestogo = 0u64;
                let mut max_nodes = 0u64;

                let mut i = 1usize;
                while i < tokens.len() {
                    match tokens[i] {
                        "depth" if i + 1 < tokens.len() => {
                            i += 1;
                            depth = tokens[i].parse().unwrap_or(0);
                        }
                        "movetime" if i + 1 < tokens.len() => {
                            i += 1;
                            movetime = tokens[i].parse().unwrap_or(0);
                        }
                        "wtime" if i + 1 < tokens.len() => {
                            i += 1;
                            wtime = tokens[i].parse().ok();
                        }
                        "btime" if i + 1 < tokens.len() => {
                            i += 1;
                            btime = tokens[i].parse().ok();
                        }
                        "winc" if i + 1 < tokens.len() => {
                            i += 1;
                            winc = tokens[i].parse().unwrap_or(0);
                        }
                        "binc" if i + 1 < tokens.len() => {
                            i += 1;
                            binc = tokens[i].parse().unwrap_or(0);
                        }
                        "movestogo" if i + 1 < tokens.len() => {
                            i += 1;
                            movestogo = tokens[i].parse().unwrap_or(0);
                        }
                        "nodes" if i + 1 < tokens.len() => {
                            i += 1;
                            max_nodes = tokens[i].parse().unwrap_or(0);
                        }
                        _ => {}
                    }
                    i += 1;
                }

                let (soft_ms, hard_ms) = if movetime > 0 {
                    (movetime.saturating_mul(75) / 100, movetime)
                } else if depth > 0 || max_nodes > 0 {
                    (0, 0)
                } else {
                    let my_time = if board.stm as usize == WHITE { wtime } else { btime };
                    let my_inc = if board.stm as usize == WHITE { winc } else { binc };
                    if let Some(t) = my_time {
                        let overhead = 20u64;
                        let safe_max = t.saturating_sub(overhead).max(10);
                        let div = if movestogo > 0 { (movestogo + 2).min(40) } else { 32 };
                        let soft = (t / div + (my_inc * 3) / 4).min(safe_max).max(10);
                        let hard = (soft * 3).min(t / 3).min(safe_max).max(soft);
                        (soft, hard)
                    } else {
                        (3000, 5000)
                    }
                };

                // Pass history up to (but not including) current root hash
                let hist_prefix = if game_hashes.len() > 1 {
                    &game_hashes[..game_hashes.len() - 1]
                } else {
                    &[]
                };
                eng.set_game_history(hist_prefix);

                let res = eng.search(
                    &mut board,
                    SearchLimits {
                        max_depth: depth,
                        soft_ms,
                        hard_ms,
                        max_nodes,
                    },
                    Some(now_ms),
                    |info| {
                        let nps = if info.time_ms > 0 {
                            (info.nodes * 1000) / info.time_ms
                        } else {
                            info.nodes * 1000
                        };
                        let pv_str: Vec<String> = info.pv[..info.pv_len]
                            .iter()
                            .map(|&m| move_to_uci(m))
                            .collect();
                        let _ = writeln!(
                            stdout,
                            "info depth {} seldepth {} multipv 1 score {} nodes {} nps {} time {} pv {}",
                            info.depth,
                            info.seldepth,
                            format_score(info.score),
                            info.nodes,
                            nps,
                            info.time_ms,
                            pv_str.join(" ")
                        );
                        let _ = stdout.flush();
                    },
                );

                let _ = writeln!(stdout, "bestmove {}", move_to_uci(res.best_move));
                let _ = stdout.flush();
            }
            "quit" => break,
            _ => {}
        }
    }
}

fn main() {
    init_attacks();
    let _ = START_TIME.set(Instant::now());
    let args: Vec<String> = env::args().collect();

    let mut use_nnue = true;
    let mut eval_file = "public/nnue-v1.bin".to_string();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--no-nnue" => use_nnue = false,
            "--nnue" if i + 1 < args.len() => {
                i += 1;
                eval_file = args[i].clone();
                use_nnue = true;
            }
            _ => {}
        }
        i += 1;
    }

    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("uci");
    match cmd {
        "perft" => {
            for c in CPW_SUITE {
                let mut b = Board::from_fen(c.fen);
                let got = perft_bulk(&mut b, c.depth);
                assert_eq!(got, c.expected, "perft mismatch on {}", c.name);
            }
            let mut b = Board::from_fen(Board::STARTPOS_FEN);
            let t0 = Instant::now();
            let n = perft_bulk(&mut b, 6);
            assert_eq!(n, 119_060_324);
            println!("startpos-d6 bulk: {:.2} M/s", (n as f64 / t0.elapsed().as_secs_f64()) / 1e6);
            let t1 = Instant::now();
            let n2 = perft_nobulk_undo(&mut b, 6);
            assert_eq!(n2, 119_060_324);
            println!("startpos-d6 undo: {:.2} M/s", (n2 as f64 / t1.elapsed().as_secs_f64()) / 1e6);
        }
        "bench" => {
            let depth: i32 = args
                .iter()
                .skip(2)
                .find(|a| !a.starts_with("--") && a.parse::<i32>().is_ok())
                .and_then(|a| a.parse().ok())
                .unwrap_or(12);
            if use_nnue {
                assert!(try_load_nnue(&eval_file), "failed to load {}", eval_file);
            } else {
                clear_nnue();
            }
            run_bench(depth, use_nnue);
        }
        "nnue-parity" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("public/nnue-v1.bin");
            run_nnue_parity(path);
        }
        _ => run_uci(use_nnue, eval_file),
    }
}
