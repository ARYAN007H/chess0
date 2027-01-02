use chess0_rs::attacks::init_attacks;
use chess0_rs::board::Board;
use chess0_rs::movegen::gen_legal;
use chess0_rs::nnue::{
    clear_nnue, eval_nnue_white_pov, eval_nnue_white_pov_with_vol, nnue_has_volatility,
    nnue_loaded,
};
#[allow(unused_imports)]
use chess0_rs::nnue::load_nnue_bytes;
use chess0_rs::perft::{perft_bulk, perft_nobulk_undo, CPW_SUITE};
use chess0_rs::search::{engine_mut, EngineState, SearchLimits, MATE, MATE_BOUND, MAX_PLY};
use chess0_rs::tt::{SHARED_TT, DEFAULT_HASH_MB, MAX_HASH_MB};
use chess0_rs::types::{Move, MoveList, NONE, WHITE};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufWriter, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

mod native_pool;
use native_pool::NativeSmpPool;

static UCI_STOP: AtomicBool = AtomicBool::new(false);
static UCI_PONDERING: AtomicBool = AtomicBool::new(false);
static UCI_HELPER_STOP: AtomicBool = AtomicBool::new(false);

fn uci_is_pondering() -> bool {
    UCI_PONDERING.load(Ordering::Relaxed)
}
static SEARCH_HANDLE: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);
static SMP_POOL: OnceLock<Mutex<NativeSmpPool>> = OnceLock::new();

fn smp_pool() -> &'static Mutex<NativeSmpPool> {
    SMP_POOL.get_or_init(|| Mutex::new(NativeSmpPool::new(uci_helper_should_stop, now_ms)))
}

fn uci_should_stop() -> bool {
    UCI_STOP.load(Ordering::Relaxed)
}

fn uci_helper_should_stop() -> bool {
    UCI_STOP.load(Ordering::Relaxed) || UCI_HELPER_STOP.load(Ordering::Relaxed)
}

fn stop_and_join_search() {
    UCI_PONDERING.store(false, Ordering::Release);
    UCI_HELPER_STOP.store(true, Ordering::Release);
    UCI_STOP.store(true, Ordering::Release);
    if let Ok(mut slot) = SEARCH_HANDLE.lock() {
        if let Some(handle) = slot.take() {
            let _ = handle.join();
        }
    }
}

trait EngineBoxed {
    fn new_boxed() -> Box<Self>;
}

impl EngineBoxed for EngineState {
    fn new_boxed() -> Box<Self> {
        let layout = std::alloc::Layout::new::<EngineState>();
        unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut EngineState;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

const DATAGEN_MAX_PLIES: usize = 220;
const DATAGEN_OPENING_PLIES: usize = 8;
const DATAGEN_LABEL_CLAMP: i32 = 3200;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline(always)]
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    if let Some(i) = args.iter().position(|a| a == flag) {
        if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
            return v;
        }
    }
    default
}

fn arg_u64(args: &[String], flag: &str, default: u64) -> u64 {
    if let Some(i) = args.iter().position(|a| a == flag) {
        if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
            return v;
        }
    }
    default
}

fn arg_i32(args: &[String], flag: &str, default: i32) -> i32 {
    if let Some(i) = args.iter().position(|a| a == flag) {
        if let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) {
            return v;
        }
    }
    default
}

fn arg_string(args: &[String], flag: &str, default: &str) -> String {
    if let Some(i) = args.iter().position(|a| a == flag) {
        if let Some(v) = args.get(i + 1) {
            return v.clone();
        }
    }
    default.to_string()
}

fn write_datagen_record(out: &mut Vec<u8>, board: &Board, score: i32) {
    let start = out.len();
    out.resize(start + 36, 0);
    out[start] = board.stm;
    for pair in 0..32usize {
        let sq0 = pair * 2;
        let sq1 = sq0 + 1;
        let nib = |sq: usize| -> u8 {
            let pc = board.mailbox[sq];
            if pc == NONE {
                15
            } else if ((board.colors[WHITE] >> sq) & 1) != 0 {
                pc
            } else {
                pc + 6
            }
        };
        out[start + 1 + pair] = nib(sq0) | (nib(sq1) << 4);
    }
    let label = score.clamp(-DATAGEN_LABEL_CLAMP, DATAGEN_LABEL_CLAMP) as i16;
    let lb = label.to_le_bytes();
    out[start + 33] = lb[0];
    out[start + 34] = lb[1];
    out[start + 35] = 0;
}

fn write_datagen_record_v2(out: &mut Vec<u8>, board: &Board, deep_score: i32, static_score: i32) {
    write_datagen_record(out, board, deep_score);
    let st = static_score.clamp(-DATAGEN_LABEL_CLAMP, DATAGEN_LABEL_CLAMP) as i16;
    let swing = (deep_score - static_score).abs().min(2000) as u16;
    out.extend_from_slice(&st.to_le_bytes());
    out.extend_from_slice(&swing.to_le_bytes());
}

fn play_datagen_game(eng: &mut EngineState, rng: &mut SplitMix64, limits: SearchLimits, opening_plies: usize, ndd2: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let rec_size: usize = if ndd2 { 40 } else { 36 };
    let mut board;
    let mut hashes;
    let mut rep: HashMap<u64, u16>;

    loop {
        board = Board::from_fen(Board::STARTPOS_FEN);
        hashes = vec![board.hash];
        rep = HashMap::new();
        rep.insert(board.hash, 1u16);
        let mut opening_ok = true;
        for _ in 0..opening_plies {
            let mut list = MoveList::new();
            gen_legal(&board, &mut list);
            if list.len == 0 {
                opening_ok = false;
                break;
            }
            let mv = list.get(rng.range(list.len));
            board.make_undo(mv);
            hashes.push(board.hash);
            *rep.entry(board.hash).or_insert(0) += 1;
        }
        if opening_ok {
            break;
        }
    }

    eng.new_game_local();
    let mut result_white: Option<f64> = None;
    let mut low_count = 0u32;
    let mut high_count = 0u32;
    let mut ply = opening_plies;

    while ply < DATAGEN_MAX_PLIES {
        if board.halfmove >= 100
            || board.is_insufficient_material()
            || *rep.get(&board.hash).unwrap_or(&0) >= 3
        {
            result_white = Some(0.5);
            break;
        }

        let mut list = MoveList::new();
        gen_legal(&board, &mut list);
        if list.len == 0 {
            result_white = Some(if board.in_check() {
                if board.stm as usize == WHITE { 0.0 } else { 1.0 }
            } else {
                0.5
            });
            break;
        }

        if hashes.len() > 1 {
            eng.set_game_history(&hashes[..hashes.len() - 1]);
        } else {
            eng.set_game_history(&[]);
        }
        let res = eng.search(&mut board, limits, None, |_| {});
        if res.best_move == Move::NULL {
            result_white = Some(0.5);
            break;
        }

        if ply >= opening_plies
            && !board.in_check()
            && !res.best_move.is_capture()
            && !res.best_move.is_promo()
            && res.score.abs() < 2500
            && board.occ().count_ones() >= 5
        {
            if ndd2 {
                let raw_wpov = eval_nnue_white_pov(&board);
                let static_stm = if board.stm as usize == WHITE { raw_wpov } else { -raw_wpov };
                write_datagen_record_v2(&mut out, &board, res.score, static_stm);
            } else {
                write_datagen_record(&mut out, &board, res.score);
            }
        }

        let score_abs = res.score.abs();
        if ply >= 60 && score_abs <= 12 {
            low_count += 1;
        } else {
            low_count = 0;
        }
        if low_count >= 6 {
            result_white = Some(0.5);
            break;
        }
        if score_abs >= 900 {
            high_count += 1;
        } else {
            high_count = 0;
        }
        if high_count >= 5 {
            let stm_win = res.score > 0;
            let white_win = if board.stm as usize == WHITE { stm_win } else { !stm_win };
            result_white = Some(if white_win { 1.0 } else { 0.0 });
            break;
        }

        board.make_undo(res.best_move);
        hashes.push(board.hash);
        *rep.entry(board.hash).or_insert(0) += 1;
        ply += 1;
    }

    if result_white.is_none() {
        if board.halfmove >= 100 || board.is_insufficient_material() {
            result_white = Some(0.5);
        } else {
            let mut list = MoveList::new();
            gen_legal(&board, &mut list);
            if list.len == 0 {
                result_white = Some(if board.in_check() {
                    if board.stm as usize == WHITE { 0.0 } else { 1.0 }
                } else {
                    0.5
                });
            } else {
                result_white = Some(0.5);
            }
        }
    }

    let rw = result_white.unwrap();
    for i in (0..out.len()).step_by(rec_size) {
        let stm_white = out[i] == WHITE as u8;
        out[i + 35] = if rw == 0.5 {
            1
        } else {
            let white_won = rw == 1.0;
            let stm_won = (white_won && stm_white) || (!white_won && !stm_white);
            if stm_won { 2 } else { 0 }
        };
    }
    out
}

fn datagen_worker(
    games: usize,
    seed: u64,
    limits: SearchLimits,
    opening_plies: usize,
    total_games: usize,
    sink: &Mutex<(BufWriter<fs::File>, usize)>,
    done_games: &AtomicUsize,
    t0: Instant,
    ndd2: bool,
) {
    let mut eng = EngineState::new_boxed();
    eng.thread_id = 0;
    eng.external_stop = None;
    let mut rng = SplitMix64::new(seed);
    let mut local_buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    let rec_size: usize = if ndd2 { 40 } else { 36 };

    for _ in 0..games {
        let rec = play_datagen_game(&mut eng, &mut rng, limits, opening_plies, ndd2);
        local_buf.extend_from_slice(&rec);
        let completed = done_games.fetch_add(1, Ordering::Relaxed) + 1;

        if local_buf.len() >= 64 * 1024 || completed % 500 == 0 || completed == total_games {
            let mut guard = sink.lock().unwrap();
            guard.0.write_all(&local_buf).expect("write datagen chunk");
            guard.1 += local_buf.len() / rec_size;
            let total_pos = guard.1;
            drop(guard);
            local_buf.clear();

            if completed % 500 == 0 || completed == total_games {
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "datagen: {}/{} games | {} pos | {:.0} pos/s | {:.1} games/s",
                    completed,
                    total_games,
                    total_pos,
                    total_pos as f64 / dt,
                    completed as f64 / dt
                );
            }
        }
    }

    if !local_buf.is_empty() {
        let mut guard = sink.lock().unwrap();
        guard.0.write_all(&local_buf).expect("flush datagen tail");
        guard.1 += local_buf.len() / rec_size;
    }
}

fn run_datagen(args: &[String], use_nnue: bool, eval_file: &str) {
    let games = arg_usize(args, "--games", 200).max(1);
    let nodes = arg_u64(args, "--nodes", 5000).max(1);
    let depth = arg_i32(args, "--depth", 0).max(0);
    let threads = arg_usize(args, "--threads", 4).max(1);
    let opening_plies = arg_usize(args, "--opening-plies", DATAGEN_OPENING_PLIES).min(24);
    let out_path = arg_string(args, "--out", "data/rust-datagen.bin");
    let seed = arg_u64(args, "--seed", 12345);
    let format = arg_string(args, "--format", "ndd1");
    let ndd2 = format.eq_ignore_ascii_case("ndd2");

    if use_nnue {
        if try_load_nnue(eval_file) {
            println!("datagen: loaded NNUE {}", eval_file);
        } else {
            clear_nnue();
            eprintln!("datagen: failed to load NNUE {} — continuing with PeSTO", eval_file);
        }
    } else {
        clear_nnue();
        println!("datagen: NNUE disabled (PeSTO eval)");
    }
    if ndd2 && !nnue_loaded() {
        eprintln!("datagen: --format ndd2 requires a loaded NNUE network");
        std::process::exit(1);
    }

    let limits = if depth > 0 {
        SearchLimits { max_depth: depth, soft_ms: 0, hard_ms: 0, max_nodes: 0 }
    } else {
        SearchLimits { max_depth: 0, soft_ms: 0, hard_ms: 0, max_nodes: nodes }
    };

    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let tmp_path = format!("{}.tmp", out_path);
    let mut file = fs::File::create(&tmp_path).expect("create datagen output");
    file.write_all(if ndd2 { b"NDD2" } else { b"NDD1" }).unwrap();
    file.write_all(&0u32.to_le_bytes()).unwrap();
    let sink = Mutex::new((BufWriter::with_capacity(1 << 20, file), 0usize));
    let done_games = AtomicUsize::new(0);

    SHARED_TT.clear();
    let t0 = Instant::now();
    let workers = threads.min(games);
    let mut per_thread = vec![0usize; workers];
    for t in 0..workers {
        per_thread[t] = games / workers + if t < games % workers { 1 } else { 0 };
    }

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (t, &g) in per_thread.iter().enumerate() {
            let tseed = seed
                .wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add(0xD1B5_4A32_D192_ED03);
            let sink_ref = &sink;
            let done_ref = &done_games;
            handles.push(s.spawn(move || {
                datagen_worker(g, tseed, limits, opening_plies, games, sink_ref, done_ref, t0, ndd2)
            }));
        }
        for h in handles {
            h.join().expect("datagen worker panicked");
        }
    });

    let (mut writer, total_positions) = sink.into_inner().unwrap();
    writer.flush().unwrap();
    let mut file = writer.into_inner().expect("unwrap datagen file");
    file.seek(SeekFrom::Start(4)).unwrap();
    let count_u32 = u32::try_from(total_positions).unwrap_or(u32::MAX);
    file.write_all(&count_u32.to_le_bytes()).unwrap();
    file.flush().unwrap();
    drop(file);
    fs::rename(&tmp_path, &out_path).expect("rename datagen output");

    let dt = t0.elapsed().as_secs_f64();
    println!(
        "datagen: {} games, {} positions -> {} in {:.2}s ({:.0} pos/s, {:.2} games/s)",
        games,
        total_positions,
        out_path,
        dt,
        total_positions as f64 / dt.max(1e-6),
        games as f64 / dt.max(1e-6)
    );
}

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
    let mut total_dt = 0.0f64;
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
        total_dt += dt;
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
    println!(
        "TOTAL      nodes={:>10} time={:>6.3}s  {:>6.2} M/s",
        total_nodes,
        total_dt,
        (total_nodes as f64 / total_dt.max(1e-6)) / 1e6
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
        let (wpov, vol) = eval_nnue_white_pov_with_vol(&b);
        println!("PARITY {} | {}", wpov, fen);
        if nnue_has_volatility() {
            println!("PARITY_VOL {} | {}", vol, fen);
        }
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
        eng.acc.entries[ply + 1].computed_pair = [false, false];

        // Verify lazy vs fresh parity on every ply (both Black-to-move and White-to-move).
        let (lazy_stm, lazy_vol) = eng.acc.eval_stm_with_vol(ply + 1, &b);
        let lazy_wpov = if b.stm as usize == WHITE { lazy_stm } else { -lazy_stm };
        let (fresh_wpov, fresh_vol) = eval_nnue_white_pov_with_vol(&b);
        assert!(
            lazy_wpov == fresh_wpov && lazy_vol == fresh_vol,
            "LAZY ACC MISMATCH at ply {}: lazy=({},{}) fresh=({},{})",
            ply + 1,
            lazy_wpov,
            lazy_vol,
            fresh_wpov,
            fresh_vol
        );
        if ply % 2 == 1 {
            println!("LINE_PLY {} {} {}", ply + 1, uci, lazy_wpov);
        }
    }
    println!("LAZY_PARITY_OK");
}

#[cfg(feature = "embed-nnue")]
static EMBEDDED_NNUE: &[u8] = include_bytes!(env!("CHESS0_EMBED_NNUE"));

fn load_default_or_file_nnue(eval_file: &str) -> bool {
    if !eval_file.is_empty() && eval_file != "<embedded>" && try_load_nnue(eval_file) {
        return true;
    }
    #[cfg(feature = "embed-nnue")]
    {
        if load_nnue_bytes(EMBEDDED_NNUE) == 0 {
            return true;
        }
    }
    false
}

fn run_uci(mut use_nnue: bool, mut eval_file: String) {
    SHARED_TT.ensure_init();
    if use_nnue {
        if !load_default_or_file_nnue(&eval_file) {
            clear_nnue();
        }
    } else {
        clear_nnue();
    }

    let eng = engine_mut();
    eng.thread_id = 0;
    eng.external_stop = Some(uci_should_stop);
    eng.new_game();

    let mut board = Board::from_fen(Board::STARTPOS_FEN);
    let mut game_hashes: Vec<u64> = vec![board.hash];
    let mut threads = 1usize;
    let mut move_overhead = 20u64;
    let mut ponder_enabled = false;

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
                let _ = writeln!(stdout, "id name Chess0 1.0");
                let _ = writeln!(stdout, "id author Aryan Chaudhary");
                let _ = writeln!(
                    stdout,
                    "option name Hash type spin default {} min 1 max {}",
                    DEFAULT_HASH_MB, MAX_HASH_MB
                );
                let _ = writeln!(stdout, "option name Clear Hash type button");
                let _ = writeln!(stdout, "option name Threads type spin default 1 min 1 max 64");
                let _ = writeln!(stdout, "option name Ponder type check default false");
                let _ = writeln!(
                    stdout,
                    "option name Move Overhead type spin default 20 min 0 max 2000"
                );
                let _ = writeln!(
                    stdout,
                    "option name UseNNUE type check default {}",
                    if use_nnue { "true" } else { "false" }
                );
                let _ = writeln!(stdout, "option name EvalFile type string default {}", eval_file);
                #[cfg(feature = "tune")]
                for opt_line in chess0_rs::params::uci_options_lines() {
                    let _ = writeln!(stdout, "{}", opt_line);
                }
                let _ = writeln!(stdout, "uciok");
                let _ = stdout.flush();
            }
            "setoption" => {
                stop_and_join_search();
                if let Some(ni) = tokens.iter().position(|&t| t == "name") {
                    if let Some(vi) = tokens.iter().position(|&t| t == "value") {
                        if vi > ni + 1 {
                            let name = tokens[ni + 1..vi].join(" ").to_lowercase();
                            let val = tokens[vi + 1..].join(" ");
                            if name == "clear hash" || name == "clearhash" {
                                SHARED_TT.clear();
                            } else if name == "hash" {
                                let mb = val
                                    .parse::<usize>()
                                    .unwrap_or(DEFAULT_HASH_MB)
                                    .clamp(1, MAX_HASH_MB);
                                SHARED_TT.resize_mb(mb);
                            } else if name == "usennue" {
                                use_nnue = val.eq_ignore_ascii_case("true");
                                if use_nnue {
                                    if !load_default_or_file_nnue(&eval_file) {
                                        clear_nnue();
                                    }
                                } else {
                                    clear_nnue();
                                }
                                SHARED_TT.clear();
                            } else if name == "evalfile" {
                                eval_file = val;
                                if use_nnue && !load_default_or_file_nnue(&eval_file) {
                                    clear_nnue();
                                }
                                SHARED_TT.clear();
                            } else if name == "threads" {
                                threads = val.parse::<usize>().unwrap_or(1).clamp(1, 64);
                                if let Ok(mut pool) = smp_pool().lock() {
                                    pool.resize(threads.saturating_sub(1));
                                }
                            } else if name == "move overhead" || name == "moveoverhead" {
                                move_overhead = val.parse::<u64>().unwrap_or(20).min(2000);
                            } else if name == "ponder" {
                                ponder_enabled = val.eq_ignore_ascii_case("true");
                            } else {
                                #[cfg(feature = "tune")]
                                if let Ok(iv) = val.parse::<i32>() {
                                    let _ = chess0_rs::params::set_param(&name, iv);
                                }
                            }
                        }
                    } else {
                        let name = tokens[ni + 1..].join(" ").to_lowercase();
                        if name == "clear hash" || name == "clearhash" {
                            SHARED_TT.clear();
                        }
                    }
                }
            }
            "isready" => {
                let _ = writeln!(stdout, "readyok");
                let _ = stdout.flush();
            }
            "ucinewgame" => {
                stop_and_join_search();
                let eng = engine_mut();
                eng.thread_id = 0;
                eng.external_stop = Some(uci_should_stop);
                eng.new_game();
                if let Ok(pool) = smp_pool().lock() {
                    pool.new_game();
                }
                board = Board::from_fen(Board::STARTPOS_FEN);
                game_hashes.clear();
                game_hashes.push(board.hash);
            }
            "position" => {
                stop_and_join_search();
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
                stop_and_join_search();
                UCI_STOP.store(false, Ordering::Release);
                UCI_HELPER_STOP.store(false, Ordering::Release);

                let mut depth = 0i32;
                let mut movetime = 0u64;
                let mut wtime: Option<u64> = None;
                let mut btime: Option<u64> = None;
                let mut winc = 0u64;
                let mut binc = 0u64;
                let mut movestogo = 0u64;
                let mut max_nodes = 0u64;
                let mut infinite = false;
                let mut ponder = false;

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
                            wtime = tokens[i].parse::<i64>().ok().map(|v| v.max(0) as u64);
                        }
                        "btime" if i + 1 < tokens.len() => {
                            i += 1;
                            btime = tokens[i].parse::<i64>().ok().map(|v| v.max(0) as u64);
                        }
                        "winc" if i + 1 < tokens.len() => {
                            i += 1;
                            winc = tokens[i].parse::<i64>().unwrap_or(0).max(0) as u64;
                        }
                        "binc" if i + 1 < tokens.len() => {
                            i += 1;
                            binc = tokens[i].parse::<i64>().unwrap_or(0).max(0) as u64;
                        }
                        "movestogo" if i + 1 < tokens.len() => {
                            i += 1;
                            movestogo = tokens[i].parse().unwrap_or(0);
                        }
                        "nodes" if i + 1 < tokens.len() => {
                            i += 1;
                            max_nodes = tokens[i].parse().unwrap_or(0);
                        }
                        "infinite" => {
                            infinite = true;
                        }
                        "ponder" => {
                            ponder = true;
                        }
                        _ => {}
                    }
                    i += 1;
                }

                let clock_mode = wtime.is_some() || btime.is_some();
                let (soft_ms, hard_ms, max_depth) = if infinite {
                    (0, 0, MAX_PLY as i32 - 4)
                } else if movetime > 0 {
                    let mt = if movetime > move_overhead {
                        movetime.saturating_sub(move_overhead).max(1)
                    } else {
                        movetime.max(1)
                    };
                    (mt, mt, depth)
                } else if clock_mode {
                    let my_time = if board.stm as usize == WHITE { wtime } else { btime };
                    let my_inc = if board.stm as usize == WHITE { winc } else { binc };
                    let t = my_time.unwrap_or(0);
                    let safe_max = t.saturating_sub(move_overhead).min(t).max(1);
                    let div = if movestogo > 0 { (movestogo + 2).min(40) } else { 32 };
                    let soft = (t / div + (my_inc * 3) / 4).min(safe_max).max(1);
                    let hard = (soft * 3).min(t / 3).min(safe_max).max(soft);
                    (soft, hard, depth)
                } else if depth > 0 || max_nodes > 0 {
                    (0, 0, depth)
                } else {
                    (3000, 5000, depth)
                };

                let hist_prefix: Vec<u64> = if game_hashes.len() > 1 {
                    game_hashes[..game_hashes.len() - 1].to_vec()
                } else {
                    Vec::new()
                };
                let search_board = board;
                let limits = SearchLimits {
                    max_depth,
                    soft_ms,
                    hard_ms,
                    max_nodes,
                };
                let helper_count = threads.saturating_sub(1);
                if let Ok(mut pool) = smp_pool().lock() {
                    pool.resize(helper_count);
                }

                UCI_PONDERING.store(ponder, Ordering::Release);

                let handle = thread::spawn(move || {
                    if helper_count > 0 {
                        if let Ok(pool) = smp_pool().lock() {
                            pool.dispatch_search(search_board, limits, hist_prefix.clone());
                        }
                    }

                    let eng = engine_mut();
                    eng.thread_id = 0;
                    eng.external_stop = Some(uci_should_stop);
                    eng.ponder_active = Some(uci_is_pondering);
                    eng.set_game_history(&hist_prefix);
                    let mut mb = search_board;
                    let res = eng.search(&mut mb, limits, Some(now_ms), |info| {
                        let nps = if info.time_ms > 0 {
                            (info.nodes * 1000) / info.time_ms
                        } else {
                            info.nodes * 1000
                        };
                        let pv_str: Vec<String> = info.pv[..info.pv_len]
                            .iter()
                            .map(|&m| move_to_uci(m))
                            .collect();
                        let mut out = io::stdout();
                        let _ = writeln!(
                            out,
                            "info depth {} seldepth {} multipv 1 score {} nodes {} nps {} hashfull {} time {} pv {}",
                            info.depth,
                            info.seldepth,
                            format_score(info.score),
                            info.nodes,
                            nps,
                            SHARED_TT.hashfull(),
                            info.time_ms,
                            pv_str.join(" ")
                        );
                        let _ = out.flush();
                    });

                    UCI_HELPER_STOP.store(true, Ordering::Release);
                    let helper_nodes = if helper_count > 0 {
                        smp_pool().lock().map(|p| p.wait_search()).unwrap_or(0)
                    } else {
                        0
                    };
                    let _ = res.nodes.saturating_add(helper_nodes);

                    while (UCI_PONDERING.load(Ordering::Acquire) || infinite)
                        && !UCI_STOP.load(Ordering::Acquire)
                    {
                        thread::sleep(std::time::Duration::from_millis(2));
                    }
                    let mut out = io::stdout();
                    if ponder_enabled && res.pv_len >= 2 && res.pv[1] != Move::NULL && res.pv[0] == res.best_move {
                        let _ = writeln!(
                            out,
                            "bestmove {} ponder {}",
                            move_to_uci(res.best_move),
                            move_to_uci(res.pv[1])
                        );
                    } else {
                        let _ = writeln!(out, "bestmove {}", move_to_uci(res.best_move));
                    }
                    let _ = out.flush();
                });

                if let Ok(mut slot) = SEARCH_HANDLE.lock() {
                    *slot = Some(handle);
                }
            }
            "ponderhit" => {
                UCI_PONDERING.store(false, Ordering::Release);
            }
            "stop" => {
                UCI_PONDERING.store(false, Ordering::Release);
                UCI_STOP.store(true, Ordering::Release);
            }
            "quit" => {
                stop_and_join_search();
                if let Ok(mut pool) = smp_pool().lock() {
                    pool.shutdown_workers();
                }
                break;
            }
            _ => {}
        }
    }
    stop_and_join_search();
    if let Ok(mut pool) = smp_pool().lock() {
        pool.shutdown_workers();
    }
}

fn main() {
    init_attacks();
    let _ = START_TIME.set(Instant::now());
    let args: Vec<String> = env::args().collect();

    let mut use_nnue = true;
    #[cfg(feature = "embed-nnue")]
    let mut eval_file = "<embedded>".to_string();
    #[cfg(not(feature = "embed-nnue"))]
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
                assert!(load_default_or_file_nnue(&eval_file), "failed to load {}", eval_file);
            } else {
                clear_nnue();
            }
            run_bench(depth, use_nnue);
        }
        "bench-smp" => {
            let d: i32 = args
                .iter()
                .skip_while(|a| a.as_str() != "bench-smp")
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(13);
            let th: usize = args
                .iter()
                .skip_while(|a| a.as_str() != "bench-smp")
                .nth(2)
                .and_then(|s| s.parse().ok())
                .unwrap_or(4)
                .clamp(1, 64);
            if use_nnue {
                assert!(load_default_or_file_nnue(&eval_file), "failed to load {}", eval_file);
            } else {
                clear_nnue();
            }
            SHARED_TT.resize_mb(64);
            let fens = [
                ("startpos", Board::STARTPOS_FEN),
                ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
                ("endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
            ];
            let helper_count = th.saturating_sub(1);
            if let Ok(mut pool) = smp_pool().lock() {
                pool.resize(helper_count);
            }
            let mut total_nodes = 0u64;
            let mut total_secs = 0.0f64;
            for (name, fen) in fens {
                SHARED_TT.clear();
                UCI_STOP.store(false, Ordering::Release);
                UCI_HELPER_STOP.store(false, Ordering::Release);
                let b = Board::from_fen(fen);
                let limits = SearchLimits { max_depth: d, soft_ms: 0, hard_ms: 0, max_nodes: 0 };
                let eng = engine_mut();
                eng.thread_id = 0;
                eng.external_stop = Some(uci_should_stop);
                eng.new_game();
                if let Ok(pool) = smp_pool().lock() {
                    pool.new_game();
                    pool.dispatch_search(b, limits, Vec::new());
                }
                let t0 = Instant::now();
                let mut mb = b;
                let res = eng.search(&mut mb, limits, Some(now_ms), |_| {});
                UCI_STOP.store(true, Ordering::Release);
                UCI_HELPER_STOP.store(true, Ordering::Release);
                let hn = smp_pool().lock().map(|p| p.wait_search()).unwrap_or(0);
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                total_secs += dt;
                let pos_nodes = res.nodes.saturating_add(hn);
                total_nodes = total_nodes.saturating_add(pos_nodes);
                println!(
                    "{:<10} threads={:<2} d={}/{:<2} nodes={:>10} time={:>6.3}s {:>7.2} M/s  best={}",
                    name, th, res.depth, res.seldepth, pos_nodes, dt, (pos_nodes as f64 / 1e6) / dt, move_to_uci(res.best_move)
                );
            }
            let dt_all = total_secs.max(1e-6);
            println!(
                "TOTAL_SMP  threads={:<2} nodes={:>10} time={:>6.3}s {:>7.2} M/s",
                th, total_nodes, dt_all, (total_nodes as f64 / 1e6) / dt_all
            );
            if let Ok(mut pool) = smp_pool().lock() {
                pool.shutdown_workers();
            }
        }
        "nnue-parity" => {
            let path = args.get(2).map(|s| s.as_str()).unwrap_or("public/nnue-v1.bin");
            run_nnue_parity(path);
        }
        "datagen" => run_datagen(&args, use_nnue, &eval_file),
        #[cfg(feature = "tune")]
        "spsa-params" => {
            println!("{}", chess0_rs::params::spsa_manifest_json());
        }
        _ => run_uci(use_nnue, eval_file),
    }
}
