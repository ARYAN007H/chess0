//! Streaming C ABI feeder for Stockfish `.binpack` / `.binpack.zst` and Chess0 NDD1 `.bin`.
//! Feature indices match `rust/chess0-rs/src/nnue.rs` bit-for-bit.

use sfbinpack::chess::color::Color;
use sfbinpack::chess::piece::Piece;
use sfbinpack::chess::r#move::MoveType;
use sfbinpack::{parse_chunk, TrainingDataEntry};
use std::ffi::{c_char, CStr};
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use zstd::stream::read::Decoder;

const BATCH: usize = 4096;
const CHANNEL_CAP: usize = 16;
const NDD1_BLOCK: usize = 100_000;
const NDD1_RECORD: usize = 36;
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const MAX_BINP_CHUNK_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Sample {
    feat_us: [u16; 32],
    feat_them: [u16; 32],
    bucket: u8,
    cp: i16,
    wdl: u8,
}

impl Sample {
    fn padding(inp: u16) -> Self {
        Self {
            feat_us: [inp; 32],
            feat_them: [inp; 32],
            bucket: 0,
            cp: 0,
            wdl: 1,
        }
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_index(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }

    fn keep_35pct(&mut self) -> bool {
        (self.next_u64() % 100) < 35
    }
}

enum RawJob {
    Binpack(Vec<u8>),
    Ndd1(Vec<u8>),
}

#[derive(Clone, Copy)]
struct EncCfg {
    king_buckets: usize,
    out_buckets: usize,
    inp: u16,
}

pub struct Feeder {
    sample_rx: Mutex<Receiver<Vec<Sample>>>,
    reservoir: Vec<Sample>,
    pending: Vec<Sample>,
    reservoir_size: usize,
    filled: usize,
    incoming_done: bool,
    rng: SplitMix64,
    raw: Arc<AtomicU64>,
    kept: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    io_err: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

fn halfk_bucket_mirror(king_sq: usize, persp_white: bool, king_buckets: usize) -> (usize, bool) {
    if king_buckets <= 1 {
        return (0, false);
    }
    let mut king = if persp_white { king_sq } else { king_sq ^ 56 };
    let mirror = (king & 7) >= 4;
    if mirror {
        king ^= 7;
    }
    let file = king & 7;
    let rank = king >> 3;
    let bucket = match king_buckets {
        32 => rank * 4 + file,
        16 => (rank >> 1) * 4 + file,
        _ => (if rank >= 4 { 4 } else { 0 }) + file,
    };
    (bucket, mirror)
}

#[inline(always)]
fn feature_index_pre(
    pc: usize,
    color_white: bool,
    sq: usize,
    persp_white: bool,
    bucket_base: usize,
    mirror: bool,
) -> u16 {
    let own = color_white == persp_white;
    let mut oriented = if persp_white { sq } else { sq ^ 56 };
    if mirror {
        oriented ^= 7;
    }
    (bucket_base + (if own { pc } else { pc + 6 }) * 64 + oriented) as u16
}

fn encode_sf_entry(entry: &TrainingDataEntry, cfg: EncCfg, rng: &mut SplitMix64) -> Option<Sample> {
    let score = entry.score;
    let s32 = entry.score as i32;
    if s32.abs() > 2500 || entry.ply < 16 {
        return None;
    }
    let mt = entry.mv.mtype();
    if mt == MoveType::EnPassant || mt == MoveType::Promotion {
        return None;
    }
    if mt != MoveType::Castle && entry.pos.piece_at(entry.mv.to()) != Piece::none() {
        return None;
    }
    let pcs = entry.pos.occupied().count() as usize;
    if pcs < 4 {
        return None;
    }
    if s32.abs() >= 1000 && !rng.keep_35pct() {
        return None;
    }
    let stm = entry.pos.side_to_move();
    if entry.pos.is_checked(stm) {
        return None;
    }

    let persp_white = stm == Color::White;
    let wk = entry.pos.king_sq(Color::White).index() as usize;
    let bk = entry.pos.king_sq(Color::Black).index() as usize;
    let k_us = if persp_white { wk } else { bk };
    let k_them = if persp_white { bk } else { wk };
    let (b_us, m_us) = halfk_bucket_mirror(k_us, persp_white, cfg.king_buckets);
    let (b_th, m_th) = halfk_bucket_mirror(k_them, !persp_white, cfg.king_buckets);
    let base_us = b_us * 768;
    let base_th = b_th * 768;

    let mut sample = Sample::padding(cfg.inp);
    let mut n = 0usize;
    let mut occ = entry.pos.occupied();
    while occ.count() != 0 {
        let sq = occ.pop();
        let piece = entry.pos.piece_at(sq);
        if piece == Piece::none() {
            continue;
        }
        if n >= 32 {
            break;
        }
        let pc = piece.piece_type().ordinal() as usize;
        let color_white = piece.color() == Color::White;
        let sqi = sq.index() as usize;
        sample.feat_us[n] = feature_index_pre(pc, color_white, sqi, persp_white, base_us, m_us);
        sample.feat_them[n] = feature_index_pre(pc, color_white, sqi, !persp_white, base_th, m_th);
        n += 1;
    }

    sample.bucket = ((pcs.saturating_sub(2) / 4).min(cfg.out_buckets.saturating_sub(1))) as u8;
    sample.cp = score.clamp(-3200, 3200);
    sample.wdl = (entry.result + 1).clamp(0, 2) as u8;
    Some(sample)
}

fn encode_ndd1_record(rec: &[u8], cfg: EncCfg) -> Option<Sample> {
    if rec.len() < NDD1_RECORD {
        return None;
    }
    let stm = rec[0];
    let mut codes = [15u8; 64];
    for pair in 0..32 {
        let b = rec[1 + pair];
        codes[pair * 2] = b & 0x0F;
        codes[pair * 2 + 1] = b >> 4;
    }
    let mut pcs = 0usize;
    let mut wk = 64usize;
    let mut bk = 64usize;
    for (sq, &code) in codes.iter().enumerate() {
        if code < 12 {
            pcs += 1;
            if code == 5 {
                wk = sq;
            } else if code == 11 {
                bk = sq;
            }
        }
    }
    if pcs < 4 || wk >= 64 || bk >= 64 {
        return None;
    }
    let cp = i16::from_le_bytes([rec[33], rec[34]]);
    if (cp as i32).abs() > 2500 {
        return None;
    }
    let persp_white = stm == 0;
    let k_us = if persp_white { wk } else { bk };
    let k_them = if persp_white { bk } else { wk };
    let (b_us, m_us) = halfk_bucket_mirror(k_us, persp_white, cfg.king_buckets);
    let (b_th, m_th) = halfk_bucket_mirror(k_them, !persp_white, cfg.king_buckets);
    let base_us = b_us * 768;
    let base_th = b_th * 768;

    let mut sample = Sample::padding(cfg.inp);
    let mut n = 0usize;
    for (sq, &code) in codes.iter().enumerate() {
        if code >= 12 {
            continue;
        }
        if n >= 32 {
            break;
        }
        let pc = (code % 6) as usize;
        let color_white = code < 6;
        sample.feat_us[n] = feature_index_pre(pc, color_white, sq, persp_white, base_us, m_us);
        sample.feat_them[n] = feature_index_pre(pc, color_white, sq, !persp_white, base_th, m_th);
        n += 1;
    }
    sample.bucket = ((pcs.saturating_sub(2) / 4).min(cfg.out_buckets.saturating_sub(1))) as u8;
    sample.cp = cp.clamp(-3200, 3200);
    sample.wdl = rec[35].min(2);
    Some(sample)
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> std::io::Result<bool> {
    match r.read_exact(buf) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

enum InputReader {
    Ndd1(BufReader<File>),
    RawBinpack(BufReader<File>),
    ZstBinpack(Decoder<'static, BufReader<File>>),
}

fn open_input(path: &str) -> std::io::Result<InputReader> {
    let mut file = File::open(path)?;
    let mut mag = [0u8; 4];
    file.read_exact(&mut mag)?;
    file.seek(SeekFrom::Start(0))?;
    let is_ndd1 = &mag == b"NDD1";
    let is_zst = path.ends_with(".zst") || mag == ZSTD_MAGIC;
    let buf = BufReader::with_capacity(2 << 20, file);
    if is_ndd1 {
        Ok(InputReader::Ndd1(buf))
    } else if is_zst {
        let dec = Decoder::with_buffer(buf).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
        Ok(InputReader::ZstBinpack(dec))
    } else {
        Ok(InputReader::RawBinpack(buf))
    }
}

fn read_binp_header<R: Read>(r: &mut R) -> std::io::Result<Option<usize>> {
    let mut hdr = [0u8; 8];
    if !read_exact_or_eof(r, &mut hdr)? {
        return Ok(None);
    }
    if &hdr[0..4] != b"BINP" {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "binpack chunk missing BINP magic",
        ));
    }
    let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    if len > MAX_BINP_CHUNK_BYTES {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            format!("binpack chunk length {len} exceeds limit {MAX_BINP_CHUNK_BYTES}"),
        ));
    }
    Ok(Some(len))
}

fn reader_loop(
    paths: Vec<String>,
    tx: SyncSender<RawJob>,
    stop: Arc<AtomicBool>,
    shard_rank: u64,
    shard_world: u64,
) -> std::io::Result<()> {
    let mut chunk_idx: u64 = 0;
    for path in paths {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        match open_input(&path)? {
            InputReader::Ndd1(mut reader) => {
                let mut hdr = [0u8; 8];
                if !read_exact_or_eof(&mut reader, &mut hdr)? {
                    continue;
                }
                if &hdr[0..4] != b"NDD1" {
                    return Err(std::io::Error::new(ErrorKind::InvalidData, "bad NDD1 header"));
                }
                let count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                let mut left = count;
                while left > 0 && !stop.load(Ordering::Relaxed) {
                    let take = left.min(NDD1_BLOCK);
                    let bytes = take * NDD1_RECORD;
                    let idx = chunk_idx;
                    chunk_idx += 1;
                    if (idx % shard_world) != shard_rank {
                        reader.seek_relative(bytes as i64)?;
                        left -= take;
                        continue;
                    }
                    let mut block = vec![0u8; bytes];
                    reader.read_exact(&mut block)?;
                    if tx.send(RawJob::Ndd1(block)).is_err() {
                        return Ok(());
                    }
                    left -= take;
                }
            }
            InputReader::RawBinpack(mut reader) => {
                while !stop.load(Ordering::Relaxed) {
                    let Some(len) = read_binp_header(&mut reader)? else {
                        break;
                    };
                    let idx = chunk_idx;
                    chunk_idx += 1;
                    if (idx % shard_world) != shard_rank {
                        reader.seek_relative(len as i64)?;
                        continue;
                    }
                    let mut chunk = vec![0u8; len];
                    reader.read_exact(&mut chunk)?;
                    if tx.send(RawJob::Binpack(chunk)).is_err() {
                        return Ok(());
                    }
                }
            }
            InputReader::ZstBinpack(mut reader) => {
                while !stop.load(Ordering::Relaxed) {
                    let Some(len) = read_binp_header(&mut reader)? else {
                        break;
                    };
                    let idx = chunk_idx;
                    chunk_idx += 1;
                    if (idx % shard_world) != shard_rank {
                        let copied = std::io::copy(
                            &mut (&mut reader).take(len as u64),
                            &mut std::io::sink(),
                        )?;
                        if copied < len as u64 {
                            break;
                        }
                        continue;
                    }
                    let mut chunk = vec![0u8; len];
                    reader.read_exact(&mut chunk)?;
                    if tx.send(RawJob::Binpack(chunk)).is_err() {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

fn worker_loop(
    rx: Arc<Mutex<Receiver<RawJob>>>,
    tx: SyncSender<Vec<Sample>>,
    cfg: EncCfg,
    seed: u64,
    raw: Arc<AtomicU64>,
    kept: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
) {
    let mut rng = SplitMix64::new(seed);
    let mut batch = Vec::with_capacity(BATCH);
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let job = {
            let guard = rx.lock().unwrap();
            guard.recv_timeout(Duration::from_millis(25))
        };
        let job = match job {
            Ok(j) => j,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        match job {
            RawJob::Binpack(chunk) => {
                let entries = parse_chunk(&chunk);
                raw.fetch_add(entries.len() as u64, Ordering::Relaxed);
                let mut local_kept: u64 = 0;
                for entry in &entries {
                    if let Some(sample) = encode_sf_entry(entry, cfg, &mut rng) {
                        local_kept += 1;
                        batch.push(sample);
                        if batch.len() == BATCH {
                            if tx.send(std::mem::take(&mut batch)).is_err() {
                                return;
                            }
                            batch = Vec::with_capacity(BATCH);
                        }
                    }
                }
                kept.fetch_add(local_kept, Ordering::Relaxed);
            }
            RawJob::Ndd1(block) => {
                let n = block.len() / NDD1_RECORD;
                raw.fetch_add(n as u64, Ordering::Relaxed);
                let mut local_kept: u64 = 0;
                for i in 0..n {
                    let rec = &block[i * NDD1_RECORD..(i + 1) * NDD1_RECORD];
                    if let Some(sample) = encode_ndd1_record(rec, cfg) {
                        if sample.cp.abs() >= 1000 && !rng.keep_35pct() {
                            continue;
                        }
                        local_kept += 1;
                        batch.push(sample);
                        if batch.len() == BATCH {
                            if tx.send(std::mem::take(&mut batch)).is_err() {
                                return;
                            }
                            batch = Vec::with_capacity(BATCH);
                        }
                    }
                }
                kept.fetch_add(local_kept, Ordering::Relaxed);
            }
        }
    }
    if stop.load(Ordering::Relaxed) {
        return;
    }
    if !batch.is_empty() {
        let _ = tx.send(batch);
    }
}

impl Feeder {
    fn recv_sample(&mut self) -> Option<Sample> {
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(sample) = self.pending.pop() {
                return Some(sample);
            }
            if self.incoming_done {
                return None;
            }
            match self
                .sample_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_millis(50))
            {
                Ok(batch) => {
                    self.pending = batch;
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    self.incoming_done = true;
                    return None;
                }
            }
        }
    }

    fn ensure_reservoir(&mut self) {
        while self.filled < self.reservoir_size {
            match self.recv_sample() {
                Some(sample) => {
                    self.reservoir.push(sample);
                    self.filled += 1;
                }
                None => break,
            }
        }
    }

    fn next_sample(&mut self) -> Option<Sample> {
        self.ensure_reservoir();
        if self.filled == 0 {
            return None;
        }
        if !self.incoming_done {
            if let Some(sample) = self.recv_sample() {
                let idx = self.rng.gen_index(self.filled);
                let out = self.reservoir[idx];
                self.reservoir[idx] = sample;
                return Some(out);
            }
        }
        let idx = self.rng.gen_index(self.filled);
        let out = self.reservoir[idx];
        self.filled -= 1;
        self.reservoir[idx] = self.reservoir[self.filled];
        self.reservoir.pop();
        Some(out)
    }
}

fn parse_paths(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[no_mangle]
pub extern "C" fn feeder_create(
    paths_csv: *const c_char,
    king_buckets: u32,
    out_buckets: u32,
    threads: u32,
    reservoir_size: u32,
    seed: u64,
) -> *mut Feeder {
    feeder_create_sharded(paths_csv, king_buckets, out_buckets, threads, reservoir_size, seed, 0, 1)
}

#[no_mangle]
pub extern "C" fn feeder_create_sharded(
    paths_csv: *const c_char,
    king_buckets: u32,
    out_buckets: u32,
    threads: u32,
    reservoir_size: u32,
    seed: u64,
    shard_rank: u32,
    shard_world: u32,
) -> *mut Feeder {
    if paths_csv.is_null() {
        return std::ptr::null_mut();
    }
    let csv = unsafe { CStr::from_ptr(paths_csv) };
    let csv = match csv.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let paths = parse_paths(csv);
    if paths.is_empty() {
        return std::ptr::null_mut();
    }
    let kb = match king_buckets {
        1 | 8 | 16 | 32 => king_buckets as usize,
        _ => return std::ptr::null_mut(),
    };
    let ob = out_buckets.clamp(1, 8) as usize;
    let n_threads = threads.clamp(1, 16) as usize;
    let res_size = (reservoir_size.max(1)) as usize;
    let cfg = EncCfg {
        king_buckets: kb,
        out_buckets: ob,
        inp: (kb * 768) as u16,
    };

    let (raw_tx, raw_rx) = sync_channel::<RawJob>(CHANNEL_CAP);
    let (sample_tx, sample_rx) = sync_channel::<Vec<Sample>>(CHANNEL_CAP);
    let raw_rx = Arc::new(Mutex::new(raw_rx));
    let stop = Arc::new(AtomicBool::new(false));
    let io_err = Arc::new(AtomicBool::new(false));
    let raw = Arc::new(AtomicU64::new(0));
    let kept = Arc::new(AtomicU64::new(0));

    let mut handles = Vec::new();
    {
        let stop_r = Arc::clone(&stop);
        let io_err_r = Arc::clone(&io_err);
        let world = (shard_world.max(1)) as u64;
        let rank = (shard_rank as u64) % world;
        handles.push(thread::spawn(move || {
            if let Err(e) = reader_loop(paths, raw_tx, stop_r, rank, world) {
                io_err_r.store(true, Ordering::Release);
                eprintln!("binpack-feeder I/O error: {e}");
            }
        }));
    }
    for t in 0..n_threads {
        let rx = Arc::clone(&raw_rx);
        let tx = sample_tx.clone();
        let raw_c = Arc::clone(&raw);
        let kept_c = Arc::clone(&kept);
        let stop_c = Arc::clone(&stop);
        let wseed = seed.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        handles.push(thread::spawn(move || {
            worker_loop(rx, tx, cfg, wseed, raw_c, kept_c, stop_c);
        }));
    }
    drop(sample_tx);

    let feeder = Feeder {
        sample_rx: Mutex::new(sample_rx),
        reservoir: Vec::with_capacity(res_size.min(1 << 20)),
        pending: Vec::new(),
        reservoir_size: res_size,
        filled: 0,
        incoming_done: false,
        rng: SplitMix64::new(seed ^ 0xD1B5_4A32_D192_ED03),
        raw,
        kept,
        stop,
        io_err,
        handles,
    };
    Box::into_raw(Box::new(feeder))
}

#[no_mangle]
pub extern "C" fn feeder_had_error(feeder: *mut Feeder) -> u32 {
    if feeder.is_null() {
        return 0;
    }
    let f = unsafe { &*feeder };
    if f.io_err.load(Ordering::Acquire) { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn feeder_next_batch(
    feeder: *mut Feeder,
    batch_size: u32,
    out_us: *mut u16,
    out_them: *mut u16,
    out_bkt: *mut u8,
    out_cp: *mut i16,
    out_wdl: *mut u8,
) -> u32 {
    if feeder.is_null()
        || out_us.is_null()
        || out_them.is_null()
        || out_bkt.is_null()
        || out_cp.is_null()
        || out_wdl.is_null()
        || batch_size == 0
    {
        return 0;
    }
    let feeder = unsafe { &mut *feeder };
    let n = batch_size as usize;
    let mut got = 0usize;
    while got < n {
        if feeder.stop.load(Ordering::Relaxed) {
            break;
        }
        let sample = match feeder.next_sample() {
            Some(s) => s,
            None => break,
        };
        unsafe {
            std::ptr::copy_nonoverlapping(sample.feat_us.as_ptr(), out_us.add(got * 32), 32);
            std::ptr::copy_nonoverlapping(sample.feat_them.as_ptr(), out_them.add(got * 32), 32);
            *out_bkt.add(got) = sample.bucket;
            *out_cp.add(got) = sample.cp;
            *out_wdl.add(got) = sample.wdl;
        }
        got += 1;
    }
    got as u32
}

#[no_mangle]
pub extern "C" fn feeder_stats(feeder: *mut Feeder, out_raw: *mut u64, out_kept: *mut u64) {
    if feeder.is_null() {
        return;
    }
    let feeder = unsafe { &*feeder };
    unsafe {
        if !out_raw.is_null() {
            *out_raw = feeder.raw.load(Ordering::Relaxed);
        }
        if !out_kept.is_null() {
            *out_kept = feeder.kept.load(Ordering::Relaxed);
        }
    }
}

#[no_mangle]
pub extern "C" fn feeder_stop(feeder: *mut Feeder) {
    if feeder.is_null() {
        return;
    }
    let f = unsafe { &*feeder };
    f.stop.store(true, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn feeder_destroy(feeder: *mut Feeder) {
    if feeder.is_null() {
        return;
    }
    let mut boxed = unsafe { Box::from_raw(feeder) };
    boxed.stop.store(true, Ordering::Relaxed);
    let (_tx, rx) = sync_channel::<Vec<Sample>>(1);
    *boxed.sample_rx.lock().unwrap() = rx;
    for h in boxed.handles.drain(..) {
        let _ = h.join();
    }
}
