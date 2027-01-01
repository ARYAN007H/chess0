//! Native-only persistent Lazy SMP helper thread pool for `chess0-cli`.
//! Eliminates per-move `thread::spawn` and `EngineState` heap reallocation, preserving
//! every helper thread's history, continuation, correction, and Finny NNUE caches across moves.

use chess0_rs::board::Board;
use chess0_rs::search::{EngineState, SearchLimits};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

#[derive(Copy, Clone, PartialEq, Eq)]
enum PoolCmd {
    Idle,
    Search,
    NewGame,
    Shutdown,
}

struct PoolState {
    generation: u64,
    cmd: PoolCmd,
    board: Board,
    limits: SearchLimits,
    hist: Vec<u64>,
    pending: usize,
    helper_nodes: u64,
}

struct PoolInner {
    mu: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

fn new_boxed_engine() -> Box<EngineState> {
    let layout = std::alloc::Layout::new::<EngineState>();
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout) as *mut EngineState;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr)
    }
}

pub struct NativeSmpPool {
    inner: Arc<PoolInner>,
    workers: Vec<JoinHandle<()>>,
    stop_fn: fn() -> bool,
    now_fn: fn() -> u64,
}

impl NativeSmpPool {
    pub fn new(stop_fn: fn() -> bool, now_fn: fn() -> u64) -> Self {
        let inner = Arc::new(PoolInner {
            mu: Mutex::new(PoolState {
                generation: 0,
                cmd: PoolCmd::Idle,
                board: Board::from_fen(Board::STARTPOS_FEN),
                limits: SearchLimits::default(),
                hist: Vec::new(),
                pending: 0,
                helper_nodes: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        Self {
            inner,
            workers: Vec::new(),
            stop_fn,
            now_fn,
        }
    }

    pub fn resize(&mut self, helper_count: usize) {
        if helper_count == self.workers.len() {
            return;
        }
        self.shutdown_workers();
        if helper_count == 0 {
            return;
        }
        {
            let mut st = self.inner.mu.lock().unwrap();
            st.cmd = PoolCmd::Idle;
            st.pending = 0;
            st.helper_nodes = 0;
        }
        for tid in 1..=helper_count {
            let inner = Arc::clone(&self.inner);
            let stop_fn = self.stop_fn;
            let now_fn = self.now_fn;
            let init_gen = { inner.mu.lock().unwrap().generation };
            let handle = thread::Builder::new()
                .name(format!("chess0-smp-{}", tid))
                .spawn(move || {
                    let mut helper = new_boxed_engine();
                    helper.thread_id = tid as u16;
                    helper.external_stop = Some(stop_fn);
                    helper.init();
                    let mut seen_gen = init_gen;
                    loop {
                        let (cmd, mut board, limits, hist) = {
                            let mut st = inner.mu.lock().unwrap();
                            while st.generation == seen_gen {
                                st = inner.work_cv.wait(st).unwrap();
                            }
                            seen_gen = st.generation;
                            let h = if st.cmd == PoolCmd::Search {
                                st.hist.clone()
                            } else {
                                Vec::new()
                            };
                            (st.cmd, st.board, st.limits, h)
                        };

                        match cmd {
                            PoolCmd::Idle => continue,
                            PoolCmd::Shutdown => {
                                let mut st = inner.mu.lock().unwrap();
                                st.pending = st.pending.saturating_sub(1);
                                if st.pending == 0 {
                                    inner.done_cv.notify_all();
                                }
                                break;
                            }
                            PoolCmd::NewGame => {
                                helper.new_game();
                                let mut st = inner.mu.lock().unwrap();
                                st.pending = st.pending.saturating_sub(1);
                                if st.pending == 0 {
                                    inner.done_cv.notify_all();
                                }
                            }
                            PoolCmd::Search => {
                                helper.init();
                                helper.set_game_history(&hist);
                                let helper_limits = SearchLimits {
                                    max_depth: limits.max_depth,
                                    soft_ms: 0,
                                    hard_ms: 0,
                                    max_nodes: 0,
                                };
                                let _ = helper.search(&mut board, helper_limits, Some(now_fn), |_| {});
                                let nodes = helper.nodes;
                                let mut st = inner.mu.lock().unwrap();
                                st.helper_nodes = st.helper_nodes.saturating_add(nodes);
                                st.pending = st.pending.saturating_sub(1);
                                if st.pending == 0 {
                                    inner.done_cv.notify_all();
                                }
                            }
                        }
                    }
                })
                .expect("spawn chess0 SMP helper thread");
            self.workers.push(handle);
        }
    }

    pub fn new_game(&self) {
        if self.workers.is_empty() {
            return;
        }
        let mut st = self.inner.mu.lock().unwrap();
        st.cmd = PoolCmd::NewGame;
        st.pending = self.workers.len();
        st.generation = st.generation.wrapping_add(1);
        self.inner.work_cv.notify_all();
        while st.pending > 0 {
            st = self.inner.done_cv.wait(st).unwrap();
        }
    }

    pub fn dispatch_search(&self, board: Board, limits: SearchLimits, hist: Vec<u64>) {
        if self.workers.is_empty() {
            return;
        }
        let mut st = self.inner.mu.lock().unwrap();
        st.board = board;
        st.limits = limits;
        st.hist = hist;
        st.cmd = PoolCmd::Search;
        st.pending = self.workers.len();
        st.helper_nodes = 0;
        st.generation = st.generation.wrapping_add(1);
        self.inner.work_cv.notify_all();
    }

    pub fn wait_search(&self) -> u64 {
        if self.workers.is_empty() {
            return 0;
        }
        let mut st = self.inner.mu.lock().unwrap();
        while st.pending > 0 {
            st = self.inner.done_cv.wait(st).unwrap();
        }
        st.helper_nodes
    }

    pub fn shutdown_workers(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let mut st = self.inner.mu.lock().unwrap();
            st.cmd = PoolCmd::Shutdown;
            st.pending = self.workers.len();
            st.generation = st.generation.wrapping_add(1);
            self.inner.work_cv.notify_all();
            while st.pending > 0 {
                st = self.inner.done_cv.wait(st).unwrap();
            }
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for NativeSmpPool {
    fn drop(&mut self) {
        self.shutdown_workers();
    }
}
