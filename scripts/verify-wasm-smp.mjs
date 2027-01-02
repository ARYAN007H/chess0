import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const INITIAL_PAGES = 2816;
const MAX_PAGES = 4096;

if (!isMainThread) {
  const { wasmBytes, memory, stopBuf, tid, depth } = workerData;
  const stopArr = new Int32Array(stopBuf);
  const imports = {
    env: {
      memory,
      js_now_ms: () => performance.now(),
      js_should_stop: () => (Atomics.load(stopArr, 0) !== 0 ? 1 : 0),
      js_on_info: () => {},
    },
  };
  const { instance } = await WebAssembly.instantiate(wasmBytes, imports);
  const ex = instance.exports;
  if (ex.wasm_is_shared_smp() !== 1) throw new Error('expected wasm_is_shared_smp() === 1');
  if (tid > 0) {
    ex.__stack_pointer.value = ex.wasm_worker_stack_top(tid);
  }
  ex.wasm_init_t(tid);
  const fen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
  const fenBytes = new TextEncoder().encode(fen);
  const ioPtr = ex.wasm_io_buf_ptr_t(tid);
  new Uint8Array(memory.buffer, ioPtr, fenBytes.length).set(fenBytes);
  if (ex.wasm_set_fen_t(tid, fenBytes.length) !== 0) throw new Error(`tid ${tid}: wasm_set_fen_t failed`);
  const t0 = performance.now();
  const nodes = Number(ex.wasm_search_t(tid, depth, 0, 1));
  const dt = Math.max(1, performance.now() - t0);
  const mv = ex.wasm_last_move_t(tid) & 0xffff;
  if (tid === 0) Atomics.store(stopArr, 0, 1);
  parentPort.postMessage({ tid, nodes, dt, mv, depth: ex.wasm_last_depth_t(tid), score: ex.wasm_last_score_t(tid) });
} else {
  const wasmPath = process.argv[2] || 'public/chess0-simd128-smp.wasm';
  const nnuePath = process.argv[3] || 'public/nnue-v1.bin';
  const depth = Number(process.argv[4] || '9');
  const wasmBytes = readFileSync(wasmPath);
  const nnueBytes = readFileSync(nnuePath);
  const memory = new WebAssembly.Memory({ initial: INITIAL_PAGES, maximum: MAX_PAGES, shared: true });
  const stopBuf = new SharedArrayBuffer(8);
  const stopArr = new Int32Array(stopBuf);
  Atomics.store(stopArr, 0, 0);

  // Initialize shared attacks + single-copy NNUE once on thread 0 before spawning concurrent workers.
  const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: {
      memory,
      js_now_ms: () => performance.now(),
      js_should_stop: () => 0,
      js_on_info: () => {},
    },
  });
  const ex = instance.exports;
  if (ex.wasm_is_shared_smp() !== 1) throw new Error('main: wasm_is_shared_smp != 1');
  if (ex.wasm_max_threads() < 4) throw new Error('main: wasm_max_threads < 4');
  ex.wasm_init_t(0);
  const nnuePtr = ex.wasm_nnue_buf_ptr();
  new Uint8Array(memory.buffer, nnuePtr, nnueBytes.length).set(nnueBytes);
  const rc = ex.wasm_load_nnue(nnueBytes.length);
  if (rc !== 0) throw new Error(`wasm_load_nnue failed: ${rc}`);
  if (ex.wasm_is_nnue_loaded() !== 1) throw new Error('NNUE not loaded');

  const selfFile = fileURLToPath(import.meta.url);
  const runWorker = (tid) =>
    new Promise((resolve, reject) => {
      const w = new Worker(selfFile, { workerData: { wasmBytes, memory, stopBuf, tid, depth } });
      w.once('message', resolve);
      w.once('error', reject);
      w.once('exit', (code) => {
        if (code !== 0) reject(new Error(`worker ${tid} exited ${code}`));
      });
    });

  const [r0, r1] = await Promise.all([runWorker(0), runWorker(1)]);
  if (!r0.mv || r0.nodes <= 0 || r1.nodes <= 0) {
    throw new Error(`Invalid SMP search result: ${JSON.stringify({ r0, r1 })}`);
  }
  const totalNodes = r0.nodes + r1.nodes;
  const nps = ((totalNodes / (r0.dt / 1000)) / 1e6).toFixed(2);
  console.log(
    `PASS [wasm-simd128-smp 2T shared 64MiB TT]: d=${r0.depth} score=${r0.score} t0=${r0.nodes} t1=${r1.nodes} total=${totalNodes} (${nps} M/s)`,
  );
}
