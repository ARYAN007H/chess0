import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const INITIAL_PAGES = 2816;
const MAX_PAGES = 4096;

if (!isMainThread) {
  const { role, wasmModule, memory, tid, depth, helperThreads, fen } = workerData;
  const infoLog = [];
  const imports = {
    env: {
      memory,
      js_now_ms: () => performance.now(),
      js_should_stop: () => 0,
      js_on_info: (d, seld, score, nodesLo, nodesHi, timeMs) => {
        const nodes = (nodesHi >>> 0) * 0x1_0000_0000 + (nodesLo >>> 0);
        infoLog.push({ d, seld, score, nodes, timeMs: timeMs >>> 0 });
      },
    },
  };
  const instance = await WebAssembly.instantiate(wasmModule, imports);
  const ex = instance.exports;
  if (ex.wasm_is_shared_smp() !== 1) throw new Error('expected wasm_is_shared_smp() === 1');
  if (tid > 0) {
    ex.__stack_pointer.value = ex.wasm_worker_stack_top(tid);
  }
  ex.wasm_init_t(tid);

  if (role === 'helper') {
    parentPort.postMessage({ ready: true, tid });
    ex.wasm_helper_loop(tid);
    parentPort.postMessage({ exited: true, tid });
  } else if (role === 'leader') {
    const ctrlPtr = ex.wasm_smp_ctrl_ptr() >>> 0;
    const ctrl = new Int32Array(memory.buffer, ctrlPtr, 10);
    const fenBytes = new TextEncoder().encode(fen);
    const ioPtr = ex.wasm_io_buf_ptr_t(0);
    new Uint8Array(memory.buffer, ioPtr, fenBytes.length).set(fenBytes);
    if (ex.wasm_set_fen_t(0, fenBytes.length) !== 0) throw new Error('leader wasm_set_fen_t failed');

    const runBench = (hThreads, d, gen) => {
      infoLog.length = 0;
      Atomics.store(ctrl, 2, gen);
      Atomics.store(ctrl, 1, 0);
      const t0 = performance.now();
      const totalNodes = Number(ex.wasm_search_smp(d, 0, 1, hThreads, gen));
      const dt = Math.max(1, performance.now() - t0);
      const activeRem = Atomics.load(ctrl, 4);
      if (activeRem !== 0) throw new Error(`Join barrier leak: active_helpers=${activeRem}`);
      const mv = ex.wasm_last_move_t(0) & 0xffff;
      if (!mv || totalNodes <= 0) throw new Error(`Invalid search: mv=${mv} nodes=${totalNodes}`);
      return {
        threads: 1 + hThreads,
        depth: ex.wasm_last_depth_t(0),
        score: ex.wasm_last_score_t(0),
        mv,
        totalNodes,
        dt,
        nps: totalNodes / (dt / 1000),
        infoCount: infoLog.length,
        lastInfoNodes: infoLog.length > 0 ? infoLog[infoLog.length - 1].nodes : 0,
      };
    };

    const r1 = runBench(0, depth, 1);
    ex.wasm_reset_engine_t(0);
    const r2 = runBench(Math.min(1, helperThreads), depth, 2);
    ex.wasm_reset_engine_t(0);
    const r4 = helperThreads >= 3 ? runBench(3, depth, 3) : null;

    // 10-cycle rapid back-to-back Futex search stress test (proves zero overlap race & clean barrier)
    let stressNodes = 0;
    for (let c = 0; c < 10; c++) {
      const gen = 10 + c;
      Atomics.store(ctrl, 2, gen);
      Atomics.store(ctrl, 1, 0);
      const n = Number(ex.wasm_search_smp(Math.max(4, depth - 3), 0, 1, Math.min(3, helperThreads), gen));
      const rem = Atomics.load(ctrl, 4);
      if (rem !== 0) throw new Error(`Stress cycle ${c}: active_helpers=${rem}`);
      if (n <= 0) throw new Error(`Stress cycle ${c}: 0 nodes`);
      stressNodes += n;
    }

    parentPort.postMessage({ r1, r2, r4, stressNodes, registered: ex.wasm_smp_registered_helpers() });
  }
} else {
  const wasmPath = process.argv[2] || 'public/chess0-simd128-smp.wasm';
  const nnuePath = process.argv[3] || 'public/nnue-v1.bin';
  const depth = Number(process.argv[4] || '9');
  const wasmBytes = readFileSync(wasmPath);
  const nnueBytes = readFileSync(nnuePath);
  const wasmModule = await WebAssembly.compile(wasmBytes);
  const memory = new WebAssembly.Memory({ initial: INITIAL_PAGES, maximum: MAX_PAGES, shared: true });

  // Single-copy init of attacks + NNUE on main setup instance (never calls memory_atomic_wait32)
  const setupInstance = await WebAssembly.instantiate(wasmModule, {
    env: {
      memory,
      js_now_ms: () => performance.now(),
      js_should_stop: () => 0,
      js_on_info: () => {},
    },
  });
  const ex = setupInstance.exports;
  if (ex.wasm_is_shared_smp() !== 1) throw new Error('main: wasm_is_shared_smp != 1');
  if (ex.wasm_max_threads() < 4) throw new Error('main: wasm_max_threads < 4');
  const ctrlPtr = ex.wasm_smp_ctrl_ptr() >>> 0;
  if (!ctrlPtr) throw new Error('main: missing wasm_smp_ctrl_ptr');
  const ctrl = new Int32Array(memory.buffer, ctrlPtr, 10);

  ex.wasm_init_t(0);
  const nnuePtr = ex.wasm_nnue_buf_ptr();
  new Uint8Array(memory.buffer, nnuePtr, nnueBytes.length).set(nnueBytes);
  const rc = ex.wasm_load_nnue(nnueBytes.length);
  if (rc !== 0) throw new Error(`wasm_load_nnue failed: ${rc}`);
  if (ex.wasm_is_nnue_loaded() !== 1) throw new Error('NNUE not loaded');

  const selfFile = fileURLToPath(import.meta.url);
  const helperCount = 3; // total 4T pool (1 leader + 3 persistent Futex helpers)
  const helperWorkers = [];
  const helperExits = [];
  const helperReady = [];

  for (let tid = 1; tid <= helperCount; tid++) {
    const w = new Worker(selfFile, { workerData: { role: 'helper', wasmModule, memory, tid } });
    helperWorkers.push(w);
    helperReady.push(
      new Promise((resolve, reject) => {
        const onMsg = (m) => {
          if (m && m.ready) {
            w.off('message', onMsg);
            resolve();
          }
        };
        w.on('message', onMsg);
        w.once('error', reject);
      }),
    );
    helperExits.push(
      new Promise((resolve, reject) => {
        w.once('exit', (code) => {
          if (code !== 0) reject(new Error(`helper ${tid} exited with code ${code}`));
          else resolve();
        });
      }),
    );
  }
  await Promise.all(helperReady);

  // Spin briefly until all 3 helpers register HELPER_ONLINE inside wasm_helper_loop
  const waitStart = performance.now();
  while (ex.wasm_smp_registered_helpers() < helperCount) {
    if (performance.now() - waitStart > 5000) {
      throw new Error(`Timed out waiting for helpers: registered=${ex.wasm_smp_registered_helpers()}`);
    }
    await new Promise((r) => setTimeout(r, 5));
  }

  const fen = 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1';
  const leaderRes = await new Promise((resolve, reject) => {
    const w = new Worker(selfFile, {
      workerData: { role: 'leader', wasmModule, memory, tid: 0, depth, helperThreads: helperCount, fen },
    });
    w.once('message', resolve);
    w.once('error', reject);
    w.once('exit', (code) => {
      if (code !== 0) reject(new Error(`leader exited with code ${code}`));
    });
  });

  // Clean Futex shutdown of all parked helpers
  Atomics.store(ctrl, 5, 1); // shutdown = 1
  Atomics.store(ctrl, 3, 1); // helper_stop = 1
  Atomics.store(ctrl, 1, 1); // external_stop = 1
  Atomics.add(ctrl, 0, 1);   // bump cmd_seq
  Atomics.notify(ctrl, 0);
  await Promise.all(helperExits);

  const { r1, r2, r4, stressNodes, registered } = leaderRes;
  if (registered !== helperCount) throw new Error(`Expected ${helperCount} helpers, got ${registered}`);
  const s2 = (r2.nps / Math.max(1, r1.nps)).toFixed(2);
  const s4 = r4 ? (r4.nps / Math.max(1, r1.nps)).toFixed(2) : 'n/a';
  console.log(
    `PASS [wasm-futex-smp 64MiB TT | ${registered + 1}T pool]: ` +
      `1T=${(r1.nps / 1e6).toFixed(2)}M/s (d=${r1.depth}, ${r1.totalNodes}n) | ` +
      `2T=${(r2.nps / 1e6).toFixed(2)}M/s (${s2}x, ${r2.totalNodes}n, liveInfoNodes=${r2.lastInfoNodes}) | ` +
      (r4 ? `4T=${(r4.nps / 1e6).toFixed(2)}M/s (${s4}x, ${r4.totalNodes}n, liveInfoNodes=${r4.lastInfoNodes}) | ` : '') +
      `10x-stress=${stressNodes}n (0 barrier leaks, clean futex exit)`,
  );
}
