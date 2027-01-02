import { Worker, isMainThread, workerData, parentPort } from 'node:worker_threads';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const INITIAL_PAGES = 2816;
const MAX_PAGES = 4096;
const SMP_CTRL_WORDS = 16 + 8 * 16; // 144 i32 words
const RELAXED_SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x00,
  0x0a, 0x40, 0x01, 0x3e, 0x00,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x92, 0x02,
  0x1a, 0x41, 0x01, 0x0b,
]);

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
    const ctrl = new Int32Array(memory.buffer, ctrlPtr, SMP_CTRL_WORDS);
    const fenBytes = new TextEncoder().encode(fen);
    const ioPtr = ex.wasm_io_buf_ptr_t(0);
    new Uint8Array(memory.buffer, ioPtr, fenBytes.length).set(fenBytes);
    if (ex.wasm_set_fen_t(0, fenBytes.length) !== 0) throw new Error('leader wasm_set_fen_t failed');

    const runBench = (hThreads, d, gen) => {
      infoLog.length = 0;
      Atomics.store(ctrl, 1, gen); // external_gen
      Atomics.store(ctrl, 0, 0);   // external_stop
      const t0 = performance.now();
      const totalNodes = Number(ex.wasm_search_smp(d, 0, 1, hThreads, gen));
      const dt = Math.max(1, performance.now() - t0);
      const activeRem = Atomics.load(ctrl, 3); // active_helpers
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

    let stressNodes = 0;
    for (let c = 0; c < 10; c++) {
      const gen = 10 + c;
      Atomics.store(ctrl, 1, gen);
      Atomics.store(ctrl, 0, 0);
      const n = Number(ex.wasm_search_smp(Math.max(4, depth - 3), 0, 1, Math.min(3, helperThreads), gen));
      const rem = Atomics.load(ctrl, 3);
      if (rem !== 0) throw new Error(`Stress cycle ${c}: active_helpers=${rem}`);
      if (n <= 0) throw new Error(`Stress cycle ${c}: 0 nodes`);
      stressNodes += n;
    }

    parentPort.postMessage({
      r1,
      r2,
      r4,
      stressNodes,
      registered: ex.wasm_smp_registered_helpers(),
      relaxed: typeof ex.wasm_has_relaxed_simd === 'function' ? ex.wasm_has_relaxed_simd() : 0,
    });
  }
} else {
  const smpPath = process.argv[2] || 'public/chess0-simd128-smp.wasm';
  const nnuePath = process.argv[3] || 'public/nnue-v1.bin';
  const depth = Number(process.argv[4] || '9');
  const nnueBytes = readFileSync(nnuePath);
  const fen = 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1';

  const relaxedSupported = WebAssembly.validate(RELAXED_SIMD_PROBE_BYTES);
  console.log(`V8_PROBE: relaxedSimd=${relaxedSupported}`);

  const benchSingle = async (label, wasmPath) => {
    const mod = await WebAssembly.compile(readFileSync(wasmPath));
    const inst = await WebAssembly.instantiate(mod, {
      env: { js_now_ms: () => performance.now(), js_should_stop: () => 0, js_on_info: () => {} },
    });
    const ex = inst.exports;
    ex.wasm_init();
    new Uint8Array(ex.memory.buffer, ex.wasm_nnue_buf_ptr(), nnueBytes.length).set(nnueBytes);
    if (ex.wasm_load_nnue(nnueBytes.length) !== 0) throw new Error(`${label}: load_nnue failed`);
    const evals = [0, 1, 2].map((id) => ex.wasm_eval_bench_pos(id));
    const fenBytes = new TextEncoder().encode(fen);
    new Uint8Array(ex.memory.buffer, ex.wasm_io_buf_ptr(), fenBytes.length).set(fenBytes);
    if (ex.wasm_set_fen(fenBytes.length) !== 0) throw new Error(`${label}: set_fen failed`);
    const t0 = performance.now();
    const nodes = Number(ex.wasm_search(depth, 0, 1));
    const dt = Math.max(1, performance.now() - t0);
    console.log(
      `BENCH [${label} 1T]: ${((nodes / (dt / 1000)) / 1e6).toFixed(2)}M/s ` +
        `(d=${ex.wasm_last_depth()}, ${nodes}n, ${dt.toFixed(0)}ms, evals=${JSON.stringify(evals)})`,
    );
    return { evals, nps: nodes / (dt / 1000) };
  };

  const benchSmp = async (label, wasmPath, expectedEvals) => {
    const wasmModule = await WebAssembly.compile(readFileSync(wasmPath));
    const memory = new WebAssembly.Memory({ initial: INITIAL_PAGES, maximum: MAX_PAGES, shared: true });
    const setupInstance = await WebAssembly.instantiate(wasmModule, {
      env: { memory, js_now_ms: () => performance.now(), js_should_stop: () => 0, js_on_info: () => {} },
    });
    const ex = setupInstance.exports;
    if (ex.wasm_is_shared_smp() !== 1) throw new Error(`${label}: wasm_is_shared_smp != 1`);
    if (ex.wasm_max_threads() < 4) throw new Error(`${label}: wasm_max_threads < 4`);
    const ctrlPtr = ex.wasm_smp_ctrl_ptr() >>> 0;
    if (!ctrlPtr) throw new Error(`${label}: missing wasm_smp_ctrl_ptr`);
    const ctrl = new Int32Array(memory.buffer, ctrlPtr, SMP_CTRL_WORDS);

    ex.wasm_init_t(0);
    new Uint8Array(memory.buffer, ex.wasm_nnue_buf_ptr(), nnueBytes.length).set(nnueBytes);
    const rc = ex.wasm_load_nnue(nnueBytes.length);
    if (rc !== 0) throw new Error(`${label}: wasm_load_nnue failed: ${rc}`);
    if (ex.wasm_is_nnue_loaded() !== 1) throw new Error(`${label}: NNUE not loaded`);
    const evals = [0, 1, 2].map((id) => ex.wasm_eval_bench_pos(id));
    if (expectedEvals && JSON.stringify(evals) !== JSON.stringify(expectedEvals)) {
      throw new Error(`${label}: 0-cp parity mismatch! got=${JSON.stringify(evals)} expected=${JSON.stringify(expectedEvals)}`);
    }

    const selfFile = fileURLToPath(import.meta.url);
    const helperCount = 3;
    const helperExits = [];
    const helperReady = [];

    for (let tid = 1; tid <= helperCount; tid++) {
      const w = new Worker(selfFile, { workerData: { role: 'helper', wasmModule, memory, tid } });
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
            if (code !== 0) reject(new Error(`${label}: helper ${tid} exited ${code}`));
            else resolve();
          });
        }),
      );
    }
    await Promise.all(helperReady);

    const waitStart = performance.now();
    while (ex.wasm_smp_registered_helpers() < helperCount) {
      if (performance.now() - waitStart > 5000) {
        throw new Error(`${label}: timed out waiting for helpers: registered=${ex.wasm_smp_registered_helpers()}`);
      }
      await new Promise((r) => setTimeout(r, 5));
    }

    const leaderRes = await new Promise((resolve, reject) => {
      const w = new Worker(selfFile, {
        workerData: { role: 'leader', wasmModule, memory, tid: 0, depth, helperThreads: helperCount, fen },
      });
      w.once('message', resolve);
      w.once('error', reject);
      w.once('exit', (code) => {
        if (code !== 0) reject(new Error(`${label}: leader exited ${code}`));
      });
    });

    Atomics.store(ctrl, 4, 1); // shutdown = 1
    Atomics.store(ctrl, 2, 1); // helper_stop = 1
    Atomics.store(ctrl, 0, 1); // external_stop = 1
    Atomics.notify(ctrl, 3);
    for (let t = 1; t < 8; t++) {
      const wOff = 16 + t * 16;
      Atomics.add(ctrl, wOff, 1);
      Atomics.notify(ctrl, wOff, 1);
    }
    await Promise.all(helperExits);

    const { r1, r2, r4, stressNodes, registered, relaxed } = leaderRes;
    if (registered !== helperCount) throw new Error(`${label}: expected ${helperCount} helpers, got ${registered}`);
    const s2 = (r2.nps / Math.max(1, r1.nps)).toFixed(2);
    const s4 = r4 ? (r4.nps / Math.max(1, r1.nps)).toFixed(2) : 'n/a';
    console.log(
      `PASS [${label} | relaxed=${relaxed} | ${registered + 1}T futex]: ` +
        `1T=${(r1.nps / 1e6).toFixed(2)}M/s (d=${r1.depth}, ${r1.totalNodes}n) | ` +
        `2T=${(r2.nps / 1e6).toFixed(2)}M/s (${s2}x, ${r2.totalNodes}n, liveInfo=${r2.lastInfoNodes}) | ` +
        (r4 ? `4T=${(r4.nps / 1e6).toFixed(2)}M/s (${s4}x, ${r4.totalNodes}n, liveInfo=${r4.lastInfoNodes}) | ` : '') +
        `10x-stress=${stressNodes}n (0 leaks, 0-cp=${JSON.stringify(evals)})`,
    );
    return evals;
  };

  let refEvals = null;
  if (existsSync('public/chess0-scalar.wasm')) {
    refEvals = (await benchSingle('wasm-scalar', 'public/chess0-scalar.wasm')).evals;
  }
  if (existsSync('public/chess0-simd128.wasm')) {
    const simdRes = await benchSingle('wasm-simd128', 'public/chess0-simd128.wasm');
    if (refEvals && JSON.stringify(simdRes.evals) !== JSON.stringify(refEvals)) {
      throw new Error(`SIMD128 parity mismatch vs Scalar!`);
    }
    refEvals = simdRes.evals;
  }
  refEvals = await benchSmp('wasm-simd128-smp', smpPath, refEvals);
  if (relaxedSupported && existsSync('public/chess0-relaxed-simd-smp.wasm')) {
    await benchSmp('wasm-relaxed-simd-smp', 'public/chess0-relaxed-simd-smp.wasm', refEvals);
  }
}
