/**
 * Web worker entry: owns the searching Position and answers requests from
 * the UI. Supports:
 * - True Shared-Memory WASM Lazy SMP (`chess0-simd128-smp.wasm` with a single
 *   shared 64 MiB lock-free AtomicU64 TT + single-copy NNUE across 1..8 workers)
 * - Progressive 10M NNUE boot (instant cached 10M on repeat visits; instant 201 KB
 *   v1 boot + background 10M upgrade on first visit, applied race-free while idle)
 * - SharedArrayBuffer instant-abort (`stopFlag` [stop, gen]) so stale searches
 *   exit in <1 ms and main-thread promises never deadlock.
 */

import { Engine } from './engine';
import { moveToUci } from './types';
import type { SearchInfo, SearchLimits, SearchResult } from './search';
import { evalNnueWhitePov, loadNnueWeights } from './nnue';
import { setEvalOverride, clearEvalCaches } from './evalV3';
import { RustWasmEngine } from './rustWasm';
import type { EngineBackend } from './rustWasm';
import { getCachedNnueBytesOnly, loadCachedNnueBytes } from './cloudCache';

const engine = new Engine();
const ctx = self as unknown as Worker;
const BASE_URL = import.meta.env.BASE_URL;
const NNUE_10M_URL = `${BASE_URL}nnue-v4-10m.bin`;
const NNUE_V1_URL = `${BASE_URL}nnue-v1.bin`;

let rust: RustWasmEngine | null = null;
let backend: EngineBackend = 'typescript';
let baseFen = engine.fen();
let historyUcis: string[] = [];
let workerThreadId = 0;
let stopFlag: Int32Array | null = null;
let sharedMemory: WebAssembly.Memory | null = null;
let precompiledModule: WebAssembly.Module | null = null;
let precompiledBackend: EngineBackend | null = null;
let nnueTier: 'none' | 'v1' | '10m' = 'none';

export interface WorkerRequest {
  type: 'init' | 'reset' | 'move' | 'undo' | 'search' | 'setThread' | 'setStopBuffer' | 'apply10mNnue';
  id?: number;
  gen?: number;
  fen?: string;
  uci?: string;
  plies?: number;
  depth?: number;
  movetime?: number;
  variant?: 'v1' | 'v2' | 'v3';
  multiPv?: number;
  intent?: 'move' | 'eval';
  threadId?: number;
  buffer?: SharedArrayBuffer;
  sharedMemory?: WebAssembly.Memory | null;
  wasmModule?: WebAssembly.Module | null;
  wasmBackend?: EngineBackend | null;
  helperThreads?: number;
}

function isStaleGen(gen?: number): boolean {
  if (!stopFlag || !gen) return false;
  return Atomics.load(stopFlag, 1) !== gen || Atomics.load(stopFlag, 0) !== 0;
}

let initConfigResolve!: () => void;
const initConfigPromise = new Promise<void>((resolve) => {
  initConfigResolve = resolve;
});
let initConfigured = false;
// Fallback for standalone worker callers that don't send an explicit 'init' message.
setTimeout(() => {
  if (!initConfigured) {
    initConfigured = true;
    initConfigResolve();
  }
}, 300);

function loadBytesIntoEngine(bytes: Uint8Array, tier: 'v1' | '10m'): boolean {
  let active = false;
  if (rust) {
    if (!rust.loadNnue(bytes)) return false;
    active = true;
  }
  if (tier === 'v1') {
    try {
      loadNnueWeights(bytes);
      setEvalOverride(evalNnueWhitePov);
      clearEvalCaches();
      active = true;
    } catch {
      // Hand eval fallback if JS NNUE rejects.
    }
  }
  if (active) nnueTier = tier;
  return active;
}

async function prefetch10mInBackground(): Promise<void> {
  try {
    const bytes = await loadCachedNnueBytes(NNUE_10M_URL);
    if (bytes.byteLength > 1_000_000) {
      ctx.postMessage({ type: 'nnue10mReady', byteLength: bytes.byteLength });
    }
  } catch {
    // Optional on deployments that only ship nnue-v1.bin (e.g., GitHub Pages).
  }
}

function postNnueStatus(payload: {
  active: boolean;
  backend: EngineBackend;
  sharedSmp: boolean;
  futexSmp: boolean;
  smpCtrlPtr: number;
  tier: string;
  wasmModule?: WebAssembly.Module;
}): void {
  try {
    ctx.postMessage({ type: 'nnue', ...payload });
  } catch {
    const { wasmModule: _omit, ...withoutModule } = payload;
    ctx.postMessage({ type: 'nnue', ...withoutModule });
  }
}

async function initRuntime(): Promise<void> {
  await initConfigPromise;
  try {
    rust = await RustWasmEngine.load(BASE_URL, stopFlag, sharedMemory, workerThreadId, precompiledModule, precompiledBackend);
    rust?.setThreadId(workerThreadId);
    rust?.setStopFlag(stopFlag);
  } catch (err) {
    console.warn('[chess0 worker] Rust WASM load failed:', err instanceof Error ? err.message : err);
  }
  backend = rust ? rust.backend : 'typescript';

  let nnueActive = false;
  // In shared-memory SMP mode, Worker 0 owns the single shared NET instance in linear memory;
  // helpers 1..N-1 skip loading NNUE altogether once Worker 0 signals ready!
  if (rust?.isSharedSmp && workerThreadId > 0) {
    nnueActive = rust.isNnueLoaded();
    const futexSmp = rust.hasFutexSmp;
    postNnueStatus({
      active: nnueActive,
      backend,
      sharedSmp: true,
      futexSmp,
      smpCtrlPtr: rust.smpCtrlPtr,
      tier: nnueActive ? 'shared' : 'none',
    });
    if (futexSmp) {
      // Park inside pure-Rust memory.atomic.wait32 futex loop (zero postMessage per move!)
      setTimeout(() => {
        rust?.runHelperLoop();
      }, 0);
    }
    return;
  }

  try {
    const cached10m = await getCachedNnueBytesOnly(NNUE_10M_URL);
    if (cached10m && cached10m.byteLength > 1_000_000 && loadBytesIntoEngine(cached10m, '10m')) {
      nnueActive = true;
    } else {
      const v1Bytes = await loadCachedNnueBytes(NNUE_V1_URL);
      if (loadBytesIntoEngine(v1Bytes, 'v1')) {
        nnueActive = true;
      }
      if (workerThreadId === 0) {
        void prefetch10mInBackground();
      }
    }
  } catch (err) {
    console.warn('[chess0 worker] NNUE unavailable, using hand eval:', err instanceof Error ? err.message : err);
  }

  postNnueStatus({
    active: nnueActive,
    backend,
    sharedSmp: Boolean(rust?.isSharedSmp),
    futexSmp: Boolean(rust?.hasFutexSmp),
    smpCtrlPtr: rust?.smpCtrlPtr ?? 0,
    tier: nnueTier,
    wasmModule: rust?.isSharedSmp ? rust.compiledModule : undefined,
  });
}

function postBestMove(msg: WorkerRequest, result: SearchResult, cancelled = false): void {
  ctx.postMessage({
    type: 'bestmove',
    id: msg.id,
    intent: msg.intent,
    cancelled,
    uci: result.bestMoveUci,
    depth: result.depth,
    seldepth: result.seldepth,
    nodes: result.nodes,
    nps: result.nps,
    timeMs: result.timeMs,
    stm: result.stm,
    scoreCp: result.scoreCp,
    scoreMate: result.scoreMate,
    pvSan: result.pvSan,
    pvUci: result.pvUci,
    bookOpening: result.bookOpening,
    multiPv: result.multiPv,
  });
}

function postCancelled(msg: WorkerRequest): void {
  postBestMove(
    msg,
    {
      bestMove: 0,
      bestMoveUci: '',
      depth: 0,
      seldepth: 0,
      nodes: 0,
      timeMs: 0,
      nps: 0,
      stm: engine.stm,
      pvUci: [],
      pvSan: [],
      scoreCp: 0,
    },
    true,
  );
}

async function handleMessage(msg: WorkerRequest): Promise<void> {
  try {
    switch (msg.type) {
      case 'init': {
        if (typeof msg.threadId === 'number') {
          workerThreadId = Math.max(0, Math.floor(msg.threadId));
        }
        if (msg.buffer instanceof SharedArrayBuffer && msg.buffer.byteLength >= 8) {
          stopFlag = new Int32Array(msg.buffer);
        }
        if (msg.sharedMemory instanceof WebAssembly.Memory) {
          sharedMemory = msg.sharedMemory;
        }
        if (msg.wasmModule instanceof WebAssembly.Module) {
          precompiledModule = msg.wasmModule;
        }
        precompiledBackend = msg.wasmBackend ?? null;
        if (!initConfigured) {
          initConfigured = true;
          initConfigResolve();
        }
        await runtimePromise;
        break;
      }
      case 'apply10mNnue': {
        try {
          await runtimePromise;
          if (nnueTier !== '10m' && !(rust?.isSharedSmp && workerThreadId > 0)) {
            const cached10m = await getCachedNnueBytesOnly(NNUE_10M_URL);
            if (cached10m && cached10m.byteLength > 1_000_000 && loadBytesIntoEngine(cached10m, '10m')) {
              rust?.resetSearchState();
              ctx.postMessage({
                type: 'nnue',
                active: true,
                backend,
                sharedSmp: Boolean(rust?.isSharedSmp),
                tier: '10m',
              });
            }
          }
        } finally {
          ctx.postMessage({ type: 'nnue10mApplied' });
        }
        break;
      }
      case 'setThread': {
        workerThreadId = Math.max(0, Math.floor(msg.threadId ?? 0));
        rust?.setThreadId(workerThreadId);
        break;
      }
      case 'setStopBuffer': {
        if (msg.buffer instanceof SharedArrayBuffer && msg.buffer.byteLength >= 8) {
          stopFlag = new Int32Array(msg.buffer);
          rust?.setStopFlag(stopFlag);
        }
        break;
      }
      case 'reset': {
        engine.reset(msg.fen);
        baseFen = engine.fen();
        historyUcis = [];
        rust?.resetSearchState();
        ctx.postMessage({ type: 'ready', fen: engine.fen() });
        break;
      }
      case 'move': {
        const move = engine.applyUci(msg.uci!);
        if (move === null) {
          ctx.postMessage({ type: 'error', id: msg.id, message: `illegal move: ${msg.uci}` });
        } else {
          historyUcis.push(moveToUci(move));
          ctx.postMessage({ type: 'moved', uci: msg.uci, fen: engine.fen() });
        }
        break;
      }
      case 'undo': {
        const plies = msg.plies ?? 1;
        engine.undo(plies);
        historyUcis = historyUcis.slice(0, Math.max(0, historyUcis.length - plies));
        ctx.postMessage({ type: 'moved', fen: engine.fen() });
        break;
      }
      case 'search': {
        if (isStaleGen(msg.gen)) {
          postCancelled(msg);
          break;
        }
        await runtimePromise;
        if (isStaleGen(msg.gen)) {
          postCancelled(msg);
          break;
        }

        const limits: SearchLimits = {};
        if (msg.depth !== undefined) limits.depth = msg.depth;
        if (msg.movetime !== undefined) limits.movetime = msg.movetime;
        if (msg.variant !== undefined) limits.variant = msg.variant;
        if (msg.multiPv !== undefined) limits.multiPv = msg.multiPv;

        const onInfo = (info: SearchInfo) => {
          if (isStaleGen(msg.gen)) return;
          ctx.postMessage({ type: 'info', id: msg.id, intent: msg.intent, ...info });
        };

        let result: SearchResult;
        if (msg.variant === 'v3' && rust) {
          try {
            rust.sync(baseFen, historyUcis);
            result = rust.search(engine.pos, limits, onInfo, msg.gen ?? 0, msg.helperThreads ?? 0);
          } catch (err) {
            console.warn('[chess0 worker] Rust WASM search failed, falling back to TS:', err instanceof Error ? err.message : err);
            result = engine.search(limits, onInfo);
          }
        } else {
          result = engine.search(limits, onInfo);
        }
        postBestMove(msg, result, isStaleGen(msg.gen));
        break;
      }
    }
  } catch (err) {
    ctx.postMessage({ type: 'error', id: msg.id, message: err instanceof Error ? err.message : String(err) });
  }
}

const runtimePromise = initRuntime();

let chain = Promise.resolve();
ctx.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const msg = e.data;
  if (msg.type === 'setStopBuffer' && msg.buffer instanceof SharedArrayBuffer && msg.buffer.byteLength >= 8) {
    stopFlag = new Int32Array(msg.buffer);
    rust?.setStopFlag(stopFlag);
    return;
  }
  chain = chain
    .then(() => handleMessage(msg))
    .catch((err) => {
      ctx.postMessage({ type: 'error', id: msg.id, message: err instanceof Error ? err.message : String(err) });
    });
};

ctx.postMessage({ type: 'ready', fen: engine.fen() });
