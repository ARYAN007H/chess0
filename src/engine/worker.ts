/**
 * Web worker entry: owns the searching Position and answers requests from
 * the UI. Supports SharedArrayBuffer instant-abort (`stopFlag` [stop, gen])
 * so stale queued or running WASM searches exit in <1 ms, and guarantees
 * every `search` request ALWAYS posts either `bestmove` or `error` with `id`
 * so main-thread promises can never deadlock.
 */

import { Engine } from './engine';
import { moveToUci } from './types';
import type { SearchInfo, SearchLimits, SearchResult } from './search';
import { evalNnueWhitePov, loadNnueWeights } from './nnue';
import { setEvalOverride, clearEvalCaches } from './evalV3';
import { RustWasmEngine } from './rustWasm';
import type { EngineBackend } from './rustWasm';
import { loadCachedNnueBytes } from './cloudCache';

const engine = new Engine();
const ctx = self as unknown as Worker;
const BASE_URL = import.meta.env.BASE_URL;

let rust: RustWasmEngine | null = null;
let backend: EngineBackend = 'typescript';
let baseFen = engine.fen();
let historyUcis: string[] = [];
let workerThreadId = 0;
let stopFlag: Int32Array | null = null;

export interface WorkerRequest {
  type: 'reset' | 'move' | 'undo' | 'search' | 'setThread' | 'setStopBuffer';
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
}

function isStaleGen(gen?: number): boolean {
  if (!stopFlag || !gen) return false;
  return Atomics.load(stopFlag, 1) !== gen || Atomics.load(stopFlag, 0) !== 0;
}

async function initRuntime(): Promise<void> {
  try {
    rust = await RustWasmEngine.load(BASE_URL, stopFlag);
    rust?.setThreadId(workerThreadId);
    rust?.setStopFlag(stopFlag);
  } catch (err) {
    console.warn('[chess0 worker] Rust WASM load failed:', err instanceof Error ? err.message : err);
  }
  backend = rust ? rust.backend : 'typescript';

  let nnueActive = false;
  try {
    const bytes = await loadCachedNnueBytes(`${BASE_URL}nnue-v1.bin`);
    if (rust) {
      if (!rust.loadNnue(bytes)) throw new Error('Rust WASM rejected NNUE weights');
      nnueActive = true;
    }
    try {
      loadNnueWeights(bytes);
      setEvalOverride(evalNnueWhitePov);
      clearEvalCaches();
      nnueActive = true;
    } catch {
      // C0NNUE04 nets are Rust-WASM native; JS fallback keeps hand eval if WASM unavailable.
    }
  } catch (err) {
    console.warn('[chess0 worker] NNUE unavailable, using hand eval:', err instanceof Error ? err.message : err);
  }

  ctx.postMessage({ type: 'nnue', active: nnueActive, backend });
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
            result = rust.search(engine.pos, limits, onInfo, msg.gen ?? 0);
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
