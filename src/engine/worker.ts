/**
 * Web worker entry: owns the searching Position and answers requests from
 * the UI. One search at a time; results carry the request `id` so the UI can
 * discard stale ones after takebacks or resets.
 *
 * v3 searches run on the Rust WASM engine (SIMD128 when available, scalar
 * fallback). v1/v2 and any environment without WASM use the TypeScript engine.
 * The TypeScript Engine remains the source of truth for FEN/legal moves/game
 * state, while the Rust board is synced lazily from baseFen + played UCI moves.
 */

import { Engine } from './engine';
import { moveToUci } from './types';
import type { SearchInfo, SearchLimits, SearchResult } from './search';
import { evalNnueWhitePov, loadNnueWeights } from './nnue';
import { setEvalOverride, clearEvalCaches } from './evalV3';
import { RustWasmEngine } from './rustWasm';
import type { EngineBackend } from './rustWasm';

const engine = new Engine();
const ctx = self as unknown as Worker;
const BASE_URL = import.meta.env.BASE_URL;

let rust: RustWasmEngine | null = null;
let backend: EngineBackend = 'typescript';
let baseFen = engine.fen();
let historyUcis: string[] = [];

export interface WorkerRequest {
  type: 'reset' | 'move' | 'undo' | 'search' | 'setThread';
  id?: number;
  fen?: string;
  uci?: string;
  plies?: number;
  depth?: number;
  movetime?: number;
  variant?: 'v1' | 'v2' | 'v3';
  multiPv?: number;
  intent?: 'move' | 'eval';
  threadId?: number;
}

let workerThreadId = 0;

async function initRuntime(): Promise<void> {
  try {
    rust = await RustWasmEngine.load(BASE_URL);
    rust?.setThreadId(workerThreadId);
  } catch (err) {
    console.warn(
      '[chess0 worker] Rust WASM load failed:',
      err instanceof Error ? err.message : err,
    );
  }
  backend = rust ? rust.backend : 'typescript';

  let nnueActive = false;
  try {
    const res = await fetch(`${BASE_URL}nnue-v1.bin`, {
      signal: AbortSignal.timeout(8000), // never let a hung fetch stall evals
    });
    if (!res.ok) throw new Error(`http ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    loadNnueWeights(bytes);
    setEvalOverride(evalNnueWhitePov);
    clearEvalCaches();
    if (rust) {
      if (!rust.loadNnue(bytes)) {
        throw new Error('Rust WASM rejected NNUE weights');
      }
    }
    nnueActive = true;
  } catch (err) {
    console.warn(
      '[chess0 worker] NNUE unavailable, using hand eval:',
      err instanceof Error ? err.message : err,
    );
  }

  ctx.postMessage({ type: 'nnue', active: nnueActive, backend });
}

function postBestMove(
  msg: WorkerRequest,
  result: SearchResult,
): void {
  ctx.postMessage({
    type: 'bestmove',
    id: msg.id,
    intent: msg.intent,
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

async function handleMessage(msg: WorkerRequest): Promise<void> {
  try {
    switch (msg.type) {
      case 'setThread': {
        workerThreadId = Math.max(0, Math.floor(msg.threadId ?? 0));
        rust?.setThreadId(workerThreadId);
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
          ctx.postMessage({ type: 'error', message: `illegal move: ${msg.uci}` });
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
        await runtimePromise;
        const limits: SearchLimits = {};
        if (msg.depth !== undefined) limits.depth = msg.depth;
        if (msg.movetime !== undefined) limits.movetime = msg.movetime;
        if (msg.variant !== undefined) limits.variant = msg.variant;
        if (msg.multiPv !== undefined) limits.multiPv = msg.multiPv;

        const onInfo = (info: SearchInfo) => {
          ctx.postMessage({ type: 'info', id: msg.id, intent: msg.intent, ...info });
        };

        let result: SearchResult;
        if (msg.variant === 'v3' && rust) {
          try {
            rust.sync(baseFen, historyUcis);
            const rustEngine = rust;
            result = rustEngine.search(engine.pos, limits, onInfo);
          } catch (err) {
            console.warn(
              '[chess0 worker] Rust WASM search failed, falling back to TypeScript:',
              err instanceof Error ? err.message : err,
            );
            result = engine.search(limits, onInfo);
          }
        } else {
          result = engine.search(limits, onInfo);
        }
        postBestMove(msg, result);
        break;
      }
    }
  } catch (err) {
    ctx.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

const runtimePromise = initRuntime();

let chain = Promise.resolve();
ctx.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const msg = e.data;
  chain = chain
    .then(() => handleMessage(msg))
    .catch((err) => {
      ctx.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      });
    });
};

ctx.postMessage({ type: 'ready', fen: engine.fen() });
