/**
 * Browser wrapper around the Rust chess engine compiled to WebAssembly.
 *
 * The Rust module keeps its own persistent board and repetition hash history.
 * We mirror the TypeScript worker's position by syncing the base FEN plus the
 * played UCI move list before each search. Search output is streamed from the
 * module's `js_on_info` import and decoded into the same SearchInfo /
 * SearchResult / MultiPvLine shapes the TypeScript engine uses, so the rest of
 * the app does not care which backend is active.
 */

import { moveToUci } from './types';
import { clonePosition, makeMove } from './position';
import type { Position } from './position';
import { inCheckOf, legalMoves } from './movegen';
import { moveToSan } from './san';
import type { MultiPvLine, SearchInfo, SearchLimits, SearchResult } from './search';

export type EngineBackend =
  | 'rust-wasm-relaxed-simd-smp'
  | 'rust-wasm-simd-smp'
  | 'rust-wasm-simd'
  | 'rust-wasm-scalar'
  | 'typescript';

/**
 * Minimal valid wasm module containing a `v128.const` instruction. Validating
 * it detects real SIMD128 support (wasm-feature-detect style) without trying
 * to compile or instantiate the full engine first.
 */
export const SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  // type section: () -> i32
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
  // function section: one function of type 0
  0x03, 0x02, 0x01, 0x00,
  // export section: "f" -> func 0
  0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x00,
  // code section: v128.const followed by drop, return i32.const 1
  0x0a, 0x19, 0x01, 0x17, 0x00, 0xfd, 0x0c,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x1a, 0x41, 0x01, 0x0b,
]);

export function supportsWasmSimd128(): boolean {
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') {
    return false;
  }
  try {
    return WebAssembly.validate(SIMD_PROBE_BYTES);
  } catch {
    return false;
  }
}

/**
 * Minimal valid wasm module containing `i32x4.relaxed_dot_i8x16_i7x16_add_s`
 * (opcode `0xfd 0x93 0x02`) to detect real WASM Relaxed SIMD hardware support.
 */
export const RELAXED_SIMD_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
  0x03, 0x02, 0x01, 0x00,
  0x07, 0x05, 0x01, 0x01, 0x66, 0x00, 0x00,
  0x0a, 0x40, 0x01, 0x3e, 0x00,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x93, 0x02,
  0x1a, 0x41, 0x01, 0x0b,
]);

export function supportsWasmRelaxedSimd(): boolean {
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.validate !== 'function') {
    return false;
  }
  try {
    return WebAssembly.validate(RELAXED_SIMD_PROBE_BYTES);
  } catch {
    return false;
  }
}

const MAX_IO_BYTES = 4096;
const MAX_NNUE_BYTES = 26 * 1024 * 1024;
const MAX_PV_PLY = 96;
export const WASM_SMP_INITIAL_PAGES = 2816; // 176 MiB shared linear memory
export const WASM_SMP_MAX_PAGES = 4096;     // 256 MiB max
// Rust search.rs uses MATE = 29000 and MATE_BOUND = 28000.
const RUST_MATE = 29000;
const RUST_MATE_BOUND = 28000;
const PROMO_CHARS = ['n', 'b', 'r', 'q'] as const;

interface WasmExports {
  memory?: WebAssembly.Memory;
  __stack_pointer?: WebAssembly.Global;
  wasm_is_shared_smp?: () => number;
  wasm_has_relaxed_simd?: () => number;
  wasm_max_threads?: () => number;
  wasm_worker_stack_top?: (tid: number) => number;
  wasm_smp_ctrl_ptr?: () => number;
  wasm_smp_registered_helpers?: () => number;
  wasm_smp_total_nodes?: () => bigint | number;
  wasm_helper_loop?: (tid: number) => void;
  wasm_search_smp?: (
    maxDepth: number,
    movetimeMs: number,
    multiPv: number,
    helperThreads: number,
    expectedGen: number,
  ) => bigint | number;
  wasm_init_t?: (tid: number) => void;
  wasm_reset_engine_t?: (tid: number) => void;
  wasm_io_buf_ptr_t?: (tid: number) => number;
  wasm_set_fen_t?: (tid: number, len: number) => number;
  wasm_apply_uci_t?: (tid: number, len: number) => number;
  wasm_search_t?: (tid: number, maxDepth: number, movetimeMs: number, multiPv: number) => bigint | number;
  wasm_pv_ptr_t?: (tid: number) => number;
  wasm_multipv_count_t?: (tid: number) => number;
  wasm_multipv_score_t?: (tid: number, idx: number) => number;
  wasm_multipv_pv_len_t?: (tid: number, idx: number) => number;
  wasm_multipv_pv_ptr_t?: (tid: number, idx: number) => number;
  wasm_last_depth_t?: (tid: number) => number;
  wasm_last_seldepth_t?: (tid: number) => number;
  wasm_last_time_ms_t?: (tid: number) => number;
  wasm_last_score_t?: (tid: number) => number;
  wasm_last_move_t?: (tid: number) => number;
  wasm_init: () => void;
  wasm_set_thread_id: (tid: number) => void;
  wasm_reset_engine: () => void;
  wasm_nnue_buf_ptr: () => number;
  wasm_io_buf_ptr: () => number;
  wasm_load_nnue: (len: number) => number;
  wasm_clear_nnue: () => void;
  wasm_is_nnue_loaded: () => number;
  wasm_set_fen: (len: number) => number;
  wasm_apply_uci: (len: number) => number;
  wasm_search: (maxDepth: number, movetimeMs: number, multiPv: number) => bigint | number;
  wasm_pv_ptr: () => number;
  wasm_multipv_count: () => number;
  wasm_multipv_score: (idx: number) => number;
  wasm_multipv_pv_len: (idx: number) => number;
  wasm_multipv_pv_ptr: (idx: number) => number;
  wasm_last_depth: () => number;
  wasm_last_seldepth: () => number;
  wasm_last_time_ms: () => number;
  wasm_last_score: () => number;
  wasm_last_move: () => number;
}

function squareName64(sq: number): string {
  return 'abcdefgh'[sq & 7] + String(1 + (sq >> 3));
}

/** Decode Rust's 16-bit Move (from:6, to:6, flags:4) into UCI coordinates. */
function moveBitsToUci(bits: number): string {
  const from = bits & 0x3f;
  const to = (bits >> 6) & 0x3f;
  let uci = squareName64(from) + squareName64(to);
  if ((bits & (8 << 12)) !== 0) {
    uci += PROMO_CHARS[(bits >> 12) & 3];
  }
  return uci;
}

function decodeScore(score: number): { scoreCp?: number; scoreMate?: number } {
  if (score > RUST_MATE_BOUND) {
    return { scoreMate: Math.max(1, Math.ceil((RUST_MATE - score) / 2)) };
  }
  if (score < -RUST_MATE_BOUND) {
    const plies = RUST_MATE + score;
    return { scoreMate: plies <= 0 ? 0 : -Math.ceil(plies / 2) };
  }
  return { scoreCp: score };
}

function combineNodes(lo: number, hi: number): number {
  return (hi >>> 0) * 0x1_0000_0000 + (lo >>> 0);
}

function findLegalMoveByUci(pos: Position, uci: string): number {
  const moves = legalMoves(pos);
  for (let i = 0; i < moves.length; i++) {
    if (moveToUci(moves[i]) === uci) return moves[i];
  }
  return 0;
}

function formatPv(
  root: Position,
  pvUci: string[],
): { pvUci: string[]; pvSan: string[]; rootMove: number } {
  const work = clonePosition(root);
  const outUci: string[] = [];
  const outSan: string[] = [];
  let rootMove = 0;
  for (const uci of pvUci) {
    const move = findLegalMoveByUci(work, uci);
    if (move === 0) break;
    if (outSan.length === 0) rootMove = move;
    outSan.push(moveToSan(work, move));
    outUci.push(uci);
    makeMove(work, move);
  }
  return { pvUci: outUci, pvSan: outSan, rootMove };
}

function makeMultiPvLine(
  rank: number,
  rawScore: number,
  root: Position,
  pvUci: string[],
): MultiPvLine | null {
  if (pvUci.length === 0) return null;
  const formatted = formatPv(root, pvUci);
  if (formatted.pvUci.length === 0) return null;
  const line: MultiPvLine = {
    rank,
    move: formatted.rootMove,
    uci: formatted.pvUci[0],
    san: formatted.pvSan[0] ?? '',
    pvUci: formatted.pvUci,
    pvSan: formatted.pvSan,
    selected: rank === 1,
    ...decodeScore(rawScore),
  };
  return line;
}

async function compileWasmStreamingOrFallback(url: string): Promise<WebAssembly.Module> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`http ${res.status}`);
  if (typeof WebAssembly.compileStreaming === 'function') {
    try {
      return await WebAssembly.compileStreaming(res.clone());
    } catch {
      // Fall through when server omits application/wasm MIME header
    }
  }
  const bytes = await res.arrayBuffer();
  return WebAssembly.compile(bytes);
}

export class RustWasmEngine {
  private readonly ex: WasmExports;
  private readonly mem: WebAssembly.Memory;
  readonly isSharedSmp: boolean;
  private tid = 0;
  readonly backend: EngineBackend;
  readonly compiledModule: WebAssembly.Module;
  readonly smpCtrlPtr: number;
  readonly hasFutexSmp: boolean;
  private readonly encoder = new TextEncoder();
  private activeRoot: Position | null = null;
  private activeOnInfo: ((info: SearchInfo) => void) | null = null;
  private streamLines: MultiPvLine[] = [];
  private lastSyncKey: string | null = null;
  private stopFlag: Int32Array | null = null;
  private activeGen = 0;

  private constructor(
    ex: WasmExports,
    mem: WebAssembly.Memory,
    backend: EngineBackend,
    tid: number,
    isSharedSmp: boolean,
    compiledModule: WebAssembly.Module,
    smpCtrlPtr: number,
    hasFutexSmp: boolean,
  ) {
    this.ex = ex;
    this.mem = mem;
    this.backend = backend;
    this.tid = tid;
    this.isSharedSmp = isSharedSmp;
    this.compiledModule = compiledModule;
    this.smpCtrlPtr = smpCtrlPtr;
    this.hasFutexSmp = hasFutexSmp;
  }

  static async load(
    baseUrl = '/',
    stopFlag: Int32Array | null = null,
    sharedMemory: WebAssembly.Memory | null = null,
    threadId = 0,
    precompiledModule: WebAssembly.Module | null = null,
    precompiledBackend: EngineBackend | null = null,
  ): Promise<RustWasmEngine | null> {
    const prefix = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    const candidates: Array<{
      file: string;
      backend: EngineBackend;
      shared: boolean;
      module?: WebAssembly.Module;
    }> = [];
    if (threadId > 0 && sharedMemory) {
      if (precompiledModule && supportsWasmSimd128()) {
        candidates.push({
          file: `${precompiledBackend ?? 'chess0-simd128-smp.wasm'} (precompiled)`,
          backend: precompiledBackend ?? 'rust-wasm-simd-smp',
          shared: true,
          module: precompiledModule,
        });
      } else if (precompiledBackend === 'rust-wasm-relaxed-simd-smp' && supportsWasmRelaxedSimd()) {
        candidates.push({
          file: 'chess0-relaxed-simd-smp.wasm',
          backend: 'rust-wasm-relaxed-simd-smp',
          shared: true,
        });
      } else if (precompiledBackend === 'rust-wasm-simd-smp' && supportsWasmSimd128()) {
        candidates.push({
          file: 'chess0-simd128-smp.wasm',
          backend: 'rust-wasm-simd-smp',
          shared: true,
        });
      } else {
        return null;
      }
    } else {
      if (precompiledModule && sharedMemory && supportsWasmSimd128()) {
        candidates.push({
          file: `${precompiledBackend ?? 'chess0-simd128-smp.wasm'} (precompiled)`,
          backend: precompiledBackend ?? 'rust-wasm-simd-smp',
          shared: true,
          module: precompiledModule,
        });
      }
      if (sharedMemory && supportsWasmRelaxedSimd()) {
        candidates.push({
          file: 'chess0-relaxed-simd-smp.wasm',
          backend: 'rust-wasm-relaxed-simd-smp',
          shared: true,
        });
      }
      if (sharedMemory && supportsWasmSimd128()) {
        candidates.push({ file: 'chess0-simd128-smp.wasm', backend: 'rust-wasm-simd-smp', shared: true });
      }
      if (supportsWasmSimd128()) {
        candidates.push({ file: 'chess0-simd128.wasm', backend: 'rust-wasm-simd', shared: false });
      }
      candidates.push({ file: 'chess0-scalar.wasm', backend: 'rust-wasm-scalar', shared: false });
    }

    let lastErr: unknown = null;
    for (const candidate of candidates) {
      try {
        const mod = candidate.module ?? (await compileWasmStreamingOrFallback(`${prefix}${candidate.file}`));
        let ref: RustWasmEngine | null = null;
        const imports = {
          env: {
            js_now_ms: () => performance.now(),
            js_should_stop: () => (ref ? ref.shouldStopNow() : 0),
            js_on_info: (
              depth: number,
              seldepth: number,
              score: number,
              nodesLo: number,
              nodesHi: number,
              timeMs: number,
              pvLen: number,
              rank: number,
            ) => {
              ref?.handleInfo(
                depth,
                seldepth,
                score,
                nodesLo,
                nodesHi,
                timeMs,
                pvLen,
                rank,
              );
            },
            ...(candidate.shared && sharedMemory ? { memory: sharedMemory } : {}),
          },
        };
        const instance = await WebAssembly.instantiate(mod, imports);
        const ex = instance.exports as unknown as WasmExports;
        const mem = candidate.shared && sharedMemory ? sharedMemory : ex.memory;
        if (!mem) throw new Error('missing wasm memory');
        const isShared = candidate.shared && (ex.wasm_is_shared_smp?.() ?? 0) !== 0;
        if (isShared && threadId > 0) {
          if (!ex.__stack_pointer || typeof ex.wasm_worker_stack_top !== 'function') {
            throw new Error('SMP module missing __stack_pointer or wasm_worker_stack_top');
          }
          ex.__stack_pointer.value = ex.wasm_worker_stack_top(threadId >>> 0);
        }
        const smpCtrlPtr =
          isShared && typeof ex.wasm_smp_ctrl_ptr === 'function' ? ex.wasm_smp_ctrl_ptr() >>> 0 : 0;
        const hasFutexSmp =
          isShared &&
          smpCtrlPtr > 0 &&
          typeof ex.wasm_helper_loop === 'function' &&
          typeof ex.wasm_search_smp === 'function';
        ref = new RustWasmEngine(
          ex,
          mem,
          candidate.backend,
          threadId >>> 0,
          isShared,
          mod,
          smpCtrlPtr,
          hasFutexSmp,
        );
        ref.stopFlag = stopFlag;
        if (typeof ex.wasm_init_t === 'function') {
          ex.wasm_init_t(ref.tid);
        } else {
          ex.wasm_init();
          if (typeof ex.wasm_set_thread_id === 'function') {
            ex.wasm_set_thread_id(ref.tid);
          }
        }
        return ref;
      } catch (err) {
        lastErr = err;
        console.warn(
          `[chess0] Rust WASM ${candidate.file} unavailable:`,
          err instanceof Error ? err.message : err,
        );
      }
    }
    console.warn(
      '[chess0] Rust WASM unavailable — falling back to TypeScript engine:',
      lastErr instanceof Error ? lastErr.message : lastErr,
    );
    return null;
  }

  private writeIo(text: string): number {
    const bytes = this.encoder.encode(text);
    if (bytes.length === 0 || bytes.length > MAX_IO_BYTES) {
      throw new Error(`Rust WASM I/O payload out of range: ${bytes.length}`);
    }
    const ptr = this.ex.wasm_io_buf_ptr_t ? this.ex.wasm_io_buf_ptr_t(this.tid) : this.ex.wasm_io_buf_ptr();
    new Uint8Array(this.mem.buffer, ptr, bytes.length).set(bytes);
    return bytes.length;
  }

  loadNnue(bytes: Uint8Array): boolean {
    if (bytes.length === 0 || bytes.length > MAX_NNUE_BYTES) return false;
    const ptr = this.ex.wasm_nnue_buf_ptr();
    new Uint8Array(this.mem.buffer, ptr, bytes.length).set(bytes);
    return this.ex.wasm_load_nnue(bytes.length) === 0;
  }

  clearNnue(): void {
    this.ex.wasm_clear_nnue();
  }

  isNnueLoaded(): boolean {
    return this.ex.wasm_is_nnue_loaded() !== 0;
  }

  resetSearchState(): void {
    if (this.ex.wasm_reset_engine_t) this.ex.wasm_reset_engine_t(this.tid); else this.ex.wasm_reset_engine();
  }

  setThreadId(tid: number): void {
    this.tid = tid >>> 0; if (!this.isSharedSmp && typeof this.ex.wasm_set_thread_id === 'function') this.ex.wasm_set_thread_id(this.tid);
  }

  setStopFlag(flag: Int32Array | null): void {
    this.stopFlag = flag;
  }

  runHelperLoop(): void {
    if (this.hasFutexSmp && this.tid > 0) {
      this.ex.wasm_helper_loop?.(this.tid);
    }
  }

  registeredHelpers(): number {
    return this.ex.wasm_smp_registered_helpers ? this.ex.wasm_smp_registered_helpers() >>> 0 : 0;
  }

  private shouldStopNow(): number {
    const f = this.stopFlag;
    if (!f) return 0;
    if (Atomics.load(f, 0) !== 0) return 1;
    if (this.activeGen > 0 && Atomics.load(f, 1) !== this.activeGen) return 1;
    return 0;
  }

  setFen(fen: string): boolean {
    const len = this.writeIo(fen);
    const ok = (this.ex.wasm_set_fen_t ? this.ex.wasm_set_fen_t(this.tid, len) : this.ex.wasm_set_fen(len)) === 0;
    this.lastSyncKey = null;
    return ok;
  }

  applyUci(uci: string): boolean {
    const len = this.writeIo(uci);
    const ok = (this.ex.wasm_apply_uci_t ? this.ex.wasm_apply_uci_t(this.tid, len) : this.ex.wasm_apply_uci(len)) === 1;
    if (ok) this.lastSyncKey = null;
    return ok;
  }

  /**
   * Mirror the worker's game state into the persistent Rust board. Replaying
   * the full move list from baseFen preserves repetition history across moves.
   */
  sync(baseFen: string, historyUcis: string[]): void {
    const key = `${baseFen}\u0000${historyUcis.join(' ')}`;
    if (key === this.lastSyncKey) return;
    if (!this.setFen(baseFen)) {
      throw new Error('Rust WASM rejected base FEN');
    }
    for (const uci of historyUcis) {
      if (!this.applyUci(uci)) {
        throw new Error(`Rust WASM rejected history move: ${uci}`);
      }
    }
    this.lastSyncKey = key;
  }

  private readPvUci(ptr: number, len: number): string[] {
    const n = Math.max(0, Math.min(len, MAX_PV_PLY));
    if (n === 0 || ptr === 0) return [];
    const dv = new DataView(this.mem.buffer);
    const out: string[] = [];
    for (let i = 0; i < n; i++) {
      const bits = dv.getUint16(ptr + i * 2, true);
      if (bits === 0) break;
      out.push(moveBitsToUci(bits));
    }
    return out;
  }

  private handleInfo(
    depth: number,
    seldepth: number,
    score: number,
    nodesLo: number,
    nodesHi: number,
    timeMsRaw: number,
    pvLen: number,
    rank: number,
  ): void {
    const cb = this.activeOnInfo;
    const root = this.activeRoot;
    if (!cb || !root) return;
    const pvPtr = this.ex.wasm_pv_ptr_t ? this.ex.wasm_pv_ptr_t(this.tid) : this.ex.wasm_pv_ptr();
    const pvUci = this.readPvUci(pvPtr, pvLen);
    const line = makeMultiPvLine(rank + 1, score, root, pvUci);
    if (!line) return;

    if (rank === 0) {
      this.streamLines = [line];
    } else {
      const next = this.streamLines.filter((l) => l.rank !== line.rank);
      next.push(line);
      next.sort((a, b) => a.rank - b.rank);
      this.streamLines = next;
    }
    const lines = this.streamLines;
    const primary = lines[0];
    if (!primary) return;
    const nodes = combineNodes(nodesLo, nodesHi);
    const timeMs = Math.max(1, timeMsRaw >>> 0);
    const info: SearchInfo = {
      depth,
      seldepth,
      nodes,
      timeMs,
      nps: Math.round(nodes / (timeMs / 1000)),
      stm: root.stm,
      pvUci: primary.pvUci,
      pvSan: primary.pvSan,
      ...(primary.scoreMate !== undefined
        ? { scoreMate: primary.scoreMate }
        : { scoreCp: primary.scoreCp ?? 0 }),
      multiPv: lines.map((l) => ({ ...l })),
    };
    cb(info);
  }

  /**
   * Synchronous search (call after `sync`). Mirrors the TypeScript engine's
   * SearchResult shape, including SAN-converted Multi-PV lines.
   */
  search(
    rootPos: Position,
    limits: SearchLimits,
    onInfo?: (info: SearchInfo) => void,
    gen = 0,
    helperThreads = 0,
  ): SearchResult {
    const root = clonePosition(rootPos);
    if (legalMoves(root).length === 0) {
      const mated = inCheckOf(root, root.stm);
      return {
        bestMove: 0,
        bestMoveUci: '',
        depth: 0,
        seldepth: 0,
        nodes: 0,
        timeMs: 0,
        nps: 0,
        stm: root.stm,
        pvUci: [],
        pvSan: [],
        ...(mated ? { scoreMate: 0 } : { scoreCp: 0 }),
      };
    }

    const maxDepth =
      limits.depth !== undefined
        ? Math.max(1, Math.min(Math.floor(limits.depth), 120))
        : 0;
    const movetime =
      limits.movetime !== undefined ? Math.max(0, Math.floor(limits.movetime)) : 0;
    const multiPv = Math.max(1, Math.min(Math.floor(limits.multiPv ?? 3), 4));

    this.activeRoot = root;
    this.activeOnInfo = onInfo ?? null;
    this.streamLines = [];

    let rawNodes: bigint | number = 0;
    this.activeGen = gen;
    try {
      if (this.hasFutexSmp && this.tid === 0 && this.ex.wasm_search_smp) {
        rawNodes = this.ex.wasm_search_smp(
          maxDepth,
          movetime >>> 0,
          multiPv,
          helperThreads >>> 0,
          gen >>> 0,
        );
      } else {
        rawNodes = this.ex.wasm_search_t
          ? this.ex.wasm_search_t(this.tid, maxDepth, movetime >>> 0, multiPv)
          : this.ex.wasm_search(maxDepth, movetime >>> 0, multiPv);
      }
    } finally {
      this.activeOnInfo = null;
      this.activeGen = 0;
    }
    const nodes = typeof rawNodes === 'bigint' ? Number(rawNodes) : rawNodes;

    const depth = this.ex.wasm_last_depth_t ? this.ex.wasm_last_depth_t(this.tid) : this.ex.wasm_last_depth();
    const seldepth = this.ex.wasm_last_seldepth_t ? this.ex.wasm_last_seldepth_t(this.tid) : this.ex.wasm_last_seldepth();
    const timeMs = Math.max(1, (this.ex.wasm_last_time_ms_t ? this.ex.wasm_last_time_ms_t(this.tid) : this.ex.wasm_last_time_ms()) >>> 0);
    const nps = Math.round(nodes / (timeMs / 1000));
    const bestBits = (this.ex.wasm_last_move_t ? this.ex.wasm_last_move_t(this.tid) : this.ex.wasm_last_move()) & 0xffff;
    let bestMoveUci = bestBits !== 0 ? moveBitsToUci(bestBits) : '';

    const count = Math.min((this.ex.wasm_multipv_count_t ? this.ex.wasm_multipv_count_t(this.tid) : this.ex.wasm_multipv_count()) >>> 0, 4);
    const lines: MultiPvLine[] = [];
    for (let idx = 0; idx < count; idx++) {
      const pvLen = (this.ex.wasm_multipv_pv_len_t ? this.ex.wasm_multipv_pv_len_t(this.tid, idx) : this.ex.wasm_multipv_pv_len(idx)) >>> 0;
      if (pvLen === 0) continue;
      const pvUci = this.readPvUci(this.ex.wasm_multipv_pv_ptr_t ? this.ex.wasm_multipv_pv_ptr_t(this.tid, idx) : this.ex.wasm_multipv_pv_ptr(idx), pvLen);
      const line = makeMultiPvLine(lines.length + 1, this.ex.wasm_multipv_score_t ? this.ex.wasm_multipv_score_t(this.tid, idx) : this.ex.wasm_multipv_score(idx), root, pvUci);
      if (line) lines.push(line);
    }
    if (lines.length === 0 && bestMoveUci) {
      const line = makeMultiPvLine(1, this.ex.wasm_last_score_t ? this.ex.wasm_last_score_t(this.tid) : this.ex.wasm_last_score(), root, [bestMoveUci]);
      if (line) lines.push(line);
    }
    if (!bestMoveUci && lines.length > 0) {
      bestMoveUci = lines[0].uci;
    }

    const primary = lines[0];
    const bestMove = bestMoveUci
      ? findLegalMoveByUci(root, bestMoveUci) || (primary?.move ?? 0)
      : (primary?.move ?? 0);
    const scoreFields = primary
      ? primary.scoreMate !== undefined
        ? { scoreMate: primary.scoreMate }
        : { scoreCp: primary.scoreCp ?? 0 }
      : decodeScore(this.ex.wasm_last_score_t ? this.ex.wasm_last_score_t(this.tid) : this.ex.wasm_last_score());

    return {
      bestMove,
      bestMoveUci,
      depth,
      seldepth,
      nodes,
      timeMs,
      nps,
      stm: root.stm,
      pvUci: primary?.pvUci ?? [],
      pvSan: primary?.pvSan ?? [],
      ...scoreFields,
      ...(lines.length > 0 ? { multiPv: lines } : {}),
    };
  }
}
