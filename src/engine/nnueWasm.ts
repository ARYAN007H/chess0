/**
 * WASM SIMD acceleration for NNUE layer-2/3 (see wasm/nnue-simd/src/lib.rs).
 *
 * JS keeps the incremental accumulator stack (placement-only updates in
 * makeMove stay in TS); per eval the two h1-wide i32 accumulator slots are
 * copied into the module's scratch (~256B) and eval_l23() runs the heavy
 * inner products in wasm SIMD (i32x4_dot_i16x8, exact i32 accumulation).
 *
 * The kernel is bit-exact with the JS path by construction and by test —
 * the nnue test suite exercises whichever path is active. If WebAssembly
 * (or simd128) is unavailable, or the net's dimensions exceed the kernel's
 * caps, every hook returns false/0 and nnue.ts falls back to the JS loop.
 */

import { NNUE_SIMD_WASM_B64 } from './nnueSimdWasmB64';

// Must match wasm/nnue-simd/src/lib.rs caps.
const MAX_H1 = 256;
const MAX_H2 = 256;

interface WasmExports {
  memory: WebAssembly.Memory;
  set_dims(h1: number, h2: number, act: number, qa: number): number;
  w2t_ptr(): number;
  w3_ptr(): number;
  acc_ptr(): number;
  eval_l23(): number;
  w1_ptr?: () => number;
  delta_ptr?: () => number;
  set_input?: (input: number) => number;
  acc_delta?: (f0: number, f1: number, f2: number, f3: number, sign: number) => number;
}

let exports: WasmExports | null = null;
let accView: Int32Array | null = null;
let deltaView: Int32Array | null = null;
let l1Live = false;

/** One-shot sync init (the module is <1KB — sync compile is fine). */
export function nnueWasmInit(): boolean {
  if (exports !== null) return true;
  if (typeof WebAssembly === 'undefined') return false;
  try {
    const bytes = Uint8Array.from(atob(NNUE_SIMD_WASM_B64), (c) => c.charCodeAt(0));
    const module = new WebAssembly.Module(bytes);
    const instance = new WebAssembly.Instance(module, {});
    const e = instance.exports as unknown as WasmExports;
    if (!e || !e.memory || typeof e.eval_l23 !== 'function' || typeof e.set_dims !== 'function') {
      return false;
    }
    exports = e;
    accView = new Int32Array(e.memory.buffer, e.acc_ptr(), 2 * MAX_H1);
    deltaView =
      typeof e.delta_ptr === 'function'
        ? new Int32Array(e.memory.buffer, e.delta_ptr(), 4 * MAX_H1)
        : null;
    return true;
  } catch {
    exports = null;
    accView = null;
    deltaView = null;
    l1Live = false;
    return false;
  }
}

/** Debug surface: the module's linear memory (weights + scratch + L2OUT). */
export function nnueWasmMemory(): WebAssembly.Memory | null {
  return exports !== null ? exports.memory : null;
}

export function nnueWasmActive(): boolean {
  return exports !== null && accView !== null;
}

/**
 * Writes the net's weights (layer-2 TRANSPOSED to out-major for contiguous
 * dot products), dimensions and activation scheme (act: 0=crelu, 1=screlu;
 * qa = the net's QA clamp bound). Returns false → caller uses the JS path.
 */
export function nnueWasmLoadNet(
  h1: number,
  h2: number,
  w2: Int8Array,
  w3: Int8Array,
  act: 'crelu' | 'screlu',
  qa: number,
  w1w?: Int32Array,
  input = 768,
): boolean {
  l1Live = false;
  if (!nnueWasmActive() || exports === null) return false;
  if (h1 > MAX_H1 || h2 > MAX_H2 || h1 % 8 !== 0 || h2 % 8 !== 0) return false;
  if (exports.set_dims(h1, h2, act === 'screlu' ? 1 : 0, qa) !== 0) return false;
  const mem = new Uint8Array(exports.memory.buffer);
  const w2tOff = exports.w2t_ptr();
  // transpose: w2 is in-major [(2h1) rows × h2 cols]; w2t is [j][i] out-major
  for (let i = 0; i < 2 * h1; i++) {
    const row = i * h2;
    for (let j = 0; j < h2; j++) {
      mem[w2tOff + j * 2 * h1 + i] = w2[row + j];
    }
  }
  mem.set(w3, exports.w3_ptr());
  if (
    w1w &&
    deltaView &&
    typeof exports.w1_ptr === 'function' &&
    typeof exports.set_input === 'function' &&
    typeof exports.acc_delta === 'function' &&
    exports.set_input(input) === 0
  ) {
    new Int32Array(exports.memory.buffer, exports.w1_ptr(), w1w.length).set(w1w);
    accView = new Int32Array(exports.memory.buffer, exports.acc_ptr(), 2 * MAX_H1);
    if (typeof exports.delta_ptr === 'function') {
      deltaView = new Int32Array(exports.memory.buffer, exports.delta_ptr(), 4 * MAX_H1);
    }
    l1Live = true;
  }
  return true;
}

/**
 * SIMD layer-1 delta. Returns false when the loaded kernel has no L1 path,
 * so nnue.ts can keep the JS loop.
 */
export function nnueWasmAccDelta(
  into: Int32Array,
  base: number,
  _w1: Int32Array,
  r0W: number,
  r0B: number,
  r1W: number,
  r1B: number,
  h1: number,
  sign: number,
): boolean {
  if (!l1Live || exports === null || deltaView === null || typeof exports.acc_delta !== 'function') {
    return false;
  }
  deltaView.set(into.subarray(base, base + 4 * h1), 0);
  const f0 = (r0W / h1) | 0;
  const f1 = (r0B / h1) | 0;
  const input = r1W / h1 - f0;
  const f2 = ((r1W / h1) | 0) - input;
  const f3 = ((r1B / h1) | 0) - input;
  if (exports.acc_delta(f0, f1, f2, f3, sign) !== 0) return false;
  into.set(deltaView.subarray(0, 4 * h1), base);
  return true;
}

/**
 * yRaw (i32, exact) over the two accumulator slots — [A | B] scratch order
 * matches eval_l23's layout in the Rust crate.
 */
export function nnueWasmEvalL23(
  acc: Int32Array,
  offA: number,
  offB: number,
  h1: number,
): number {
  if (exports === null || accView === null) return 0;
  accView.set(acc.subarray(offA, offA + h1), 0);
  accView.set(acc.subarray(offB, offB + h1), h1);
  return exports.eval_l23();
}
