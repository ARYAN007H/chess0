import { readFileSync } from 'node:fs';
import { makeMove, newStartPosition, parseFen, unmakeMove } from '../src/engine/position';
import type { Position } from '../src/engine/position';
import { genMoves, inCheckOf, moveIsLegal } from '../src/engine/movegen';

interface WasmExports {
  wasm_init: () => void;
  wasm_verify_cpw: () => number;
  wasm_perft_startpos: (depth: number, mode: number) => bigint;
  wasm_perft_kiwipete: (depth: number, mode: number) => bigint;
}

const tsBufs = Array.from({ length: 16 }, () => new Int32Array(256));
function tsPerft(pos: Position, depth: number): number {
  if (depth === 0) return 1;
  const moves = tsBufs[depth];
  const n = genMoves(pos, moves);
  const checked = inCheckOf(pos, pos.stm);
  let nodes = 0;
  for (let i = 0; i < n; i++) {
    const m = moves[i];
    makeMove(pos, m);
    if (moveIsLegal(pos, m, checked)) {
      nodes += depth === 1 ? 1 : tsPerft(pos, depth - 1);
    }
    unmakeMove(pos, m);
  }
  return nodes;
}

async function benchWasm(label: string, path: string): Promise<void> {
  const bytes = readFileSync(path);
  const { instance } = await WebAssembly.instantiate(bytes, {
    env: {
      js_now_ms: () => performance.now(),
      js_on_info: () => {},
      js_should_stop: () => 0,
    },
  });
  const ex = instance.exports as unknown as WasmExports;
  ex.wasm_init();

  const ok = ex.wasm_verify_cpw();
  if (ok !== 1) throw new Error(`${label}: CPW perft suite FAILED inside WASM`);

  // Warmup
  ex.wasm_perft_startpos(4, 0);

  for (const [name, fn, depth, expected, mode] of [
    ['startpos-d6-bulk', ex.wasm_perft_startpos, 6, 119_060_324n, 0],
    ['startpos-d6-copy', ex.wasm_perft_startpos, 6, 119_060_324n, 1],
    ['startpos-d6-undo', ex.wasm_perft_startpos, 6, 119_060_324n, 2],
    ['kiwipete-d5-bulk', ex.wasm_perft_kiwipete, 5, 193_690_690n, 0],
    ['kiwipete-d5-copy', ex.wasm_perft_kiwipete, 5, 193_690_690n, 1],
    ['kiwipete-d5-undo', ex.wasm_perft_kiwipete, 5, 193_690_690n, 2],
  ] as const) {
    const t0 = performance.now();
    const nodes = fn(depth, mode);
    const dt = (performance.now() - t0) / 1000;
    if (nodes !== expected) {
      throw new Error(`${label} ${name} mismatch: ${nodes} != ${expected}`);
    }
    const mnps = Number(nodes) / dt / 1e6;
    const ns = (dt * 1e9) / Number(nodes);
    console.log(
      `${label.padEnd(16)} ${name.padEnd(18)} nodes=${String(nodes).padStart(11)}  time=${dt.toFixed(3).padStart(6)}s  ${mnps.toFixed(2).padStart(7)} M/s  ${ns.toFixed(2).padStart(6)} ns/n`,
    );
  }
}

async function main() {
  const targets = process.argv.slice(2);
  console.log('=== WASM Perft Benchmarks (Bun JSC / WebAssembly) ===');
  for (const spec of targets) {
    const [label, path] = spec.split('=');
    await benchWasm(label, path);
  }

  console.log('\n=== TypeScript 0x88 Baseline (non-bulk make/unmake per leaf) ===');
  const startpos = newStartPosition();
  const kiwipete = newStartPosition();
  parseFen(kiwipete, 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1');

  for (const [name, pos, depth, expected] of [
    ['ts-startpos-d5', startpos, 5, 4_865_609],
    ['ts-kiwipete-d4', kiwipete, 4, 4_085_603],
  ] as const) {
    const t0 = performance.now();
    const nodes = tsPerft(pos, depth);
    const dt = (performance.now() - t0) / 1000;
    if (nodes !== expected) {
      throw new Error(`${name} mismatch: ${nodes} != ${expected}`);
    }
    const mnps = nodes / dt / 1e6;
    const ns = (dt * 1e9) / nodes;
    console.log(
      `${name.padEnd(16)} nodes=${String(nodes).padStart(11)}  time=${dt.toFixed(3).padStart(6)}s  ${mnps.toFixed(2).padStart(7)} M/s  ${ns.toFixed(2).padStart(6)} ns/n`,
    );
  }
}

main();
