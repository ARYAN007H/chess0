import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { newStartPosition, parseFen } from '../src/engine/position';
import { evalNnueWhitePov, loadNnueWeights } from '../src/engine/nnue';
import { Engine } from '../src/engine/engine';
import { setEvalOverride } from '../src/engine/evalV3';

interface WasmExports {
  memory: WebAssembly.Memory;
  wasm_init: () => void;
  wasm_reset_engine: () => void;
  wasm_nnue_buf_ptr: () => number;
  wasm_load_nnue: (len: number) => number;
  wasm_clear_nnue: () => void;
  wasm_eval_bench_pos: (posId: number) => number;
  wasm_bench_search_depth: (posId: number, depth: number) => bigint;
  wasm_last_score: () => number;
  wasm_last_move: () => number;
}

const FENS = [
  ['startpos', 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'],
  ['kiwipete', 'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1'],
  ['endgame', '8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1'],
] as const;

function verifyParity(nativeBin: string, nnuePath: string): void {
  console.log('=== 1. Bit-Exact NNUE Parity: Rust vs TypeScript ===');
  loadNnueWeights(readFileSync(nnuePath));

  const out = execFileSync(nativeBin, ['nnue-parity', nnuePath], { encoding: 'utf8' });
  const lines = out.trim().split('\n');
  let checked = 0;

  const gameLine = [
    'e2e4', 'c7c5', 'g1f3', 'd7d6', 'd2d4', 'c5d4', 'f3d4', 'g8f6',
    'b1c3', 'a7a6', 'f1e2', 'e7e5', 'd4b3', 'f8e7', 'e1g1', 'e8g8',
    'c1e3', 'c8e6', 'f2f4', 'e5f4', 'e3f4', 'b8c6', 'g1h1', 'd6d5',
  ];
  const tsEngine = new Engine();
  const tsLineEvals = new Map<number, number>();
  for (let i = 0; i < gameLine.length; i++) {
    tsEngine.applyUci(gameLine[i]);
    if (i % 2 === 1) {
      tsLineEvals.set(i + 1, evalNnueWhitePov(tsEngine.pos));
    }
  }

  for (const line of lines) {
    if (line.startsWith('PARITY ')) {
      const rest = line.slice(7);
      const sep = rest.indexOf(' | ');
      const rustCp = Number(rest.slice(0, sep));
      const fen = rest.slice(sep + 3);
      const pos = newStartPosition();
      parseFen(pos, fen);
      const tsCp = evalNnueWhitePov(pos);
      if (rustCp !== tsCp) {
        throw new Error(`PARITY MISMATCH on ${fen}: rust=${rustCp} ts=${tsCp}`);
      }
      checked++;
    } else if (line.startsWith('LINE_PLY ')) {
      const [, plyStr, uci, cpStr] = line.split(' ');
      const ply = Number(plyStr);
      const rustCp = Number(cpStr);
      const tsCp = tsLineEvals.get(ply);
      if (rustCp !== tsCp) {
        throw new Error(`LINE PARITY MISMATCH at ply ${ply} (${uci}): rust=${rustCp} ts=${tsCp}`);
      }
      checked++;
    }
  }
  if (!out.includes('LAZY_PARITY_OK')) {
    throw new Error('Rust lazy accumulator parity check did not complete');
  }
  console.log(`PASS: ${checked} positions & lazy multi-ply evaluations matched TypeScript BIT-EXACT (0 cp diff)\n`);
}

async function benchWasmSearch(label: string, wasmPath: string, nnueBytes: Uint8Array, depth: number): Promise<void> {
  const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath), {
    env: {
      js_now_ms: () => performance.now(),
      js_on_info: () => {},
      js_should_stop: () => 0,
    },
  });
  const ex = instance.exports as unknown as WasmExports;
  ex.wasm_init();

  const ptr = ex.wasm_nnue_buf_ptr();
  new Uint8Array(ex.memory.buffer, ptr, nnueBytes.length).set(nnueBytes);
  const rc = ex.wasm_load_nnue(nnueBytes.length);
  if (rc !== 0) throw new Error(`${label}: wasm_load_nnue failed (${rc})`);

  // Verify WASM eval parity on startpos/kiwipete/endgame
  for (let i = 0; i < FENS.length; i++) {
    const pos = newStartPosition();
    parseFen(pos, FENS[i][1]);
    const tsCp = evalNnueWhitePov(pos);
    const wCp = ex.wasm_eval_bench_pos(i);
    if (tsCp !== wCp) {
      throw new Error(`${label} WASM eval mismatch on ${FENS[i][0]}: wasm=${wCp} ts=${tsCp}`);
    }
  }

  // JIT Warmup (excluded from timer)
  ex.wasm_reset_engine();
  ex.wasm_bench_search_depth(1, 8);

  let totalNodes = 0;
  let totalSec = 0;
  for (let i = 0; i < FENS.length; i++) {
    ex.wasm_reset_engine(); // Reset TT OUTSIDE the timer!
    const t0 = performance.now();
    const nodes = Number(ex.wasm_bench_search_depth(i, depth));
    const dt = (performance.now() - t0) / 1000;
    const score = ex.wasm_last_score();
    totalNodes += nodes;
    totalSec += dt;
    const mnps = nodes / Math.max(dt, 1e-6) / 1e6;
    console.log(
      `${label.padEnd(14)} ${FENS[i][0].padEnd(9)} d=${depth} nodes=${String(nodes).padStart(10)}  time=${dt.toFixed(3).padStart(6)}s  ${mnps.toFixed(2).padStart(6)} M/s  cp=${score}`,
    );
  }
  console.log(
    `${label.padEnd(14)} TOTAL     d=${depth} nodes=${String(totalNodes).padStart(10)}  time=${totalSec.toFixed(3).padStart(6)}s  ${(totalNodes / Math.max(totalSec, 1e-6) / 1e6).toFixed(2).padStart(6)} M/s`,
  );
}

function benchTsSearch(nnuePath: string, depth: number): void {
  console.log(`\n=== TypeScript v3 + WASM-Kernel NNUE Baseline (depth=${depth}) ===`);
  loadNnueWeights(readFileSync(nnuePath));
  setEvalOverride(evalNnueWhitePov);
  const engine = new Engine();
  let totalNodes = 0;
  let totalSec = 0;
  for (const [name, fen] of FENS) {
    engine.reset(fen);
    const t0 = performance.now();
    const res = engine.search({ variant: 'v3', depth });
    const dt = (performance.now() - t0) / 1000;
    totalNodes += res.nodes;
    totalSec += dt;
    const mnps = res.nodes / Math.max(dt, 1e-6) / 1e6;
    console.log(
      `ts-v3-nnue     ${name.padEnd(9)} d=${depth} nodes=${String(res.nodes).padStart(10)}  time=${dt.toFixed(3).padStart(6)}s  ${mnps.toFixed(2).padStart(6)} M/s  best=${res.bestMoveUci}`,
    );
  }
  console.log(
    `ts-v3-nnue     TOTAL     d=${depth} nodes=${String(totalNodes).padStart(10)}  time=${totalSec.toFixed(3).padStart(6)}s  ${(totalNodes / Math.max(totalSec, 1e-6) / 1e6).toFixed(2).padStart(6)} M/s`,
  );
}

async function main() {
  const nativeBin = process.argv[2];
  const nnuePath = process.argv[3];
  const depth = Number(process.argv[4] ?? '12');
  const wasmSpecs = process.argv.slice(5);

  verifyParity(nativeBin, nnuePath);

  const nnueBytes = readFileSync(nnuePath);
  console.log(`=== 2. Clean Full-Engine Search NPS: Rust WASM Tiers (depth=${depth}, warmed up, TT-clear excluded) ===`);
  for (const spec of wasmSpecs) {
    const [label, path] = spec.split('=');
    await benchWasmSearch(label, path, nnueBytes, depth);
  }

  benchTsSearch(nnuePath, depth);
}

main();
