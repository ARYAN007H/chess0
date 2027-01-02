/**
 * Multi-worker Lazy SMP pool with True Shared-Memory WASM (`SharedArrayBuffer`
 * + single shared 64 MiB lock-free AtomicU64 TT + single-copy 10M NNUE) and
 * instant-abort. Falls back automatically to isolated SIMD128/scalar workers
 * when crossOriginIsolated is unavailable.
 */

import { EngineClient } from './engineClient';
import type { EngineBestMove, EngineInfoEvent, SearchOptions } from './engineClient';
import {
  supportsWasmSimd128,
  WASM_SMP_INITIAL_PAGES,
  WASM_SMP_MAX_PAGES,
} from './engine/rustWasm';

type InfoHandler = (info: EngineInfoEvent) => void;

export function supportsSharedAbort(): boolean {
  return (
    typeof SharedArrayBuffer !== 'undefined' &&
    typeof Atomics !== 'undefined' &&
    typeof self !== 'undefined' &&
    Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated)
  );
}

export function defaultThreadCount(): number {
  const hc = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  if (hc <= 2) return 1;
  if (hc <= 4) return 2;
  return Math.max(2, Math.min(8, hc - 2));
}

export class EnginePoolClient {
  private workers: EngineClient[] = [];
  private readyPromise: Promise<void>;
  private stopBuf: SharedArrayBuffer | null = null;
  private stopInt32: Int32Array | null = null;
  private sharedMemory: WebAssembly.Memory | null = null;
  private sharedSmpActive = false;
  private generation = 1;
  private activeSearches = 0;
  private terminated = false;
  private pending10mUpgrade = false;
  private smpInitPromise: Promise<boolean>;
  private futexSmpActive = false;
  private smpCtrlView: Int32Array | null = null;
  private nnueUpgradePromise: Promise<void> = Promise.resolve();

  constructor(threads: number) {
    const n = Math.max(1, Math.min(8, threads | 0));
    if (supportsSharedAbort()) {
      this.stopBuf = new SharedArrayBuffer(8);
      this.stopInt32 = new Int32Array(this.stopBuf);
      Atomics.store(this.stopInt32, 0, 0);
      Atomics.store(this.stopInt32, 1, this.generation);

      if (supportsWasmSimd128() && typeof WebAssembly !== 'undefined') {
        try {
          this.sharedMemory = new WebAssembly.Memory({
            initial: WASM_SMP_INITIAL_PAGES,
            maximum: WASM_SMP_MAX_PAGES,
            shared: true,
          });
        } catch {
          this.sharedMemory = null;
        }
      }
    }

    const on10mReady = () => {
      this.pending10mUpgrade = true;
      if (this.activeSearches === 0) {
        this.flush10mUpgrade();
      }
    };

    // Worker 0 initializes first (populates shared attack tables & loads NNUE into shared memory).
    const leader = new EngineClient(0, this.stopBuf, this.sharedMemory, false, on10mReady);
    this.workers.push(leader);
    for (let i = 1; i < n; i++) {
      this.workers.push(new EngineClient(i, this.stopBuf, this.sharedMemory, true));
    }

    // Once Worker 0 finishes WASM + NNUE init, launch helpers against the exact same sharedMemory
    // (if SMP succeeded) or isolated memory (if falling back).
    this.smpInitPromise = leader.smpInitInfo.then((info) => {
      if (this.terminated) return false;
      this.sharedSmpActive = info.sharedSmp;
      this.futexSmpActive = info.futexSmp && info.smpCtrlPtr > 0 && this.sharedMemory !== null;
      if (this.futexSmpActive && this.sharedMemory) {
        this.smpCtrlView = new Int32Array(this.sharedMemory.buffer, info.smpCtrlPtr, 144);
        Atomics.store(this.smpCtrlView, 0, 0); // external_stop
        Atomics.store(this.smpCtrlView, 1, this.generation); // external_gen
        Atomics.store(this.smpCtrlView, 4, 0); // shutdown
      }
      const helperMem = info.sharedSmp ? this.sharedMemory : null;
      const helperMod = info.sharedSmp ? info.wasmModule : null;
      for (let i = 1; i < this.workers.length; i++) {
        this.workers[i].startInit(i, this.stopBuf, helperMem, helperMod, info.backend);
      }
      return info.sharedSmp;
    });

    this.readyPromise = Promise.all(this.workers.map((w) => w.waitReady())).then(() => undefined);
  }

  private flush10mUpgrade(): void {
    if (!this.pending10mUpgrade || this.activeSearches > 0 || this.terminated) return;
    this.pending10mUpgrade = false;
    this.nnueUpgradePromise = this.nnueUpgradePromise
      .then(() => this.smpInitPromise.catch(() => false))
      .then(() => {
        if (this.terminated || this.activeSearches > 0) {
          this.pending10mUpgrade = !this.terminated;
          return;
        }
        return this.sharedSmpActive
          ? (this.workers[0]?.apply10mNnue() ?? Promise.resolve())
          : Promise.all(this.workers.map((w) => w.apply10mNnue())).then(() => undefined);
      })
      .catch(() => undefined);
  }

  get size(): number {
    return this.workers.length;
  }

  get hasSharedAbort(): boolean {
    return this.stopInt32 !== null;
  }

  get hasSharedSmp(): boolean {
    return this.sharedSmpActive;
  }

  get hasFutexSmp(): boolean {
    return this.futexSmpActive;
  }

  abort(): void {
    this.generation++;
    if (this.stopInt32) {
      Atomics.store(this.stopInt32, 1, this.generation);
      Atomics.store(this.stopInt32, 0, 1);
    }
    if (this.smpCtrlView) {
      Atomics.store(this.smpCtrlView, 1, this.generation);
      Atomics.store(this.smpCtrlView, 0, 1);
    }
  }

  private beginSearchGen(): number {
    this.generation++;
    if (this.stopInt32) {
      Atomics.store(this.stopInt32, 1, this.generation);
      Atomics.store(this.stopInt32, 0, 0);
    }
    if (this.smpCtrlView) {
      Atomics.store(this.smpCtrlView, 1, this.generation);
      Atomics.store(this.smpCtrlView, 0, 0);
    }
    return this.generation;
  }

  waitReady(): Promise<void> {
    return this.readyPromise;
  }

  reset(fen?: string): void {
    this.abort();
    if (this.futexSmpActive) {
      this.workers[0]?.reset(fen);
      return;
    }
    for (const w of this.workers) w.reset(fen);
  }

  move(uci: string): void {
    this.abort();
    if (this.futexSmpActive) {
      this.workers[0]?.move(uci);
      return;
    }
    for (const w of this.workers) w.move(uci);
  }

  undo(plies: number): void {
    this.abort();
    if (this.futexSmpActive) {
      this.workers[0]?.undo(plies);
      return;
    }
    for (const w of this.workers) w.undo(plies);
  }

  async search(options: SearchOptions, onInfo?: InfoHandler): Promise<EngineBestMove> {
    if (this.workers.length === 0) throw new Error('EnginePoolClient has no active workers');
    if (this.workers.length > 1) {
      await this.smpInitPromise;
    }
    if (this.pending10mUpgrade && this.activeSearches === 0) {
      this.flush10mUpgrade();
    }
    await this.nnueUpgradePromise;

    const gen = this.beginSearchGen();
    const opts: SearchOptions = { ...options, gen };
    const useHelpers =
      this.workers.length > 1 &&
      (opts.depth === undefined || (this.sharedSmpActive && opts.depth >= 7));

    if (this.futexSmpActive) {
      this.activeSearches++;
      try {
        const helperThreads = useHelpers ? Math.max(0, this.workers.length - 1) : 0;
        return await this.workers[0].search({ ...opts, helperThreads }, onInfo);
      } finally {
        this.activeSearches = Math.max(0, this.activeSearches - 1);
        this.flush10mUpgrade();
      }
    }

    if (!useHelpers) {
      this.activeSearches++;
      try {
        return await this.workers[0].search(opts, onInfo);
      } finally {
        this.activeSearches = Math.max(0, this.activeSearches - 1);
        this.flush10mUpgrade();
      }
    }

    this.activeSearches++;
    try {
      const leaderPromise = this.workers[0].search(opts, onInfo);
      const helperPromises = this.workers.slice(1).map((w) => w.search(opts).catch(() => null));

      let leaderResult: EngineBestMove | null = null;
      try {
        leaderResult = await leaderPromise;
      } catch {
        leaderResult = null;
      }

      if (this.stopInt32 && Atomics.load(this.stopInt32, 1) === gen) {
        Atomics.store(this.stopInt32, 0, 1);
      }

      const helpersSettled = await Promise.race([
        Promise.all(helperPromises),
        new Promise<Array<EngineBestMove | null>>((resolve) =>
          window.setTimeout(() => resolve([]), leaderResult ? 180 : 1200),
        ),
      ]);

      const results: EngineBestMove[] = [];
      if (leaderResult && !leaderResult.cancelled) results.push(leaderResult);
      for (const r of helpersSettled) {
        if (r && !r.cancelled && r.uci) results.push(r);
      }

      if (results.length === 0) {
        if (leaderResult) return leaderResult;
        throw new Error('All search workers failed or were aborted');
      }

      // In shared-memory SMP, Worker 0 holds the authoritative Multi-PV & complete root result
      // while helpers contribute shared-TT speed and aggregate NPS.
      let best = this.sharedSmpActive && leaderResult && !leaderResult.cancelled ? leaderResult : results[0];
      if (!this.sharedSmpActive) {
        for (const r of results) {
          if (r.depth > best.depth || (r.depth === best.depth && r.nodes > best.nodes)) best = r;
        }
      }

      return {
        ...best,
        nodes: results.reduce((a, r) => a + r.nodes, 0),
        nps: results.reduce((a, r) => a + r.nps, 0),
        timeMs: results.reduce((a, r) => Math.max(a, r.timeMs), 0),
      };
    } finally {
      this.activeSearches = Math.max(0, this.activeSearches - 1);
      this.flush10mUpgrade();
    }
  }

  terminate(): void {
    this.terminated = true;
    this.abort();
    if (this.smpCtrlView) {
      Atomics.store(this.smpCtrlView, 4, 1); // shutdown = 1
      Atomics.store(this.smpCtrlView, 2, 1); // helper_stop = 1
      Atomics.store(this.smpCtrlView, 0, 1); // external_stop = 1
      Atomics.notify(this.smpCtrlView, 3);   // wake leader if waiting on active_helpers
      for (let t = 1; t < 8; t++) {
        const w = 16 + t * 16;
        Atomics.add(this.smpCtrlView, w, 1);
        Atomics.notify(this.smpCtrlView, w, 1);
      }
    }
    for (const w of this.workers) w.terminate();
    this.workers = [];
  }
}
