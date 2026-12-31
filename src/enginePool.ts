/**
 * Multi-worker Lazy SMP pool with SharedArrayBuffer instant-abort.
 * Resilient by design: uses per-helper `.catch(() => null)` + post-leader
 * grace cap so a slow or failed helper worker can NEVER deadlock the UI.
 */

import { EngineClient } from './engineClient';
import type { EngineBestMove, EngineInfoEvent, SearchOptions } from './engineClient';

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
  return Math.max(1, Math.min(4, Math.floor(hc / 2)));
}

export class EnginePoolClient {
  private workers: EngineClient[] = [];
  private readyPromise: Promise<void>;
  private stopBuf: SharedArrayBuffer | null = null;
  private stopInt32: Int32Array | null = null;
  private generation = 1;

  constructor(threads: number) {
    const n = Math.max(1, Math.min(8, threads | 0));
    if (supportsSharedAbort()) {
      this.stopBuf = new SharedArrayBuffer(8);
      this.stopInt32 = new Int32Array(this.stopBuf);
      Atomics.store(this.stopInt32, 0, 0);
      Atomics.store(this.stopInt32, 1, this.generation);
    }
    for (let i = 0; i < n; i++) {
      this.workers.push(new EngineClient(i, this.stopBuf));
    }
    this.readyPromise = Promise.all(this.workers.map((w) => w.waitReady())).then(() => undefined);
  }

  get size(): number {
    return this.workers.length;
  }

  get hasSharedAbort(): boolean {
    return this.stopInt32 !== null;
  }

  abort(): void {
    this.generation++;
    if (this.stopInt32) {
      Atomics.store(this.stopInt32, 1, this.generation);
      Atomics.store(this.stopInt32, 0, 1);
    }
  }

  private beginSearchGen(): number {
    this.generation++;
    if (this.stopInt32) {
      Atomics.store(this.stopInt32, 1, this.generation);
      Atomics.store(this.stopInt32, 0, 0);
    }
    return this.generation;
  }

  waitReady(): Promise<void> {
    return this.readyPromise;
  }

  reset(fen?: string): void {
    this.abort();
    for (const w of this.workers) w.reset(fen);
  }

  move(uci: string): void {
    this.abort();
    for (const w of this.workers) w.move(uci);
  }

  undo(plies: number): void {
    this.abort();
    for (const w of this.workers) w.undo(plies);
  }

  async search(options: SearchOptions, onInfo?: InfoHandler): Promise<EngineBestMove> {
    if (this.workers.length === 0) throw new Error('EnginePoolClient has no active workers');

    const gen = this.beginSearchGen();
    const opts: SearchOptions = { ...options, gen };

    if (opts.depth !== undefined || this.workers.length === 1) {
      return this.workers[0].search(opts, onInfo);
    }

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

    let best = results[0];
    for (const r of results) {
      if (r.depth > best.depth || (r.depth === best.depth && r.nodes > best.nodes)) best = r;
    }

    return {
      ...best,
      nodes: results.reduce((a, r) => a + r.nodes, 0),
      nps: results.reduce((a, r) => a + r.nps, 0),
      timeMs: results.reduce((a, r) => Math.max(a, r.timeMs), 0),
    };
  }

  terminate(): void {
    this.abort();
    for (const w of this.workers) w.terminate();
    this.workers = [];
  }
}
