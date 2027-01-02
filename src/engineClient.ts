/**
 * Main-thread wrapper around an engine Web Worker.
 * Guarantees every `search()` promise ALWAYS settles so callers never hang.
 */

import type { MultiPvLine } from './engine/search';
import type { EngineBackend } from './engine/rustWasm';

export interface EngineScore {
  scoreCp?: number;
  scoreMate?: number;
}

export interface EngineInfoEvent extends EngineScore {
  intent?: 'move' | 'eval';
  source?: 'wasm' | 'cloud' | 'tablebase';
  sourceLabel?: string;
  depth: number;
  seldepth: number;
  nodes: number;
  nps: number;
  timeMs: number;
  stm: 0 | 1;
  pvUci: string[];
  pvSan: string[];
  bookOpening?: string;
  multiPv?: MultiPvLine[];
}

export interface EngineBestMove extends EngineInfoEvent {
  uci: string;
  cancelled?: boolean;
}

export interface SearchOptions {
  depth?: number;
  movetime?: number;
  variant?: 'v1' | 'v2' | 'v3';
  multiPv?: number;
  intent?: 'move' | 'eval';
  gen?: number;
  helperThreads?: number;
}

export interface SmpInitInfo {
  sharedSmp: boolean;
  futexSmp: boolean;
  smpCtrlPtr: number;
  wasmModule: WebAssembly.Module | null;
  backend: EngineBackend;
}

type InfoHandler = (info: EngineInfoEvent) => void;

interface PendingEntry {
  resolve: (r: EngineBestMove) => void;
  reject: (err: Error) => void;
  onInfo?: InfoHandler;
  timer: number;
}

export class EngineClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingEntry>();
  private readyPromise: Promise<void>;
  private readyResolve!: () => void;
  readonly nnuePromise: Promise<boolean>;
  private nnueResolve!: (active: boolean) => void;
  readonly isSharedSmp: Promise<boolean>;
  private sharedSmpResolve!: (v: boolean) => void;
  readonly smpInitInfo: Promise<SmpInitInfo>;
  private smpInitResolve!: (info: SmpInitInfo) => void;
  private onNnue10mReady?: () => void;
  private readonly threadId: number;
  private pending10mResolvers: Array<() => void> = [];

  constructor(threadId = 0, stopBuffer?: SharedArrayBuffer | null, sharedMemory?: WebAssembly.Memory | null, deferInit = false, onNnue10mReady?: () => void) {
    this.threadId = threadId;
    this.onNnue10mReady = onNnue10mReady;
    this.worker = new Worker(new URL('./engine/worker.ts', import.meta.url), { type: 'module' });
    if (!deferInit) {
      this.worker.postMessage({ type: 'init', threadId, buffer: stopBuffer ?? undefined, sharedMemory: sharedMemory ?? undefined });
    }

    this.readyPromise = new Promise((resolve) => {
      this.readyResolve = resolve;
    });
    this.nnuePromise = new Promise((resolve) => {
      this.nnueResolve = resolve;
    });
    this.isSharedSmp = new Promise((resolve) => {
      this.sharedSmpResolve = resolve;
    });
    this.smpInitInfo = new Promise((resolve) => {
      this.smpInitResolve = resolve;
    });

    this.worker.onmessage = (e: MessageEvent) => {
      const msg = e.data;
      switch (msg.type) {
        case 'ready':
          this.readyResolve();
          break;
        case 'nnue': {
          const active = Boolean(msg.active);
          const backend: EngineBackend = (msg.backend as EngineBackend | undefined) ?? 'typescript';
          const tier = typeof msg.tier === 'string' ? msg.tier : '';
          const sharedSmp = Boolean(msg.sharedSmp);
          const futexSmp = Boolean(msg.futexSmp);
          const smpCtrlPtr = typeof msg.smpCtrlPtr === 'number' ? msg.smpCtrlPtr >>> 0 : 0;
          const wasmModule = msg.wasmModule instanceof WebAssembly.Module ? msg.wasmModule : null;
          this.nnueResolve(active);
          this.sharedSmpResolve(sharedSmp);
          this.smpInitResolve({ sharedSmp, futexSmp, smpCtrlPtr, wasmModule, backend });
          if (this.threadId === 0) {
            const hooks = window as unknown as {
              __chess0Nnue?: boolean;
              __chess0Backend?: EngineBackend;
              __chess0NnueTier?: string;
            };
            hooks.__chess0Nnue = active;
            hooks.__chess0Backend = backend;
            hooks.__chess0NnueTier = tier;
            window.dispatchEvent(
              new CustomEvent('chess0:backend', { detail: { active, backend, tier } }),
            );
          }
          break;
        }
        case 'nnue10mApplied': {
          const resolvers = this.pending10mResolvers.splice(0);
          for (const fn of resolvers) fn();
          break;
        }
        case 'nnue10mReady':
          this.onNnue10mReady?.();
          break;
        case 'moved':
          break;
        case 'error': {
          console.error('[chess0 worker]', msg.message);
          if (typeof msg.id === 'number') {
            const entry = this.pending.get(msg.id);
            if (entry) {
              window.clearTimeout(entry.timer);
              this.pending.delete(msg.id);
              entry.reject(new Error(String(msg.message ?? 'worker error')));
            }
          }
          break;
        }
        case 'info': {
          this.pending.get(msg.id)?.onInfo?.(msg);
          break;
        }
        case 'bestmove': {
          const entry = this.pending.get(msg.id);
          if (entry) {
            window.clearTimeout(entry.timer);
            this.pending.delete(msg.id);
            entry.resolve(msg);
          }
          break;
        }
      }
    };

    this.worker.onerror = (err) => {
      const message = err.message || 'worker crashed';
      console.error('[chess0 worker]', message);
      this.rejectAll(new Error(message));
    };
  }

  startInit(
    threadId: number,
    stopBuffer?: SharedArrayBuffer | null,
    sharedMemory?: WebAssembly.Memory | null,
    wasmModule?: WebAssembly.Module | null,
    wasmBackend?: EngineBackend | null,
  ): void {
    const payload = {
      type: 'init' as const,
      threadId,
      buffer: stopBuffer ?? undefined,
      sharedMemory: sharedMemory ?? undefined,
      wasmModule: wasmModule ?? undefined,
      wasmBackend: wasmBackend ?? undefined,
    };
    try {
      this.worker.postMessage(payload);
    } catch {
      const { wasmModule: _omit, wasmBackend: _omitBackend, ...withoutModule } = payload;
      this.worker.postMessage(withoutModule);
    }
  }

  apply10mNnue(): Promise<void> {
    return new Promise((resolve) => {
      const done = () => {
        window.clearTimeout(timer);
        resolve();
      };
      const timer = window.setTimeout(done, 15000);
      this.pending10mResolvers.push(done);
      this.worker.postMessage({ type: 'apply10mNnue' });
    });
  }

  private rejectAll(err: Error): void {
    for (const [id, entry] of this.pending) {
      window.clearTimeout(entry.timer);
      entry.reject(err);
      this.pending.delete(id);
    }
    this.pending10mResolvers.splice(0).forEach((fn) => fn());
  }

  waitReady(): Promise<void> {
    return this.readyPromise;
  }

  search(options: SearchOptions, onInfo?: InfoHandler): Promise<EngineBestMove> {
    const id = this.nextId++;
    const timeoutMs = options.movetime !== undefined ? Math.max(5000, options.movetime + 5000) : 25000;

    return new Promise((resolve, reject) => {
      const timer = window.setTimeout(() => {
        const entry = this.pending.get(id);
        if (entry) {
          this.pending.delete(id);
          entry.reject(new Error(`search #${id} timed out after ${timeoutMs}ms`));
        }
      }, timeoutMs);

      this.pending.set(id, { resolve, reject, onInfo, timer });
      this.worker.postMessage({ type: 'search', id, ...options });
    });
  }

  reset(fen?: string): void {
    this.worker.postMessage({ type: 'reset', fen });
  }

  move(uci: string): void {
    this.worker.postMessage({ type: 'move', uci });
  }

  undo(plies: number): void {
    this.worker.postMessage({ type: 'undo', plies });
  }

  terminate(): void {
    this.rejectAll(new Error('worker terminated'));
    this.worker.terminate();
  }
}
