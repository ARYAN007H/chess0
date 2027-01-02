/**
 * Client-side caching & instant lookup layer:
 * 1. IndexedDB persistent cache for NNUE binary weights.
 * 2. Lichess 7-Man Syzygy Tablebase probe (<= 7 pieces).
 * 3. Lichess Cloud Eval probe (instant deep Multi-PV).
 */
import { clonePosition, makeMove, parseFen, newStartPosition } from './position';
import type { Position } from './position';
import { legalMoves } from './movegen';
import { moveToUci } from './types';
import { moveToSan } from './san';
import type { MultiPvLine } from './search';

export type EvalSource = 'wasm' | 'cloud' | 'tablebase';

export interface CloudLookupResult {
  source: 'cloud' | 'tablebase';
  depth: number;
  nodes: number;
  stm: 0 | 1;
  scoreCp?: number;
  scoreMate?: number;
  pvUci: string[];
  pvSan: string[];
  multiPv: MultiPvLine[];
  label: string;
}

const TB_ORIGIN = 'https://' + 'tablebase.lichess.ovh';
const LICHESS_ORIGIN = 'https://' + 'lichess.org';
const NNUE_DB_NAME = 'chess0-nnue-cache';
const NNUE_STORE = 'weights';

function openNnueDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(NNUE_DB_NAME, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains(NNUE_STORE)) {
          req.result.createObjectStore(NNUE_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbGetBytes(key: string): Promise<Uint8Array | null> {
  const db = await openNnueDb();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const req = db.transaction(NNUE_STORE, 'readonly').objectStore(NNUE_STORE).get(key);
      req.onsuccess = () => {
        const val = req.result;
        if (val instanceof ArrayBuffer) resolve(new Uint8Array(val));
        else if (val instanceof Uint8Array) resolve(val);
        else resolve(null);
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbPutBytes(key: string, bytes: Uint8Array): Promise<void> {
  const db = await openNnueDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(NNUE_STORE, 'readwrite');
      tx.objectStore(NNUE_STORE).put(bytes.slice().buffer, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function loadCachedNnueBytes(url: string): Promise<Uint8Array> {
  const cached = await idbGetBytes(url);
  if (cached && cached.byteLength > 64) return cached;
  const res = await fetch(url, { signal: AbortSignal.timeout(12000) });
  if (!res.ok) throw new Error(`http ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.byteLength > 64) void idbPutBytes(url, bytes);
  return bytes;
}

export async function getCachedNnueBytesOnly(url: string): Promise<Uint8Array | null> {
  const cached = await idbGetBytes(url);
  return cached && cached.byteLength > 64 ? cached : null;
}

export function countFenPieces(fen: string): number {
  const boardPart = fen.split(' ')[0] ?? '';
  let count = 0;
  for (let i = 0; i < boardPart.length; i++) {
    const ch = boardPart[i];
    if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) count++;
  }
  return count;
}

export function isTablebasePosition(fen: string): boolean {
  const n = countFenPieces(fen);
  return n >= 2 && n <= 7;
}

function buildLineFromUcis(
  fen: string,
  ucis: string[],
  rank: number,
  score: { scoreCp?: number; scoreMate?: number },
): MultiPvLine | null {
  if (ucis.length === 0) return null;
  const normalizeCastleUci = (pos: Position, rawUci: string): string => {
    if (rawUci === 'e1h1' && pos.board[4] === 6) return 'e1g1';
    if (rawUci === 'e1a1' && pos.board[4] === 6) return 'e1c1';
    if (rawUci === 'e8h8' && pos.board[116] === -6) return 'e8g8';
    if (rawUci === 'e8a8' && pos.board[116] === -6) return 'e8c8';
    return rawUci;
  };
  const root = newStartPosition();
  try {
    parseFen(root, fen);
  } catch {
    return null;
  }
  const work = clonePosition(root);
  const pvUci: string[] = [];
  const pvSan: string[] = [];
  let rootMove = 0;

  for (const raw of ucis) {
    const uci = normalizeCastleUci(work, raw.trim().toLowerCase());
    if (uci.length < 4) break;
    const mv = legalMoves(work).find((m) => moveToUci(m) === uci) ?? 0;
    if (mv === 0) break;
    if (pvUci.length === 0) rootMove = mv;
    pvSan.push(moveToSan(work, mv));
    pvUci.push(uci);
    makeMove(work, mv);
  }
  if (pvUci.length === 0) return null;
  return {
    rank,
    move: rootMove,
    uci: pvUci[0],
    san: pvSan[0],
    pvUci,
    pvSan,
    selected: rank === 1,
    ...score,
  };
}

const cloudMemo = new Map<string, CloudLookupResult | null>();
function memoSet(key: string, val: CloudLookupResult | null): void {
  if (cloudMemo.size >= 512) {
    const first = cloudMemo.keys().next().value;
    if (first !== undefined) cloudMemo.delete(first);
  }
  cloudMemo.set(key, val);
}

interface TbMove {
  uci: string;
  san: string;
  category: string;
  dtm?: number | null;
}

export async function probeTablebase(fen: string): Promise<CloudLookupResult | null> {
  const pieces = countFenPieces(fen);
  if (pieces < 2 || pieces > 7) return null;
  const key = `tb:${fen}`;
  if (cloudMemo.has(key)) return cloudMemo.get(key) ?? null;

  try {
    const res = await fetch(`${TB_ORIGIN}/standard?fen=${encodeURIComponent(fen)}`, {
      mode: 'cors',
      credentials: 'omit',
      signal: AbortSignal.timeout(3500),
    });
    if (res.status === 404) {
      memoSet(key, null);
      return null;
    }
    if (!res.ok) return null;
    const data = (await res.json()) as { moves?: TbMove[] };
    const moves = Array.isArray(data.moves) ? data.moves : [];
    const stm: 0 | 1 = fen.split(' ')[1] === 'b' ? 1 : 0;
    const lines: MultiPvLine[] = [];

    for (let i = 0; i < Math.min(3, moves.length); i++) {
      const m = moves[i];
      let score: { scoreCp?: number; scoreMate?: number };
      if (m.category === 'loss' || m.category === 'maybe-loss') {
        score = typeof m.dtm === 'number' && m.dtm !== 0
          ? { scoreMate: Math.max(1, Math.ceil(Math.abs(m.dtm) / 2)) }
          : { scoreCp: 1500 };
      } else if (m.category === 'win' || m.category === 'maybe-win') {
        score = typeof m.dtm === 'number' && m.dtm !== 0
          ? { scoreMate: -Math.max(1, Math.ceil(Math.abs(m.dtm) / 2)) }
          : { scoreCp: -1500 };
      } else {
        score = { scoreCp: 0 };
      }
      const built = buildLineFromUcis(fen, [m.uci], lines.length + 1, score);
      if (built) lines.push(built);
    }
    if (lines.length === 0) return null;
    const primary = lines[0];
    const result: CloudLookupResult = {
      source: 'tablebase',
      depth: 99,
      nodes: 0,
      stm,
      ...(primary.scoreMate !== undefined ? { scoreMate: primary.scoreMate } : { scoreCp: primary.scoreCp ?? 0 }),
      pvUci: primary.pvUci,
      pvSan: primary.pvSan,
      multiPv: lines,
      label: `Syzygy ${pieces}-man TB`,
    };
    memoSet(key, result);
    return result;
  } catch {
    return null;
  }
}

export function parseCloudEvalPayload(
  fen: string,
  data: {
    depth?: number;
    knodes?: number;
    pvs?: Array<{ moves: string; cp?: number; mate?: number }>;
  },
  multiPv = 3,
): CloudLookupResult | null {
  const pvs = Array.isArray(data.pvs) ? data.pvs : [];
  const stm: 0 | 1 = fen.split(' ')[1] === 'b' ? 1 : 0;
  const sign = stm === 0 ? 1 : -1;
  const lines: MultiPvLine[] = [];

  for (let i = 0; i < Math.min(multiPv, pvs.length); i++) {
    const pv = pvs[i];
    const ucis = (pv.moves ?? '').trim().split(/\s+/).filter(Boolean);
    const score = typeof pv.mate === 'number'
      ? { scoreMate: pv.mate * sign }
      : { scoreCp: Math.round((pv.cp ?? 0) * sign) };
    const built = buildLineFromUcis(fen, ucis, lines.length + 1, score);
    if (built) lines.push(built);
  }
  if (lines.length === 0) return null;
  const primary = lines[0];
  const depth = Math.max(1, Math.floor(data.depth ?? 20));
  return {
    source: 'cloud',
    depth,
    nodes: Math.max(0, Math.round((data.knodes ?? 0) * 1000)),
    stm,
    ...(primary.scoreMate !== undefined ? { scoreMate: primary.scoreMate } : { scoreCp: primary.scoreCp ?? 0 }),
    pvUci: primary.pvUci,
    pvSan: primary.pvSan,
    multiPv: lines,
    label: `Cloud d${depth}`,
  };
}

export async function probeCloudEval(fen: string, multiPv = 3): Promise<CloudLookupResult | null> {
  const key = `cloud:${multiPv}:${fen}`;
  if (cloudMemo.has(key)) return cloudMemo.get(key) ?? null;
  try {
    const parts = fen.split(' ');
    const fetchOne = async (queryFen: string): Promise<Response> => {
      const res = await fetch(
        `${LICHESS_ORIGIN}/api/cloud-eval?fen=${encodeURIComponent(queryFen)}&multiPv=${multiPv}`,
        { mode: 'cors', credentials: 'omit', signal: AbortSignal.timeout(3500) },
      );
      if (res.status === 404 && parts[3] !== '-') {
        const retryParts = parts.slice();
        retryParts[3] = '-';
        const retryFen = retryParts.join(' ');
        if (retryFen !== queryFen) {
          return fetch(
            `${LICHESS_ORIGIN}/api/cloud-eval?fen=${encodeURIComponent(retryFen)}&multiPv=${multiPv}`,
            { mode: 'cors', credentials: 'omit', signal: AbortSignal.timeout(3500) },
          );
        }
      }
      return res;
    };
    const res = await fetchOne(fen);
    if (res.status === 404) {
      memoSet(key, null);
      return null;
    }
    if (!res.ok) return null;
    const data = (await res.json()) as {
      depth?: number;
      knodes?: number;
      pvs?: Array<{ moves: string; cp?: number; mate?: number }>;
    };
    const result = parseCloudEvalPayload(fen, data, multiPv);
    if (!result) return null;
    memoSet(key, result);
    return result;
  } catch {
    return null;
  }
}

export async function probeInstantCache(fen: string, multiPv = 3): Promise<CloudLookupResult | null> {
  if (isTablebasePosition(fen)) {
    const tb = await probeTablebase(fen);
    if (tb) return tb;
  }
  return probeCloudEval(fen, multiPv);
}
