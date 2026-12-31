import { useEffect, useState } from 'react';
import type { CoachSuggestion, EnginePanelInfo, Side } from '../useChessGame';
import type { MultiPvLine } from '../engine/search';
import type { EngineBackend } from '../engine/rustWasm';

const BACKEND_LABELS: Record<EngineBackend, string> = {
  'rust-wasm-simd': 'Rust WASM SIMD',
  'rust-wasm-scalar': 'Rust WASM',
  typescript: 'TypeScript',
};

interface EngineRuntime {
  backend: EngineBackend;
  nnue: boolean;
}

function readEngineRuntime(): EngineRuntime {
  if (typeof window === 'undefined') return { backend: 'typescript', nnue: false };
  const hooks = window as unknown as {
    __chess0Nnue?: boolean;
    __chess0Backend?: EngineBackend;
  };
  return {
    backend: hooks.__chess0Backend ?? 'typescript',
    nnue: Boolean(hooks.__chess0Nnue),
  };
}

function useEngineRuntime(): EngineRuntime {
  const [runtime, setRuntime] = useState<EngineRuntime>(readEngineRuntime);
  useEffect(() => {
    const onBackend = (event: Event) => {
      const detail = (event as CustomEvent<{ active?: boolean; backend?: EngineBackend }>).detail;
      if (detail) {
        setRuntime({ backend: detail.backend ?? 'typescript', nnue: Boolean(detail.active) });
      } else {
        setRuntime(readEngineRuntime());
      }
    };
    window.addEventListener('chess0:backend', onBackend);
    setRuntime(readEngineRuntime());
    return () => window.removeEventListener('chess0:backend', onBackend);
  }, []);
  return runtime;
}

interface EngineInfoProps {
  info: EnginePanelInfo;
  coachSuggestions?: CoachSuggestion[];
  isLearnMode?: boolean;
  thinkingSide: Side | null;
  stmSide: Side;
  canPlayMove: boolean;
  showMultiPvArrows: boolean;
  onToggleArrows: (show: boolean) => void;
  onPlayUciMove: (uci: string) => void;
  onAnalyzeDeeper: () => void;
}

function fmtCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

function formatLineScore(
  line: { scoreCp?: number; scoreMate?: number },
  stmSide: Side,
): { text: string; positive: boolean } {
  const sign = stmSide === 'white' ? 1 : -1;
  if (line.scoreMate !== undefined) {
    const m = line.scoreMate * sign;
    return { text: `${m > 0 ? '+' : '−'}M${Math.abs(m)}`, positive: m >= 0 };
  }
  const cp = (line.scoreCp ?? 0) * sign;
  return {
    text: `${cp > 0 ? '+' : cp < 0 ? '−' : ''}${(Math.abs(cp) / 100).toFixed(2)}`,
    positive: cp >= 0,
  };
}

const RANK_ACCENTS: Record<number, { rail: string; dot: string; label: string }> = {
  1: { rail: '#e59a38', dot: 'bg-accent', label: 'Primary' },
  2: { rail: '#38bdf8', dot: 'bg-sky-400', label: 'Alt #2' },
  3: { rail: '#a78bfa', dot: 'bg-violet-400', label: 'Alt #3' },
};

export function EngineInfo({
  info,
  coachSuggestions = [],
  isLearnMode = false,
  thinkingSide,
  stmSide,
  canPlayMove,
  showMultiPvArrows,
  onToggleArrows,
  onPlayUciMove,
  onAnalyzeDeeper,
}: EngineInfoProps) {
  const runtime = useEngineRuntime();
  const lines: MultiPvLine[] =
    info.multiPv.length > 0
      ? info.multiPv
      : info.pvSan.length > 0
        ? [
            {
              rank: 1,
              move: 0,
              scoreCp: info.scoreCp,
              scoreMate: info.scoreMate,
              pvSan: info.pvSan,
              pvUci: info.pvUci,
              uci: info.pvUci[0] ?? '',
              san: info.pvSan[0] ?? '',
              selected: true,
            },
          ]
        : [];

  return (
    <div className="panel-sunken space-y-2.5 p-3">
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-line pb-2">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <h3 className="font-mono text-2xs font-extrabold tracking-widest text-ink uppercase">
              {isLearnMode ? 'Candidate Lines · 3-PV' : 'Engine · 3-Line Multi-PV'}
            </h3>
            {(thinkingSide !== null || info.thinking) && (
              <span className="animate-thinking font-mono text-2xs font-bold text-accent-text">
                searching…
              </span>
            )}
          </div>
          <p className="mt-0.5 font-mono text-2xs tabular-nums text-ink-3">
            Depth {info.depth}
            {info.seldepth > info.depth ? `/${info.seldepth}` : ''} ·{' '}
            {info.nodes > 0 ? `${fmtCount(info.nodes)} nodes` : 'ready'}
            {info.nps > 0 ? ` · ${fmtCount(info.nps)} n/s` : ''}
          </p>
          <div className="mt-1.5 flex flex-wrap items-center gap-1">
            <span className="rounded-[4px] border border-line bg-surface px-1.5 py-0.5 font-mono text-2xs font-bold text-ink-2">
              {BACKEND_LABELS[runtime.backend]}
            </span>
            <span
              className={`rounded-[4px] border px-1.5 py-0.5 font-mono text-2xs font-bold ${
                runtime.nnue
                  ? 'border-accent/40 bg-accent/15 text-accent-text'
                  : 'border-line bg-surface text-ink-3'
              }`}
            >
              NNUE {runtime.nnue ? 'On' : 'Off'}
            </span>
            {info.sourceLabel && (
              <span className="rounded-[4px] border border-sky-500/40 bg-sky-500/10 px-1.5 py-0.5 font-mono text-2xs font-bold text-sky-600 dark:text-sky-400">
                {info.sourceLabel}
              </span>
            )}
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={() => onToggleArrows(!showMultiPvArrows)}
            title="Toggle 3-line candidate arrows on the board"
            className={`rounded-[5px] px-2 py-1 font-mono text-2xs font-bold transition ${
              showMultiPvArrows
                ? 'border border-accent/50 bg-accent/15 text-accent-text'
                : 'border border-line bg-raised text-ink-2'
            }`}
          >
            {showMultiPvArrows ? 'Arrows' : 'No Arrows'}
          </button>
          <button
            type="button"
            onClick={onAnalyzeDeeper}
            title="Run deep 3-line search on this position"
            className="rounded-[5px] border border-line bg-raised px-2 py-1 font-mono text-2xs font-bold text-ink-2 transition hover:border-accent hover:text-ink"
          >
            Deep Scan
          </button>
        </div>
      </div>

      <div className="space-y-1.5">
        {[1, 2, 3].map((rank) => {
          const line = lines.find((l) => l.rank === rank);
          const coachSug = coachSuggestions.find((c) => c.rank === rank);
          const accent = RANK_ACCENTS[rank];
          if (!line) {
            return (
              <div
                key={rank}
                className="flex items-center justify-between rounded-md border border-dashed border-line px-2.5 py-2 text-xs text-ink-3"
              >
                <span className="font-mono text-2xs">PV #{rank}</span>
                <span className="font-mono text-2xs">Evaluating…</span>
              </div>
            );
          }

          const score = formatLineScore(line, stmSide);
          const isBest = rank === 1;

          return (
            <div
              key={rank}
              className={`rounded-md border px-2.5 py-2 transition ${
                isBest ? 'border-accent/40 bg-accent/[0.08]' : 'border-line bg-surface'
              }`}
              style={{ borderLeftWidth: '2.5px', borderLeftColor: accent.rail }}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${accent.dot}`} />
                  {line.san && (
                    <span className="font-mono text-xs font-black text-ink">{line.san}</span>
                  )}
                  <span
                    className={`rounded-[3px] px-1.5 py-0.5 font-mono text-2xs font-bold tabular-nums ${
                      score.positive
                        ? 'border border-line bg-sunken text-ink'
                        : 'bg-ink text-bg'
                    }`}
                  >
                    {score.text}
                  </span>
                  <span className="truncate font-mono text-2xs font-semibold text-ink-3">
                    {accent.label}
                  </span>
                </div>

                {canPlayMove && line.uci && (
                  <button
                    type="button"
                    onClick={() => onPlayUciMove(line.uci)}
                    className="btn-primary shrink-0 px-2 py-0.5 font-mono text-2xs"
                  >
                    Play {line.san}
                  </button>
                )}
              </div>

              {coachSug?.explanation && (
                <p className="mt-1 text-xs leading-snug text-ink-2">{coachSug.explanation}</p>
              )}

              <div className="mt-1 truncate font-mono text-2xs text-ink-3">
                {line.pvSan.slice(0, 8).join(' ')}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
