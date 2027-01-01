import { useMemo } from 'react';

interface EvalBarProps {
  evalPov: { cp?: number; mate?: number };
  orientation: 'white' | 'black';
  locked?: boolean;
  heightPx?: number;
}

function whiteShare(ev: { cp?: number; mate?: number }): number {
  if (ev.mate !== undefined) return ev.mate > 0 ? 100 : 0;
  const cp = Math.max(-1600, Math.min(1600, ev.cp ?? 0));
  return 100 / (1 + Math.exp(-0.00368 * cp));
}

function label(ev: { cp?: number; mate?: number }): string {
  if (ev.mate !== undefined) return `M${Math.abs(ev.mate)}`;
  const cp = ev.cp ?? 0;
  return (Math.abs(cp) / 100).toFixed(1);
}

export function EvalBar({ evalPov, orientation, locked, heightPx }: EvalBarProps) {
  const share = useMemo(() => (locked ? 50 : whiteShare(evalPov)), [evalPov, locked]);
  const whiteAtBottom = orientation === 'white';
  const whiteAhead = (evalPov.mate !== undefined ? evalPov.mate : (evalPov.cp ?? 0)) >= 0;

  return (
    <div
      className="relative flex w-6 shrink-0 flex-col overflow-hidden rounded-[4px] border border-line-strong bg-[#171a20] select-none"
      style={heightPx ? { height: `${heightPx}px` } : { height: '100%' }}
      title={locked ? 'Evaluation hidden during Competitive / Puzzle play' : undefined}
    >
      <div className={`flex h-full w-full flex-col ${whiteAtBottom ? 'flex-col-reverse' : ''}`}>
        <div
          className="w-full bg-[#eef0f3] transition-[height] duration-500"
          style={{ height: `${share}%`, transitionTimingFunction: 'cubic-bezier(0.22, 1, 0.36, 1)' }}
        />
        <div
          className="w-full flex-1 bg-[#171a20] transition-[height] duration-500"
          style={{ transitionTimingFunction: 'cubic-bezier(0.22, 1, 0.36, 1)' }}
        />
      </div>

      {/* Hairline equality tick */}
      <div className="pointer-events-none absolute inset-x-0 top-1/2 h-px bg-accent/80" />

      {!locked && (
        <span
          className={`pointer-events-none absolute inset-x-0 text-center font-mono text-[10px] font-extrabold tracking-tighter tabular-nums ${
            (whiteAhead && whiteAtBottom) || (!whiteAhead && !whiteAtBottom)
              ? 'bottom-1 text-[#121417]'
              : 'top-1 text-[#f1f3f5]'
          }`}
        >
          {label(evalPov)}
        </span>
      )}
    </div>
  );
}
