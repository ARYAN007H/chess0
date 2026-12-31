import { useMemo } from 'react';
import { Chessboard } from 'react-chessboard';
import type { ComponentProps } from 'react';
import type { BoardTheme } from '../useChessGame';
import type { MultiPvLine } from '../engine/search';
import type { MoveAnalysisData } from '../engine/analysis';
import { CLASSIFICATION_META } from '../engine/analysis';

type ArrowList = NonNullable<ComponentProps<typeof Chessboard>['customArrows']>;

interface BoardPanelProps {
  fen: string;
  orientation: 'white' | 'black';
  selected: string | null;
  hintSquare?: string | null;
  legalTargets: Set<string>;
  captureTargets: Set<string>;
  lastMove: { from: string; to: string } | null;
  checkSquare: string | null;
  pvArrow: [string, string] | null;
  multiPv: MultiPvLine[];
  showMultiPvArrows: boolean;
  lastMoveAnalysis?: MoveAnalysisData | null;
  gameId: number;
  boardWidth?: number;
  onSquareClick: (square: string) => void;
  onPieceDrop: (from: string, to: string) => boolean;
  boardTheme: BoardTheme;
}

export const BOARD_PALETTES: Record<
  BoardTheme,
  { label: string; light: string; dark: string; frame: string }
> = {
  slate: {
    label: 'Nordic Slate',
    light: '#e3e2dc',
    dark: '#5b6c7d',
    frame: 'ring-black/15 dark:ring-white/10',
  },
  walnut: {
    label: 'Studio Walnut',
    light: '#eae3d5',
    dark: '#8c6a4a',
    frame: 'ring-stone-900/20 dark:ring-white/10',
  },
  mono: {
    label: 'Graphite',
    light: '#e6e7e9',
    dark: '#676d75',
    frame: 'ring-black/15 dark:ring-white/10',
  },
  arctic: {
    label: 'Glacier',
    light: '#dde6ed',
    dark: '#476174',
    frame: 'ring-sky-950/20 dark:ring-white/10',
  },
};

const SELECTED_STYLE: React.CSSProperties = {
  background: 'rgba(229, 154, 56, 0.42)',
  boxShadow: 'inset 0 0 0 2px rgba(229, 154, 56, 0.92)',
};
const LAST_MOVE_STYLE: React.CSSProperties = {
  background: 'rgba(229, 154, 56, 0.28)',
};
const HINT_SQUARE_STYLE: React.CSSProperties = {
  background: 'rgba(56, 189, 248, 0.38)',
  boxShadow: 'inset 0 0 0 2.5px rgba(56, 189, 248, 0.9)',
};
const CHECK_STYLE: React.CSSProperties = {
  background: 'rgba(220, 38, 38, 0.48)',
  boxShadow: 'inset 0 0 0 2.5px rgba(239, 68, 68, 0.95)',
};

const MULTIPV_COLORS = [
  'rgba(229, 154, 56, 0.92)', // Rank #1 Precision Amber
  'rgba(56, 189, 248, 0.80)', // Rank #2 Ice Cyan
  'rgba(167, 139, 250, 0.76)', // Rank #3 Studio Violet
];

function squareOverlayCoords(
  sq: string,
  orientation: 'white' | 'black',
): { leftPct: number; topPct: number } | null {
  if (sq.length !== 2) return null;
  const file = sq.charCodeAt(0) - 97;
  const rank = sq.charCodeAt(1) - 49;
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return null;
  const col = orientation === 'white' ? file : 7 - file;
  const row = orientation === 'white' ? 7 - rank : rank;
  return { leftPct: col * 12.5, topPct: row * 12.5 };
}

export function BoardPanel(props: BoardPanelProps) {
  const palette = BOARD_PALETTES[props.boardTheme] ?? BOARD_PALETTES.slate;

  const squareStyles = useMemo(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (props.lastMove !== null) {
      styles[props.lastMove.from] = { ...styles[props.lastMove.from], ...LAST_MOVE_STYLE };
      styles[props.lastMove.to] = { ...styles[props.lastMove.to], ...LAST_MOVE_STYLE };
    }
    if (props.hintSquare) {
      styles[props.hintSquare] = { ...styles[props.hintSquare], ...HINT_SQUARE_STYLE };
    }
    if (props.checkSquare !== null) {
      styles[props.checkSquare] = { ...styles[props.checkSquare], ...CHECK_STYLE };
    }
    if (props.selected !== null) {
      styles[props.selected] = { ...styles[props.selected], ...SELECTED_STYLE };
    }
    return styles;
  }, [props.lastMove, props.hintSquare, props.checkSquare, props.selected]);

  const legalOverlays = useMemo(() => {
    const items: Array<{ square: string; capture: boolean; coords: { leftPct: number; topPct: number } }> = [];
    for (const square of props.legalTargets) {
      const coords = squareOverlayCoords(square, props.orientation);
      if (coords) items.push({ square, capture: props.captureTargets.has(square), coords });
    }
    return items;
  }, [props.legalTargets, props.captureTargets, props.orientation]);

  const arrows = useMemo(() => {
    const arr: [string, string, string][] = [];
    const seen = new Set<string>();
    const missedBestUci = props.lastMoveAnalysis?.bestAlternativeUci;
    const cl = props.lastMoveAnalysis?.classification;
    if (missedBestUci && missedBestUci.length >= 4 && (cl === 'inaccuracy' || cl === 'mistake' || cl === 'blunder')) {
      const from = missedBestUci.slice(0, 2);
      const to = missedBestUci.slice(2, 4);
      seen.add(`${from}-${to}`);
      arr.push([from, to, MULTIPV_COLORS[0]]);
    }
    if (props.showMultiPvArrows && props.multiPv.length > 0) {
      const lines = [...props.multiPv].slice(0, 3).reverse();
      for (const line of lines) {
        if (!line.uci || line.uci.length < 4) continue;
        const from = line.uci.slice(0, 2);
        const to = line.uci.slice(2, 4);
        const key = `${from}-${to}`;
        if (seen.has(key)) continue;
        seen.add(key);
        arr.push([from, to, MULTIPV_COLORS[Math.min(line.rank - 1, 2)]]);
      }
    } else if (props.pvArrow !== null) {
      const key = `${props.pvArrow[0]}-${props.pvArrow[1]}`;
      if (!seen.has(key)) arr.push([props.pvArrow[0], props.pvArrow[1], MULTIPV_COLORS[0]]);
    }
    return arr as unknown as ArrowList;
  }, [props.multiPv, props.pvArrow, props.showMultiPvArrows, props.lastMoveAnalysis]);

  const badgeOverlay = useMemo(() => {
    if (!props.lastMove || !props.lastMoveAnalysis) return null;
    const coords = squareOverlayCoords(props.lastMove.to, props.orientation);
    if (!coords) return null;
    return { coords, meta: CLASSIFICATION_META[props.lastMoveAnalysis.classification] };
  }, [props.lastMove, props.lastMoveAnalysis, props.orientation]);

  return (
    <div
      className={`relative overflow-hidden rounded-md shadow-board ring-1 ${palette.frame}`}
      style={props.boardWidth ? { width: `${props.boardWidth}px`, height: `${props.boardWidth}px` } : undefined}
    >
      <Chessboard
        id={`chess0-${props.gameId}`}
        position={props.fen}
        boardWidth={props.boardWidth}
        boardOrientation={props.orientation}
        onSquareClick={(square: string) => props.onSquareClick(square)}
        onPieceDrop={(from: string, to: string) => props.onPieceDrop(from, to)}
        customSquareStyles={squareStyles}
        customArrows={arrows}
        customLightSquareStyle={{ backgroundColor: palette.light }}
        customDarkSquareStyle={{ backgroundColor: palette.dark }}
        customBoardStyle={{ borderRadius: 0 }}
        animationDuration={110}
      />

      {legalOverlays.length > 0 && (
        <div className="pointer-events-none absolute inset-0 z-10">
          {legalOverlays.map(({ square, capture, coords }) => (
            <div
              key={square}
              className="absolute flex items-center justify-center"
              style={{ left: `${coords.leftPct}%`, top: `${coords.topPct}%`, width: '12.5%', height: '12.5%' }}
            >
              {capture ? (
                <span className="absolute inset-[8%] rounded-sm border-2 border-[#0b0d10]/45 ring-1 ring-white/35" />
              ) : (
                <span className="h-[22%] w-[22%] rotate-45 rounded-[2px] bg-[#0b0d10]/35 ring-1 ring-white/30" />
              )}
            </div>
          ))}
        </div>
      )}

      {badgeOverlay !== null && (
        <div
          className="pointer-events-none absolute z-20 flex items-start justify-end p-1"
          style={{ left: `${badgeOverlay.coords.leftPct}%`, top: `${badgeOverlay.coords.topPct}%`, width: '12.5%', height: '12.5%' }}
        >
          <span
            title={`${badgeOverlay.meta.label}: ${badgeOverlay.meta.description}`}
            className="flex h-4 min-w-4 items-center justify-center rounded-[3px] px-1 font-mono text-[9px] font-black text-white shadow-card ring-1 ring-black/30"
            style={{ backgroundColor: badgeOverlay.meta.badgeBg }}
          >
            {badgeOverlay.meta.symbol}
          </span>
        </div>
      )}
    </div>
  );
}
