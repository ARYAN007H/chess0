/**
 * Chess.com-style coach commentary for Learn Mode and Game Review.
 *
 * Explanations are derived from the board after the candidate move: checks,
 * captures, hanging pieces, forks, pins, discovered attacks, promotion,
 * castling, and opening-book context. Search scores stay in the Multi-PV
 * line; this module only turns that line into a human reason.
 */

import type { Position } from './position';
import { makeMove, unmakeMove } from './position';
import { inCheck, isSquareAttacked } from './movegen';
import {
  BISHOP,
  KING,
  KNIGHT,
  PAWN,
  QUEEN,
  ROOK,
  moveCaptured,
  moveFrom,
  movePromo,
  moveTo,
  squareName,
} from './types';
import { probeBookV3 } from './bookV3';
import type { MultiPvLine } from './search';

const PIECE_NAME = ['', 'pawn', 'knight', 'bishop', 'rook', 'queen', 'king'];
const PIECE_VALUE = [0, 1, 3, 3, 5, 9, 99];

const ROOT_COACH_NOTES: Record<string, string> = {
  e2e4: "King's Pawn Opening — claims d5 & f5 and opens diagonals for the queen and light-squared bishop.",
  d2d4: "Queen's Pawn Opening — stakes a protected central pawn on d4 and frees the dark-squared bishop.",
  g1f3: 'Réti / Zukertort — develops the knight to f3, its best central post, while keeping the pawns flexible.',
  c2c4: 'English Opening — fights for d5 from the flank and prepares a fianchetto.',
};

const KNIGHT_OFFSETS = [33, 31, 18, 14, -33, -31, -18, -14];
const BISHOP_DIRS = [15, 17, -15, -17];
const ROOK_DIRS = [16, 1, -16, -1];

function absPiece(piece: number): number {
  return piece < 0 ? -piece : piece;
}

function enemyOf(piece: number, stm: number): boolean {
  return stm === 0 ? piece < 0 : piece > 0;
}

function attacksFrom(pos: Position, from: number, target: number): boolean {
  const piece = pos.board[from];
  if (piece === 0) return false;
  const type = absPiece(piece);
  const df = (target & 7) - (from & 7);
  const dr = (target >> 4) - (from >> 4);

  if (type === PAWN) {
    const dir = piece > 0 ? 1 : -1;
    return dr === dir && (df === 1 || df === -1);
  }
  if (type === KNIGHT) {
    const delta = target - from;
    return KNIGHT_OFFSETS.includes(delta);
  }
  if (type === KING) {
    return Math.abs(df) <= 1 && Math.abs(dr) <= 1 && (df !== 0 || dr !== 0);
  }

  const dirs =
    type === BISHOP ? BISHOP_DIRS : type === ROOK ? ROOK_DIRS : [...BISHOP_DIRS, ...ROOK_DIRS];
  const step =
    df === 0
      ? dr > 0
        ? 16
        : -16
      : dr === 0
        ? df > 0
          ? 1
          : -1
        : Math.abs(df) === Math.abs(dr)
          ? (dr > 0 ? 16 : -16) + (df > 0 ? 1 : -1)
          : 0;
  if (step === 0 || !dirs.includes(step)) return false;
  let sq = from + step;
  while ((sq & 0x88) === 0) {
    if (sq === target) return true;
    if (pos.board[sq] !== 0) return false;
    sq += step;
  }
  return false;
}

function attackedEnemyPiecesFor(
  pos: Position,
  from: number,
  mover: 0 | 1,
): { sq: number; type: number }[] {
  const hits: { sq: number; type: number }[] = [];
  for (let sq = 0; sq < 128; sq++) {
    if (sq & 0x88) continue;
    const piece = pos.board[sq];
    if (piece === 0 || !enemyOf(piece, mover)) continue;
    if (attacksFrom(pos, from, sq)) hits.push({ sq, type: absPiece(piece) });
  }
  return hits;
}

function hangingEnemyPieces(pos: Position, mover: 0 | 1): { sq: number; type: number }[] {
  const them = (mover ^ 1) as 0 | 1;
  const hanging: { sq: number; type: number }[] = [];
  for (let sq = 0; sq < 128; sq++) {
    if (sq & 0x88) continue;
    const piece = pos.board[sq];
    if (piece === 0 || !enemyOf(piece, mover)) continue;
    const type = absPiece(piece);
    if (type === KING) continue;
    if (isSquareAttacked(pos, sq, mover) && !isSquareAttacked(pos, sq, them)) {
      hanging.push({ sq, type });
    }
  }
  return hanging;
}

function findPin(pos: Position, from: number, mover: 0 | 1): string | null {
  const piece = pos.board[from];
  const type = absPiece(piece);
  if (type !== BISHOP && type !== ROOK && type !== QUEEN) return null;
  const enemyKing = pos.kingSq[mover ^ 1];
  const dirs =
    type === BISHOP ? BISHOP_DIRS : type === ROOK ? ROOK_DIRS : [...BISHOP_DIRS, ...ROOK_DIRS];

  for (const dir of dirs) {
    let sq = from + dir;
    let pinnedSq = -1;
    let pinnedType = 0;
    while ((sq & 0x88) === 0) {
      const occupant = pos.board[sq];
      if (occupant !== 0) {
        if (!enemyOf(occupant, mover)) break;
        if (pinnedSq < 0) {
          pinnedSq = sq;
          pinnedType = absPiece(occupant);
        } else if (sq === enemyKing && pinnedType !== KING) {
          return `pins the ${PIECE_NAME[pinnedType]} on ${squareName(pinnedSq)} to the king`;
        } else {
          break;
        }
      }
      sq += dir;
    }
  }
  return null;
}

function scoreLeadText(line: MultiPvLine, second?: MultiPvLine): string | null {
  if (line.scoreMate !== undefined && line.scoreMate > 0) {
    return `Forces checkmate in ${line.scoreMate} ${line.scoreMate === 1 ? 'move' : 'moves'}.`;
  }
  if (line.scoreCp === undefined || second?.scoreCp === undefined) return null;
  const gap = line.scoreCp - second.scoreCp;
  if (gap >= 150) return 'This is clearly stronger than the next candidate.';
  if (gap >= 60) return 'This keeps a lasting edge over the alternatives.';
  return null;
}

/**
 * Generates a concise coaching explanation for a candidate move in Learn Mode.
 */
export function describeCoachSuggestion(pos: Position, line: MultiPvLine, runnerUp?: MultiPvLine): string {
  const m = line.move;
  if (!m) return 'Solid positional continuation that keeps the pieces coordinated.';
  const uci = line.uci;
  if (pos.ply === 0 && ROOT_COACH_NOTES[uci]) return ROOT_COACH_NOTES[uci];

  const fromSq = moveFrom(m);
  const toSq = moveTo(m);
  const piece = absPiece(pos.board[fromSq]);
  const captured = moveCaptured(m);
  const promo = movePromo(m);
  const lead = scoreLeadText(line, runnerUp);

  if (line.scoreMate !== undefined && line.scoreMate > 0) {
    return `Forces checkmate in ${line.scoreMate} ${line.scoreMate === 1 ? 'move' : 'moves'}.`;
  }

  const mover = pos.stm;
  makeMove(pos, m);
  const givesCheck = inCheck(pos);
  const movedFrom = toSq;
  const forkHits = attackedEnemyPiecesFor(pos, movedFrom, mover).filter(
    (h) => h.type >= KNIGHT || h.type === KING,
  );
  const valuableFork = forkHits.filter((h) => PIECE_VALUE[h.type] >= 3);
  const hanging = hangingEnemyPieces(pos, mover);
  const pin = findPin(pos, movedFrom, mover);
  unmakeMove(pos, m);

  const followUp = line.pvSan.slice(1, 4).join(' ');
  const suffix = followUp ? ` The main line continues ${followUp}.` : '';

  if (promo !== 0) {
    return givesCheck
      ? `Promotes with check and creates a decisive new piece.${suffix}`
      : `Promotes the passed pawn into a decisive new piece.${suffix}`;
  }

  if (givesCheck && captured !== 0) {
    return `Captures the ${PIECE_NAME[captured] ?? 'piece'} with check, winning time and the initiative.${suffix}`;
  }
  if (givesCheck) {
    return `Gives check and forces the enemy king to react before it can carry out its own plan.${suffix}`;
  }

  if (valuableFork.length >= 2) {
    const names = valuableFork
      .slice(0, 3)
      .map((h) => `${PIECE_NAME[h.type]} on ${squareName(h.sq)}`)
      .join(' and ');
    return `Forks the ${names}. One of those pieces cannot be saved.${suffix}`;
  }

  if (pin) {
    return `The ${PIECE_NAME[piece]} ${pin}.${suffix}`;
  }

  if (captured !== 0) {
    const attackerVal = PIECE_VALUE[piece] ?? 0;
    const victimVal = PIECE_VALUE[captured] ?? 0;
    if (victimVal > attackerVal) {
      return `Wins material by taking the higher-value ${PIECE_NAME[captured]}.${suffix}`;
    }
    return `Captures the opponent's ${PIECE_NAME[captured]} and fights for the key squares around ${squareName(toSq)}.${suffix}`;
  }

  if (hanging.length > 0) {
    const top = hanging.sort((a, b) => PIECE_VALUE[b.type] - PIECE_VALUE[a.type])[0];
    return `Leaves the enemy ${PIECE_NAME[top.type]} on ${squareName(top.sq)} hanging.${suffix}`;
  }

  if (piece === KING && Math.abs((toSq & 7) - (fromSq & 7)) === 2) {
    return 'Castles the king to safety and connects the rooks for the middlegame.';
  }

  const book = probeBookV3(pos).find((b) => b.uci === uci);
  const toFile = toSq & 7;
  const toRank = toSq >> 4;
  if (piece === PAWN && (toFile === 3 || toFile === 4) && (toRank === 3 || toRank === 4)) {
    return book
      ? `Mainline theory (${book.opening}) — claims central space and opens lines for the pieces.`
      : 'Stakes a direct claim in the center and opens lines for the pieces.';
  }

  const fromRank = fromSq >> 4;
  if ((piece === KNIGHT || piece === BISHOP) && (fromRank === 0 || fromRank === 7)) {
    return book
      ? `Developing theory (${book.opening}) — activates the ${PIECE_NAME[piece]} toward the center.`
      : `Develops the ${PIECE_NAME[piece]} off the back rank toward active central squares.`;
  }

  if (piece === ROOK) {
    return `Activates the rook onto a contested file to pressure the opponent.${suffix}`;
  }

  if (book && pos.fullmove <= 10) {
    return `Grandmaster book (${book.eco} ${book.opening}) · ${book.whiteWinPct}% White wins / ${book.drawPct}% draws.`;
  }

  if (lead) return `${lead}${suffix}`;

  return followUp
    ? `Improves piece harmony and prepares ${followUp}.`
    : 'Improves piece coordination and controls key central squares.';
}

export function describePlayedMoveCoach(opts: {
  san: string;
  classification: string;
  bestAlternativeSan?: string;
  explanation?: string;
}): string {
  const { san, classification, bestAlternativeSan, explanation } = opts;
  if (classification === 'blunder') {
    return bestAlternativeSan
      ? `${san} is a blunder. ${bestAlternativeSan} was the move that held the position.`
      : `${san} is a blunder and gives away a decisive part of the position.`;
  }
  if (classification === 'mistake') {
    return bestAlternativeSan
      ? `${san} is a mistake. ${bestAlternativeSan} keeps a much healthier position.`
      : `${san} is a mistake and lets the advantage slip.`;
  }
  if (classification === 'inaccuracy') {
    return bestAlternativeSan
      ? `${san} is playable, but ${bestAlternativeSan} was more accurate.`
      : `${san} is slightly inaccurate.`;
  }
  if (classification === 'brilliant') {
    return `${san} is a brilliant resource — a sacrifice or only-move that seizes the initiative.`;
  }
  if (classification === 'great') {
    return `${san} is a great move: the critical resource in a sharp position.`;
  }
  if (explanation) return `${san}: ${explanation}`;
  return `${san} is ${classification}.`;
}
