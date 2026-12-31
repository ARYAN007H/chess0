/**
 * Curated Interactive Chess Academy (`src/engine/lessons.ts`)
 * + Coach Move Explanation re-exports.
 *
 * 5 focused, 100% handcrafted courses (23 lessons) covering opening principles,
 * checkmate geometry, core tactical motifs, positional strategy, and essential
 * endgames — zero auto-generated filler and zero answer spoilers in prompts.
 */

import type { Position } from './position';
import type { MultiPvLine } from './search';
import { describeCoachSuggestion as describeCoachSuggestionImpl } from './coach';

export { describePlayedMoveCoach } from './coach';

export type LessonTrack = 'Beginner' | 'Intermediate' | 'Advanced' | 'Master';

export type LessonCategory =
  | 'Foundations'
  | 'Opening Theory'
  | 'Tactical Vision'
  | 'Positional Strategy'
  | 'King Attack'
  | 'Endgame Mastery';

export interface LessonStep {
  title: string;
  fen: string;
  prompt: string;
  correctUci: string[];
  coachTip: string;
  successNote: string;
}

export interface AcademyModule {
  id: string;
  category: LessonCategory;
  title: string;
  difficulty: LessonTrack;
  summary: string;
  steps: LessonStep[];
}

export const ACADEMY_MODULES: AcademyModule[] = [
  {
    id: 'course-01-foundations',
    category: 'Foundations',
    title: '1. Opening Principles & King Safety',
    difficulty: 'Beginner',
    summary: 'Stake a central claim, develop minor pieces with tempo, castle early, and punish premature queen raids.',
    steps: [
      {
        title: '1. Claiming the Center',
        fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
        prompt: 'Start the game by fighting directly for the central squares and opening lines for your pieces.',
        correctUci: ['e2e4', 'd2d4'],
        coachTip: 'Push either your king pawn or queen pawn two squares into the center.',
        successNote: 'Strong opening move — central pawns control key enemy squares and free your bishop and queen.',
      },
      {
        title: '2. Developing with Tempo',
        fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
        prompt: 'Bring out a kingside minor piece that develops toward the center while immediately threatening Black’s pawn.',
        correctUci: ['g1f3'],
        coachTip: 'Your kingside knight can jump to a natural square that attacks e5 at the same time.',
        successNote: '2. Nf3 develops actively and forces Black to spend a tempo defending e5.',
      },
      {
        title: '3. Defending by Developing',
        fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
        prompt: 'White attacks your e5 pawn. Protect it cleanly while bringing a new piece into the game.',
        correctUci: ['b8c6'],
        coachTip: 'Avoid passive pawn pushes like ...f6; use your queenside knight to defend e5.',
        successNote: '2...Nc6 defends e5 naturally while adding control over the central d4 square.',
      },
      {
        title: '4. Tucking the King Away',
        fen: 'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4',
        prompt: 'Your kingside is clear. Secure your king and connect your rook toward the center in one move.',
        correctUci: ['e1g1'],
        coachTip: 'Castle kingside before the center opens up.',
        successNote: 'Castling safeguards your king behind three pawns and activates the f1 rook.',
      },
      {
        title: '5. Refuting Early Queen Raids',
        fen: 'r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3',
        prompt: 'White threatens immediate checkmate on f7. Neutralize the threat without blundering your e5 pawn.',
        correctUci: ['g7g6', 'd8e7'],
        coachTip: 'Do not play ...Nf6 (that allows Qxf7#). Block the queen’s path to f7 cleanly.',
        successNote: 'Well defended — you stopped the mate threat and can chase the exposed white queen next.',
      },
    ],
  },
  {
    id: 'course-02-checkmates',
    category: 'Tactical Vision',
    title: '2. Essential Checkmate Patterns',
    difficulty: 'Beginner',
    summary: 'Internalize five foundational mating nets that decide real games: Back-Rank, Damiano, Epaulette, Arabian, and Anastasia.',
    steps: [
      {
        title: '1. The Back-Rank Corridor',
        fen: '6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1',
        prompt: 'Black’s king is sealed behind three untouched pawns. Deliver checkmate in one.',
        correctUci: ['d1d8'],
        coachTip: 'Use the open file to invade the eighth rank.',
        successNote: 'Rd8# — always create luft before trading into rook endgames.',
      },
      {
        title: '2. Damiano’s Pawn Wedge',
        fen: '5r1k/5ppp/6P1/7Q/8/8/8/6K1 w - - 0 1',
        prompt: 'Your advanced pawn controls the key square right in front of Black’s king. Finish the attack.',
        correctUci: ['h5h7'],
        coachTip: 'The g6 pawn protects h7, making a direct queen strike unstoppable.',
        successNote: 'Qxh7# — a pawn on the sixth rank turns the queen into a lethal close-range finisher.',
      },
      {
        title: '3. Epaulette Mate',
        fen: '3rkr2/8/2N5/2Q5/8/8/6PP/6K1 w - - 0 1',
        prompt: 'Black’s own rooks block both lateral escape squares. Find the supported queen checkmate.',
        correctUci: ['c5e7'],
        coachTip: 'Your knight already guards the square directly in front of the black king.',
        successNote: 'Qe7# — friendly pieces flanking a king often become its prison walls.',
      },
      {
        title: '4. The Arabian Mate',
        fen: 'r6k/1R6/pp3N1p/8/8/8/5PPP/6K1 w - - 0 1',
        prompt: 'Coordinate your rook and knight to trap the cornered king.',
        correctUci: ['b7h7'],
        coachTip: 'The f6 knight covers both g8 and h7 simultaneously.',
        successNote: 'Rh7# — the knight and rook form a self-contained mating pair in any corner.',
      },
      {
        title: '5. Anastasia’s Mate',
        fen: '8/pp2N2k/6p1/8/3R4/2B5/5PPP/5K2 w - - 0 1',
        prompt: 'Your knight seals the g-file escape squares. Bring the heavy piece into the mating net.',
        correctUci: ['d4h4'],
        coachTip: 'Slide the rook to the edge file to check along the side of the board.',
        successNote: 'Rh4# — Anastasia’s pattern uses a knight on the 7th rank plus a rook down the edge file.',
      },
    ],
  },
  {
    id: 'course-03-tactics',
    category: 'Tactical Vision',
    title: '3. Core Tactical Weapons',
    difficulty: 'Intermediate',
    summary: 'Win decisive material with forks, absolute pins, skewers, back-rank deflections, and discovered checks.',
    steps: [
      {
        title: '1. The Royal Fork',
        fen: '4k3/1q3ppp/8/5N2/8/8/5PPP/6K1 w - - 0 1',
        prompt: 'Spot the knight jump that attacks Black’s king and queen at the same time.',
        correctUci: ['f5d6'],
        coachTip: 'Look for a safe central square a knight’s leap from both e8 and b7.',
        successNote: 'Nd6+! The king must move out of check, leaving the b7 queen completely undefended.',
      },
      {
        title: '2. The Absolute Pin',
        fen: '4k3/5ppp/4q3/8/8/2B5/5PPP/R5K1 w - - 0 1',
        prompt: 'Black’s queen stands directly in front of its king. Pin it to win material.',
        correctUci: ['a1e1'],
        coachTip: 'Your c3 bishop already defends the key file entry square on the first rank.',
        successNote: 'Re1! Because the king sits behind the queen, Black cannot save it without losing material.',
      },
      {
        title: '3. The Rank Skewer',
        fen: '8/5ppp/2k2q2/8/8/8/R4PPP/6K1 w - - 0 1',
        prompt: 'Black’s king and queen share the sixth rank. Drive the king aside to win the queen behind it.',
        correctUci: ['a2a6'],
        coachTip: 'Check the king along the sixth rank from a safe square.',
        successNote: 'Ra6+! A skewer is an inverted pin: the higher-value king must move, exposing the queen.',
      },
      {
        title: '4. Deflection Sacrifice',
        fen: 'r2r2k1/5ppp/8/3Q4/8/8/5PPP/3R2K1 w - - 0 1',
        prompt: 'Black’s back rank looks defended, but one rook is overloaded. Break the defense by force.',
        correctUci: ['d5d8'],
        coachTip: 'Sacrifice your queen on d8 to drag the a8 rook away from its post.',
        successNote: 'Qxd8+! After Rxd8, White finishes immediately with Rxd8#.',
      },
      {
        title: '5. Discovered Check',
        fen: '4k3/q2p1ppp/8/4B3/8/8/5PPP/4R1K1 w - - 0 1',
        prompt: 'Your rook and bishop line up against Black’s king. Move the bishop to unleash a discovered check that wins the queen.',
        correctUci: ['e5d4'],
        coachTip: 'Step the bishop onto the diagonal that attacks the a7 queen while exposing the e-file check.',
        successNote: 'Bd4+! Black must answer the rook check, and the d7 pawn stops ...Qe7, leaving the queen lost.',
      },
    ],
  },
  {
    id: 'course-04-strategy',
    category: 'Positional Strategy',
    title: '4. Positional Strategy & Pawn Structure',
    difficulty: 'Intermediate',
    summary: 'Outplay opponents without waiting for blunders: permanent outposts, open files, 7th-rank invasions, and pawn breakthroughs.',
    steps: [
      {
        title: '1. Planting a Central Outpost',
        fen: 'r2qk2r/ppp2ppp/2np1n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 6',
        prompt: 'Black’s pawn structure left a permanent hole in the center. Occupy it with a minor piece.',
        correctUci: ['c3d5'],
        coachTip: 'No black pawn can ever attack d5 — leap your queenside knight straight into the hole.',
        successNote: 'Nd5! A well-supported central knight dominates both wings and cramps Black’s position.',
      },
      {
        title: '2. Seizing the Open File',
        fen: 'r5k1/ppp1pppp/8/8/8/8/PPP1PPPP/R5K1 w - - 0 1',
        prompt: 'There is only one open file on the board. Claim it immediately before Black can contest it.',
        correctUci: ['a1d1'],
        coachTip: 'Rooks belong on open files — move your rook onto the vacant d-file.',
        successNote: 'Rd1! Controlling the sole open file sets up an invasion onto the seventh or eighth rank.',
      },
      {
        title: '3. Invading the Seventh Rank',
        fen: '6k1/ppp2pp1/7p/8/8/8/PPP2PPP/3R2K1 w - - 0 1',
        prompt: 'Black created luft on h6, so back-rank mate is gone. Find the most active square for your rook.',
        correctUci: ['d1d7'],
        coachTip: 'A rook on the seventh rank attacks enemy pawns from behind and cuts off the king.',
        successNote: 'Rd7! The seventh-rank rook immediately pressures c7 and ties Black down to passive defense.',
      },
      {
        title: '4. The 3-vs-3 Pawn Breakthrough',
        fen: 'k7/5ppp/8/5PPP/8/8/8/K7 w - - 0 1',
        prompt: 'Both kings are far away. Sacrifice a pawn to force an unstoppable passed pawn.',
        correctUci: ['g5g6'],
        coachTip: 'Push the middle pawn first — whichever way Black captures, you break through on the opposite wing.',
        successNote: 'g6! After ...hxg6 comes f6! (and after ...fxg6 comes h6!), guaranteeing promotion.',
      },
    ],
  },
  {
    id: 'course-05-endgames',
    category: 'Endgame Mastery',
    title: '5. Essential Endgame Technique',
    difficulty: 'Advanced',
    summary: 'Convert winning endgames and save difficult ones: key squares, the Rule of the Square, the Lucena Bridge, and the Philidor Defense.',
    steps: [
      {
        title: '1. King Leads the Pawn',
        fen: '4k3/8/8/8/4P3/4K3/8/8 w - - 0 1',
        prompt: 'Advance to seize key squares in front of your passed pawn so promotion cannot be stopped.',
        correctUci: ['e3d4', 'e3f4'],
        coachTip: 'Never push the pawn ahead of your king here — walk your king onto the fourth rank first.',
        successNote: 'Leading with the king keeps control of the promotion squares and wins cleanly.',
      },
      {
        title: '2. Rule of the Square',
        fen: '7k/8/8/p7/5K2/8/8/8 w - - 0 1',
        prompt: 'Black’s a-pawn threatens to sprint to a1. Step into its promotion square to catch it in time.',
        correctUci: ['f4e4', 'f4e5', 'f4e3'],
        coachTip: 'Draw a square from a5 to a1 and across to the e-file — step onto the e-file now.',
        successNote: 'Entering the square guarantees your king intercepts the pawn before it can queen.',
      },
      {
        title: '3. The Lucena Bridge',
        fen: '1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1',
        prompt: 'Your king is trapped in front of the b7 pawn. Prepare the winning bridge maneuver with your rook.',
        correctUci: ['c1c4'],
        coachTip: 'Lift your rook to the fourth rank so it can later shield your king from vertical checks.',
        successNote: 'Rc4! Once your king steps out to b7 and c6, the fourth-rank rook blocks the final check.',
      },
      {
        title: '4. The Philidor Third-Rank Defense',
        fen: '4k3/R7/8/4K3/4P3/8/1r6/8 b - - 0 1',
        prompt: 'As Black, stop White’s king from ever advancing to the sixth rank to force a theoretical draw.',
        correctUci: ['b2b6'],
        coachTip: 'Place your rook on Black’s third rank (the sixth rank) to build an impenetrable barrier.',
        successNote: 'Rb6! Until White pushes e5, the white king cannot cross; once e5 is played, switch to back-rank checks.',
      },
    ],
  },
];

export const TOTAL_ACADEMY_LESSONS: number = ACADEMY_MODULES.reduce(
  (sum, mod) => sum + mod.steps.length,
  0,
);

export function describeCoachSuggestion(
  pos: Position,
  line: MultiPvLine,
  runnerUp?: MultiPvLine,
): string {
  return describeCoachSuggestionImpl(pos, line, runnerUp);
}
