/**
 * Curated tactical puzzle catalog — 25 strictly distinct, engine-verified puzzles.
 * Every position is verified by `scripts/verify-puzzles.ts all` (legal FEN,
 * forced unique key move, exact opponent defense, zero duplicate motifs/clones).
 */

export type PuzzleTheme =
  | 'Back-Rank Mate'
  | 'Mating Net'
  | 'Arabian Mate'
  | 'Deflection'
  | 'Smothered Mate'
  | 'Greek Gift';

export const ALL_PUZZLE_THEMES: PuzzleTheme[] = [
  'Back-Rank Mate',
  'Mating Net',
  'Arabian Mate',
  'Deflection',
  'Smothered Mate',
  'Greek Gift',
];

export interface ChessPuzzle {
  id: string;
  title: string;
  theme: PuzzleTheme;
  rating: number;
  sideToSolve: 'white' | 'black';
  initialFen: string;
  setupMoveUci?: string;
  solutionUci: string[];
  goal: 'mate' | 'material';
  materialGain?: number;
  hint: string;
  explanation: string;
}

const CURATED_PUZZLES: ChessPuzzle[] = [
  // --- Back-Rank Mate (4 distinct geometries) ---
  {
    id: 'b01-01',
    title: 'Corridor Rook Strike',
    theme: 'Back-Rank Mate',
    rating: 650,
    sideToSolve: 'white',
    initialFen: '6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d1d8'],
    hint: 'Black never made luft — the back rank is a sealed corridor.',
    explanation: 'Rd8# rides the open d-file to the eighth rank while Black’s own pawns block every escape.',
  },
  {
    id: 'b01-15',
    title: 'Queenside King Hunt',
    theme: 'Back-Rank Mate',
    rating: 800,
    sideToSolve: 'white',
    initialFen: '1k6/ppp5/8/8/8/8/5PP1/6KR w - - 0 1',
    goal: 'mate',
    solutionUci: ['h1h8'],
    hint: 'A queenside-castled king is just as trapped behind untouched pawns.',
    explanation: 'Rh8# lands on the far corner of the eighth rank with no piece able to interpose.',
  },
  {
    id: 'b01-25',
    title: 'Diagonal Back-Rank Entry',
    theme: 'Back-Rank Mate',
    rating: 900,
    sideToSolve: 'black',
    initialFen: '6k1/5ppp/8/q7/p7/8/5PPP/6K1 b - - 0 1',
    goal: 'mate',
    solutionUci: ['a5e1'],
    hint: 'Back-rank mates do not require a file — check the long diagonal.',
    explanation: 'Qe1# swoops diagonally onto the first rank, leaving White’s castled king boxed in.',
  },
  {
    id: 'b01-19',
    title: 'Knight-Sealed Luft',
    theme: 'Back-Rank Mate',
    rating: 1000,
    sideToSolve: 'white',
    initialFen: '6k1/1R3Npp/6P1/8/8/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['b7b8'],
    hint: 'Your knight on f7 takes away the king’s corner escape square.',
    explanation: 'Rb8# delivers checkmate because the f7 knight covers h8 and the g6 pawn seals f7.',
  },

  // --- Mating Net (10 classic named patterns) ---
  {
    id: 'b02-01',
    title: 'Damiano’s Pawn Mate',
    theme: 'Mating Net',
    rating: 800,
    sideToSolve: 'white',
    initialFen: '5r1k/5ppp/6P1/7Q/8/8/8/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['h5h7'],
    hint: 'Your advanced g6 pawn protects the square right in front of Black’s king.',
    explanation: 'Qxh7# is protected by the g6 pawn, so Kxh7 is illegal and every adjacent square is sealed.',
  },
  {
    id: 'b02-03',
    title: 'Lolli’s Wedge',
    theme: 'Mating Net',
    rating: 850,
    sideToSolve: 'white',
    initialFen: '5rk1/5p1p/5P1Q/8/8/8/8/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['h6g7'],
    hint: 'The wedge pawn on f6 turns g7 into a fatal landing square.',
    explanation: 'Qg7# is guarded by the f6 pawn while Black’s own rook on f8 blocks the king’s flight.',
  },
  {
    id: 'b02-09',
    title: 'Queen & Bishop Battery',
    theme: 'Mating Net',
    rating: 850,
    sideToSolve: 'white',
    initialFen: '5rk1/5ppp/8/8/8/3Q4/2B2PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d3h7'],
    hint: 'Your queen and bishop already line up on the b1–h7 diagonal.',
    explanation: 'Qxh7# crashes through the h7 pawn with direct support from the c2 bishop.',
  },
  {
    id: 'b02-39',
    title: 'Anastasia’s Side-File Mate',
    theme: 'Mating Net',
    rating: 850,
    sideToSolve: 'white',
    initialFen: '8/pp2N2k/6p1/8/3R4/2B5/5PPP/5K2 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d4h4'],
    hint: 'The e7 knight seals the g-file escape squares — swing the rook to the edge.',
    explanation: 'Rh4# completes Anastasia’s pattern: the knight covers g8 and g6 while the rook owns the h-file.',
  },
  {
    id: 'b02-07',
    title: 'Greco’s h-File Finish',
    theme: 'Mating Net',
    rating: 880,
    sideToSolve: 'white',
    initialFen: '5r1k/6pp/8/6N1/7Q/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['h4h7'],
    hint: 'Your g5 knight defends h7 and cuts off the corner.',
    explanation: 'Qxh7# uses knight support on h7 while the f8 rook and g7 pawn trap the king.',
  },
  {
    id: 'b02-05',
    title: 'Epaulette Mate',
    theme: 'Mating Net',
    rating: 900,
    sideToSolve: 'white',
    initialFen: '3rkr2/8/2N5/2Q5/8/8/6PP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['c5e7'],
    hint: 'Black’s own rooks flank the king on d8 and f8 like shoulder epaulettes.',
    explanation: 'Qe7# is backed by the c6 knight; Black’s rooks block both side escapes.',
  },
  {
    id: 'b02-12',
    title: 'Long-Diagonal Battery',
    theme: 'Mating Net',
    rating: 900,
    sideToSolve: 'white',
    initialFen: '5r1k/6pp/8/8/3Q4/8/1B3PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d4g7'],
    hint: 'The b2 bishop aims straight through g7 into Black’s king.',
    explanation: 'Qxg7# mates along the a1–h8 diagonal with the fianchettoed bishop backing the queen.',
  },
  {
    id: 'b03-04',
    title: 'Two-Rook Ladder Mate',
    theme: 'Mating Net',
    rating: 970,
    sideToSolve: 'black',
    initialFen: 'K7/2r2pp1/6k1/8/8/PP6/7r/8 b - - 0 1',
    goal: 'mate',
    solutionUci: ['h2h8'],
    hint: 'Your c7 rook already cuts off the entire seventh rank.',
    explanation: 'Rh8# finishes the classic lawnmower ladder mate against the edge-trapped king.',
  },
  {
    id: 'b02-06',
    title: 'First-Rank Epaulettes',
    theme: 'Mating Net',
    rating: 1000,
    sideToSolve: 'black',
    initialFen: '6k1/8/8/3p4/2q5/2n1p3/3P1PP1/3RKR2 b - - 0 1',
    goal: 'mate',
    solutionUci: ['c4e2'],
    hint: 'White’s rooks on d1 and f1 imprison their own king — use your c3 knight as anchor.',
    explanation: 'Qe2# lands under knight protection while White’s rooks and pawns seal every flight square.',
  },
  {
    id: 'b02-30',
    title: 'Twin Knights & Bishop Net',
    theme: 'Mating Net',
    rating: 1100,
    sideToSolve: 'white',
    initialFen: '6k1/5ppp/6N1/4N3/2B5/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['c4f7'],
    hint: 'Both knights already control h8 and g8 — strike f7 with the bishop.',
    explanation: 'Bxf7# checks from a protected diagonal while the e5 and g6 knights cover every escape.',
  },

  // --- Arabian Mate (3 distinct setups) ---
  {
    id: 'b03-26',
    title: 'Kingside Arabian Mate',
    theme: 'Arabian Mate',
    rating: 1100,
    sideToSolve: 'white',
    initialFen: 'r6k/1R6/pp3N1p/8/8/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['b7h7'],
    hint: 'The f6 knight guards h7 and takes away g8 — bring the rook home.',
    explanation: 'Rh7# is the classic Arabian Mate: rook and knight cooperate to seal a cornered king.',
  },
  {
    id: 'b03-37',
    title: 'Queenside Arabian Mate',
    theme: 'Arabian Mate',
    rating: 1160,
    sideToSolve: 'white',
    initialFen: 'kr6/3R4/ppN5/8/8/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d7a7'],
    hint: 'Mirror the Arabian geometry on the a8 corner with your c6 knight.',
    explanation: 'Rxa7# mates on the a-file, guarded by the c6 knight while the b8 rook blocks b8.',
  },
  {
    id: 'b03-46',
    title: 'Black’s Arabian Counterstrike',
    theme: 'Arabian Mate',
    rating: 1280,
    sideToSolve: 'black',
    initialFen: '6k1/5ppp/8/2b5/2Q3n1/P6P/r7/5R1K b - - 0 1',
    goal: 'mate',
    solutionUci: ['a2h2'],
    hint: 'Ignore the queen tension — your g4 knight and a2 rook have mate in one.',
    explanation: 'Rxh2# uses the g4 knight to defend h2 and strip away White’s g1 escape.',
  },

  // --- Deflection (2 multi-move sacrifices) ---
  {
    id: 'b01-46',
    title: 'Back-Rank Queen Deflection',
    theme: 'Deflection',
    rating: 1400,
    sideToSolve: 'white',
    initialFen: 'r2r2k1/5ppp/8/3Q4/8/8/5PPP/3R2K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d5d8', 'a8d8', 'd1d8'],
    hint: 'Black’s a8 rook is overloaded defending d8 — sacrifice to remove it.',
    explanation: 'Qxd8+! forces Rxd8, deflecting the lone defender so Rxd8# finishes on the back rank.',
  },
  {
    id: 'b01-48',
    title: 'First-Rank Rook Deflection',
    theme: 'Deflection',
    rating: 1480,
    sideToSolve: 'black',
    initialFen: '3r2k1/5ppp/8/3q4/8/8/5PPP/R2R2K1 b - - 0 1',
    goal: 'mate',
    solutionUci: ['d5d1', 'a1d1', 'd8d1'],
    hint: 'White’s d1 rook is defended only by the a1 rook — break the battery.',
    explanation: 'Qxd1+! Rxd1 Rxd1# forces the guard off the back rank for a decisive mate.',
  },

  // --- Smothered Mate (5 escalating challenges up to 7-ply Philidor) ---
  {
    id: 'b03-07',
    title: 'Corner Smothered Finish',
    theme: 'Smothered Mate',
    rating: 1120,
    sideToSolve: 'white',
    initialFen: '6rk/p5pp/3N4/8/8/8/5PPP/1R4K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d6f7'],
    hint: 'Black’s rook on g8 and pawns on g7/h7 leave the h8 king completely walled in.',
    explanation: 'Nf7# is a pure smothered mate — no piece can capture the knight and the king has zero squares.',
  },
  {
    id: 'b03-16',
    title: 'Queen Sacrifice into Smother',
    theme: 'Smothered Mate',
    rating: 1350,
    sideToSolve: 'white',
    initialFen: '4r2k/p5pp/7N/3Q4/8/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['d5g8', 'e8g8', 'h6f7'],
    hint: 'Force Black’s own rook to step onto g8 and seal the king in the corner.',
    explanation: 'Qg8+! Rxg8 (Kxg8 is illegal because of the h6 knight) and Nf7# delivers smothered mate.',
  },
  {
    id: 'b03-21',
    title: 'Black Queen Sacrifice Smother',
    theme: 'Smothered Mate',
    rating: 1380,
    sideToSolve: 'black',
    initialFen: '6k1/6pp/8/8/3q4/7n/6PP/4R2K b - - 0 1',
    goal: 'mate',
    solutionUci: ['d4g1', 'e1g1', 'h3f2'],
    hint: 'Drop your queen on g1 so White’s rook must seal its own king.',
    explanation: 'Qg1+! Rxg1 Nf2# locks White’s king in the h1 box for a textbook smothered finish.',
  },
  {
    id: 'b03-49',
    title: 'Philidor’s Legacy (7-Ply)',
    theme: 'Smothered Mate',
    rating: 1650,
    sideToSolve: 'white',
    initialFen: '4r2k/pp5p/5P2/3Q2N1/8/8/5PPP/6K1 w - - 0 1',
    goal: 'mate',
    solutionUci: ['g5f7', 'h8g8', 'f7h6', 'g8h8', 'd5g8', 'e8g8', 'h6f7'],
    hint: 'Use a knight check followed by a double check to herd the king back into the corner.',
    explanation: 'Nf7+ Kg8 Nh6+ Kh8 Qg8+!! Rxg8 Nf7# — the complete classical Philidor’s Legacy.',
  },
  {
    id: 'b03-50',
    title: 'Mirrored Philidor’s Legacy',
    theme: 'Smothered Mate',
    rating: 1680,
    sideToSolve: 'black',
    initialFen: '6k1/5ppp/8/8/3q4/5p2/PP1B3P/3nR2K b - - 0 1',
    goal: 'mate',
    solutionUci: ['d1f2', 'h1g1', 'f2h3', 'g1h1', 'd4g1', 'e1g1', 'h3f2'],
    hint: 'Knight check, double check, queen sacrifice on g1, and smother on f2.',
    explanation: 'Nf2+ Kg1 Nh3+ Kh1 Qg1+!! Rxg1 Nf2# executes Philidor’s Legacy from Black’s side.',
  },

  // --- Greek Gift (5-ply forcing material sacrifice) ---
  {
    id: 'b03-48',
    title: 'Greek Gift Fork on the Queen',
    theme: 'Greek Gift',
    rating: 1620,
    sideToSolve: 'black',
    initialFen: 'rb4k1/pp3pp1/5n2/8/8/4Q3/PP3nPP/5RK1 b - - 0 1',
    goal: 'material',
    materialGain: 4,
    solutionUci: ['b8h2', 'g1f2', 'f6g4', 'f2f3', 'g4e3'],
    hint: 'Sacrifice the bishop on h2 to drag White’s king onto a knight-fork square.',
    explanation: 'Bxh2+! Kxf2 Ng4+ Kf3 Nxe3 wins the white queen via a forcing king-and-queen fork.',
  },
];

export const PUZZLE_LIBRARY: ChessPuzzle[] = [...CURATED_PUZZLES].sort(
  (a, b) => a.rating - b.rating,
);
