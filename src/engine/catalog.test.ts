import test from 'node:test';
import assert from 'node:assert/strict';
import { ALL_PUZZLE_THEMES, PUZZLE_LIBRARY } from './puzzles';
import { ACADEMY_MODULES, TOTAL_ACADEMY_LESSONS, describeCoachSuggestion } from './lessons';
import { Engine, START_FEN } from './engine';
import { parseCloudEvalPayload } from './cloudCache';
import { supportsWasmSimd128 } from './rustWasm';
import { chessNotationToSpeech } from '../coachTts';
import { materialStatus } from '../components/PlayerCard';

test('PUZZLE_LIBRARY contains curated, distinct, verified legal tactical puzzles', () => {
  assert.ok(PUZZLE_LIBRARY.length >= 20, `Expected >= 20 curated puzzles, got ${PUZZLE_LIBRARY.length}`);

  const seenIds = new Set<string>();
  const seenFens = new Set<string>();
  const activeThemes = new Set<string>();

  for (const puz of PUZZLE_LIBRARY) {
    assert.ok(!seenIds.has(puz.id), `Duplicate puzzle id ${puz.id}`);
    seenIds.add(puz.id);
    assert.ok(!seenFens.has(puz.initialFen), `Duplicate puzzle FEN in ${puz.id}`);
    seenFens.add(puz.initialFen);
    activeThemes.add(puz.theme);

    const eng = new Engine();
    eng.reset(puz.initialFen);
    if (puz.setupMoveUci) {
      const sm = eng.uciToMove(puz.setupMoveUci);
      assert.ok(sm !== null, `Puzzle ${puz.id} setupMoveUci ${puz.setupMoveUci} illegal`);
      eng.applyMove(sm);
    }
    for (const solUci of puz.solutionUci) {
      const m = eng.uciToMove(solUci);
      assert.ok(
        m !== null,
        `Puzzle ${puz.id} (${puz.title}) solution move ${solUci} illegal in FEN ${eng.fen()}`,
      );
      eng.applyMove(m);
    }
  }

  for (const theme of ALL_PUZZLE_THEMES) {
    assert.ok(activeThemes.has(theme), `Theme "${theme}" in ALL_PUZZLE_THEMES has zero puzzles`);
  }
});

test('ACADEMY_MODULES exposes handcrafted, verified legal interactive lessons with zero empty courses', () => {
  assert.ok(ACADEMY_MODULES.length >= 5, `Expected >= 5 courses, got ${ACADEMY_MODULES.length}`);
  assert.ok(TOTAL_ACADEMY_LESSONS >= 20, `Expected >= 20 lessons, got ${TOTAL_ACADEMY_LESSONS}`);

  for (const mod of ACADEMY_MODULES) {
    assert.ok(mod.steps.length >= 4, `Module ${mod.id} has too few steps (${mod.steps.length})`);
    for (const step of mod.steps) {
      assert.ok(step.correctUci.length > 0, `Academy ${mod.id} (${step.title}) has no correctUci`);
      for (const uci of step.correctUci) {
        const eng = new Engine();
        eng.reset(step.fen);
        const m = eng.uciToMove(uci);
        assert.ok(
          m !== null,
          `Academy ${mod.id} (${step.title}) move ${uci} illegal in FEN ${step.fen}`,
        );
      }
    }
  }
});

test('chessNotationToSpeech translates algebraic moves into spoken English', () => {
  assert.equal(chessNotationToSpeech('O-O'), 'castles kingside');
  assert.equal(chessNotationToSpeech('Nxf7+'), 'Knight takes f7, check');
  assert.equal(chessNotationToSpeech('Qxd8#'), 'Queen takes d8, checkmate');
});

test('describeCoachSuggestion explains classical opening moves and tactical motifs', () => {
  const eng = new Engine();
  const e4Move = eng.uciToMove('e2e4')!;
  const e4Note = describeCoachSuggestion(eng.pos, {
    rank: 1,
    move: e4Move,
    uci: 'e2e4',
    san: 'e4',
    scoreCp: 35,
    pvUci: ['e2e4', 'e7e5'],
    pvSan: ['e4', 'e5'],
    selected: true,
  });
  assert.ok(e4Note.includes('d5 & f5'), `Unexpected e4 explanation: ${e4Note}`);
});

test('materialStatus computes clean net material imbalance instead of missing starting pieces', () => {
  const eng = new Engine();
  eng.reset('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1');
  const mat = materialStatus(eng.pieceCounts());
  assert.deepEqual(mat.whiteCaptured, [4]);
  assert.deepEqual(mat.blackCaptured, []);
  assert.equal(mat.whiteDiff, 5);
});

test('supportsWasmSimd128 validates the shipped WebAssembly SIMD128 probe', () => {
  assert.equal(supportsWasmSimd128(), true);
});

test('parseCloudEvalPayload parses Lichess cloud evals and normalizes Chess960 castling', () => {
  const start = parseCloudEvalPayload(START_FEN, {
    knodes: 695524,
    depth: 75,
    pvs: [
      {
        moves: 'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 e1h1 d7d6',
        cp: 19,
      },
      {
        moves: 'd2d4 g8f6 g1f3 e7e6 c2c4 d7d5 b1c3 f8b4 d1a4 b8c6',
        cp: 15,
      },
      {
        moves: 'g1f3 d7d5 d2d4 e7e6 c2c4 g8f6 b1c3 f8b4 d1a4 b8c6',
        cp: 14,
      },
    ],
  });
  assert.ok(start);
  assert.equal(start.depth, 75);
  assert.equal(start.label, 'Cloud d75');
  assert.ok(start.pvSan.includes('O-O'), `Expected O-O in ${start.pvSan.join(' ')}`);

  const e4e6Fen = 'rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2';
  const e4e6 = parseCloudEvalPayload(e4e6Fen, {
    knodes: 3761421,
    depth: 55,
    pvs: [
      {
        moves: 'd2d4 d7d5 b1c3 g8f6 e4e5 f6d7 f2f4 c7c5 g1f3 b8c6',
        cp: 47,
      },
      {
        moves: 'b1c3 c7c5 g1f3 a7a6 d2d4 c5d4 f3d4 b7b5 f1d3 c8b7',
        cp: 46,
      },
      {
        moves: 'g1f3 d7d5 e4e5 c7c5 c2c3 d5d4 b1a3 b8c6 f1d3 f7f5',
        cp: 22,
      },
    ],
  });
  assert.ok(e4e6);
  assert.equal(e4e6.depth, 55);
  assert.equal(e4e6.label, 'Cloud d55');
  assert.equal(e4e6.multiPv.length, 3);
  assert.deepEqual(e4e6.multiPv.map((line) => line.san), ['d4', 'Nc3', 'Nf3']);
});
