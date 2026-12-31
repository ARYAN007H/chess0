/**
 * UCI protocol adapter: plug Chess0 into fastchess / cutechess / chess GUIs.
 *
 *   bun run scripts/uci.ts [--nnue public/nnue-v1.bin | --no-nnue]
 */

import { existsSync, readFileSync } from 'node:fs';
import * as readline from 'node:readline';
import { Engine } from '../src/engine/engine';
import { clearEvalCaches, setEvalOverride } from '../src/engine/evalV3';
import { clearNnue, evalNnueWhitePov, loadNnueWeights } from '../src/engine/nnue';

const argv = process.argv.slice(2);
const noNnueFlag = argv.includes('--no-nnue');
const nnueFlagIdx = argv.indexOf('--nnue');
let evalFile = nnueFlagIdx >= 0 && argv[nnueFlagIdx + 1] ? argv[nnueFlagIdx + 1] : 'public/nnue-v1.bin';
let useNnue = !noNnueFlag;

function applyNnueConfig(): void {
  clearEvalCaches();
  if (!useNnue) {
    setEvalOverride(null);
    clearNnue();
    return;
  }
  if (evalFile && existsSync(evalFile)) {
    loadNnueWeights(readFileSync(evalFile));
    setEvalOverride(evalNnueWhitePov);
  } else {
    setEvalOverride(null);
    clearNnue();
  }
}

applyNnueConfig();
const engine = new Engine();

const rl = readline.createInterface({ input: process.stdin, terminal: false });

function infoLine(
  depth: number,
  seldepth: number,
  nodes: number,
  timeMs: number,
  scoreStr: string,
  pvUci: string[],
): string {
  const nps = Math.round(nodes / (Math.max(1, timeMs) / 1000));
  return `info depth ${depth} seldepth ${seldepth} multipv 1 score ${scoreStr} nodes ${nodes} nps ${nps} time ${Math.round(timeMs)} pv ${pvUci.join(' ')}`;
}

function scoreUci(info: { scoreCp?: number; scoreMate?: number }): string {
  if (info.scoreMate !== undefined) return `mate ${info.scoreMate}`;
  return `cp ${info.scoreCp ?? 0}`;
}

interface GoParams {
  depth?: number;
  movetime?: number;
  wtime?: number;
  btime?: number;
  winc?: number;
  binc?: number;
  movestogo?: number;
  infinite?: boolean;
}

function planTime(p: GoParams): number | undefined {
  if (p.movetime !== undefined) return Math.max(10, p.movetime);
  const myTime = engine.stm === 0 ? p.wtime : p.btime;
  const myInc = engine.stm === 0 ? p.winc : p.binc;
  if (myTime === undefined) return undefined;
  const overhead = 25;
  const safeMax = Math.max(10, myTime - overhead);
  const movesDiv = p.movestogo && p.movestogo > 0 ? Math.min(p.movestogo + 2, 40) : 35;
  const base = myTime / movesDiv + (myInc ?? 0) * 0.75;
  return Math.max(10, Math.min(Math.round(base), Math.round(myTime * 0.4), safeMax));
}

rl.on('line', (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  const [cmd, ...args] = trimmed.split(/\s+/);

  switch (cmd) {
    case 'uci':
      console.log('id name Chess0 v3');
      console.log('id author Chess0 project');
      console.log('option name Hash type spin default 48 min 48 max 48');
      console.log(`option name UseNNUE type check default ${useNnue ? 'true' : 'false'}`);
      console.log(`option name EvalFile type string default ${evalFile}`);
      console.log('uciok');
      break;

    case 'setoption': {
      const nameIdx = args.indexOf('name');
      const valIdx = args.indexOf('value');
      if (nameIdx >= 0 && valIdx > nameIdx) {
        const optName = args.slice(nameIdx + 1, valIdx).join(' ').toLowerCase();
        const optVal = args.slice(valIdx + 1).join(' ');
        if (optName === 'usennue') {
          useNnue = optVal.toLowerCase() === 'true';
          applyNnueConfig();
        } else if (optName === 'evalfile') {
          evalFile = optVal;
          applyNnueConfig();
        }
      }
      break;
    }

    case 'isready':
      console.log('readyok');
      break;

    case 'ucinewgame':
      clearEvalCaches();
      engine.reset();
      break;

    case 'position': {
      let rest: string[] = [];
      if (args[0] === 'startpos') {
        engine.reset();
        rest = args.slice(1);
      } else if (args[0] === 'fen') {
        const fenEnd = args.findIndex((a, i) => i > 0 && a === 'moves');
        const fenArgs = fenEnd === -1 ? args.slice(1) : args.slice(1, fenEnd);
        engine.reset(fenArgs.join(' '));
        rest = fenEnd === -1 ? [] : args.slice(fenEnd);
      }
      const movesIdx = rest.indexOf('moves');
      if (movesIdx !== -1) {
        for (const uci of rest.slice(movesIdx + 1)) {
          if (engine.applyUci(uci) === null) {
            console.error(`info string illegal move in position: ${uci}`);
            break;
          }
        }
      }
      break;
    }

    case 'go': {
      const p: GoParams = {};
      for (let i = 0; i < args.length; i++) {
        switch (args[i]) {
          case 'depth': p.depth = parseInt(args[++i], 10); break;
          case 'movetime': p.movetime = parseInt(args[++i], 10); break;
          case 'wtime': p.wtime = parseInt(args[++i], 10); break;
          case 'btime': p.btime = parseInt(args[++i], 10); break;
          case 'winc': p.winc = parseInt(args[++i], 10); break;
          case 'binc': p.binc = parseInt(args[++i], 10); break;
          case 'movestogo': p.movestogo = parseInt(args[++i], 10); break;
          case 'infinite': p.infinite = true; break;
        }
      }
      const limits: { depth?: number; movetime?: number; variant: 'v3' } = { variant: 'v3' };
      if (p.depth !== undefined) limits.depth = p.depth;
      const movetime = planTime(p);
      if (p.depth === undefined) {
        limits.movetime = p.infinite ? 9500 : movetime ?? 6500;
      }
      const result = engine.search(limits, (info) => {
        console.log(infoLine(info.depth, info.seldepth, info.nodes, info.timeMs, scoreUci(info), info.pvUci));
      });
      console.log(`bestmove ${result.bestMoveUci || '(none)'}`);
      break;
    }

    case 'stop':
      break;

    case 'quit':
      process.exit(0);
      break;

    default:
      break;
  }
});
