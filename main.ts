// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Method. Every row/column clue is compiled into a template automaton; a
// line's reachable-state set is carried as a BigInt bitset, so a
// forward/backward reachability pass over a line costs a handful of bigint
// operations per cell and yields, for every cell, whether some valid
// completion of the line fills it and whether some leaves it empty - exactly
// the intersection of all valid line patterns, computed by DP instead of
// enumerating patterns (a random ~50%-density line 70 cells wide has more
// patterns than could ever be listed). Forced cells propagate across rows
// and columns to a fixed point.
//
// Line propagation alone settles almost nothing on these random puzzles, so
// the workhorse is probing: tentatively set an unknown cell, propagate, and
// rule out a value that contradicts; cells both trials agree on are set as
// well. Probing runs to a fixed point, and a depth-first search (branching
// on an unknown cell of the tightest line) probes at every node. Effort is
// bounded by deterministic work budgets across strategy restarts, plus one
// global wall-clock emergency brake so every instance file is always
// written in time.
//
// I/O contract (program/v1): instances are the subdirectories of
// MAKEFUN_INPUT_DIR (default /input), each holding puzzle.txt:
// "<width> <height>", then one clue line per row, then one per column, an
// empty clue written as "0". The answer for instance <id> is
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output), one line per row
// of '#' (filled) and '.' (empty). Output bytes are deterministic: search
// order and budgets are fixed functions of the puzzle, never of the clock
// (the clock only guards the pathological case).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// The whole set shares one 60 s wall in the sandbox; keep an internal brake
// comfortably below it (it also leaves room for process start-up and I/O).
const GLOBAL_BUDGET_MS = 48_000;

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

interface Line {
  n: number;
  cells: Int32Array; // grid indices of this line's cells, in order
  fillMask: bigint; // bit p: a filled cell may be consumed at state p
  gapMask: bigint; // bit p: an empty cell advances the automaton at state p
  stayMask: bigint; // bit p: an empty cell may be consumed without advancing
  acceptBit: bigint; // bit S, the single accepting state
  filledTotal: number; // sum of the clue
  fwd: bigint[]; // scratch, length n+1
  bwd: bigint[]; // scratch, length n+1
  unknowns: number;
  // Deterministic automaton (gap / in-block states) for arrangement
  // counting: every cell string has exactly one path through it.
  states: number;
  transF: Int16Array; // next state on filled, -1 if impossible
  transE: Int16Array; // next state on empty, -1 if impossible
  accept: Uint8Array;
  cntF: Float64Array; // counting scratch (n+1) x states
  cntB: Float64Array;
  total: number; // arrangements consistent with the current grid
  cellFilled: Float64Array; // per cell: arrangements that fill it
}

/** Compile a clue (block lengths, [] for an empty line) into an automaton. */
function buildLine(clue: number[], cells: Int32Array): Line {
  const m = clue.length;
  const S = m === 0 ? 0 : clue.reduce((a, b) => a + b, 0) + (m - 1);
  // Template T[p] for p in 0..S-1: 1 inside a block, 0 for the mandatory
  // single gap between consecutive blocks. States are 0..S (prefix lengths).
  const T = new Uint8Array(S);
  let pos = 0;
  for (let k = 0; k < m; k++) {
    for (let t = 0; t < clue[k]!; t++) T[pos++] = 1;
    if (k < m - 1) T[pos++] = 0;
  }
  let fillMask = 0n;
  let gapMask = 0n;
  let stayMask = 0n;
  for (let p = 0; p < S; p++) {
    if (T[p] === 1) fillMask |= 1n << BigInt(p);
    else gapMask |= 1n << BigInt(p);
  }
  for (let p = 0; p <= S; p++) {
    // An empty cell may be consumed without advancing exactly in gap
    // regions: before the first block, after the last, or adjacent to a
    // mandatory gap cell.
    if (p === 0 || p === S || T[p] === 0 || T[p - 1] === 0) {
      stayMask |= 1n << BigInt(p);
    }
  }
  const n = cells.length;
  // Deterministic automaton: gap[k] = k for k in 0..m (k blocks placed and
  // the separator after block k consumed / not needed); in-block state for
  // block k with t cells placed (1 <= t <= clue[k]) at
  // (m + 1) + prefix[k] + (t - 1). Its transitions are deterministic.
  const prefix: number[] = [0];
  for (let k = 0; k < m; k++) prefix.push(prefix[k]! + clue[k]!);
  const states = m + 1 + prefix[m]!;
  const transF = new Int16Array(states).fill(-1);
  const transE = new Int16Array(states).fill(-1);
  const accept = new Uint8Array(states);
  const inBlock = (k: number, t: number) => m + 1 + prefix[k]! + (t - 1);
  for (let k = 0; k <= m; k++) {
    transE[k] = k; // gap[k] on empty stays in gap[k]
    if (k < m) transF[k] = inBlock(k, 1);
  }
  for (let k = 0; k < m; k++) {
    const len = clue[k]!;
    for (let t = 1; t <= len; t++) {
      const s = inBlock(k, t);
      if (t < len) transF[s] = inBlock(k, t + 1);
      else transE[s] = k + 1; // block complete: empty consumes the separator
    }
  }
  accept[m] = 1; // gap[m]
  if (m > 0) accept[inBlock(m - 1, clue[m - 1]!)] = 1;
  return {
    n,
    cells,
    fillMask,
    gapMask,
    stayMask,
    acceptBit: 1n << BigInt(S),
    filledTotal: clue.reduce((a, b) => a + b, 0),
    fwd: new Array<bigint>(n + 1).fill(0n),
    bwd: new Array<bigint>(n + 1).fill(0n),
    unknowns: n,
    states,
    transF,
    transE,
    accept,
    cntF: new Float64Array((n + 1) * states),
    cntB: new Float64Array((n + 1) * states),
    total: 0,
    cellFilled: new Float64Array(n),
  };
}

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number) as [number, number];
  const clue = (s: string): number[] => {
    const parts = s.split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]!));
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]!));
  return { width, height, rowClues, colClues };
}

type Status = 'solved' | 'stuck' | 'contradiction';

class Solver {
  width: number;
  height: number;
  grid: Int8Array;
  lines: Line[] = []; // rows 0..height-1, then columns height..height+width-1
  lineFilled: Int32Array;
  unknownCount: number;
  trail: number[] = [];
  work = 0; // trials + dfs nodes spent in this attempt
  workBudget = 0;
  deadline = 0;
  aborted = false;
  preferFilledFirst = true;
  probeAtNodes = true; // full probing at every DFS node (strong, costly)
  probeEvery = 1; // probe at nodes whose depth is a multiple of this
  pickConfident = false; // count-DFS cell choice: confident-first vs balanced

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.grid = new Int8Array(p.width * p.height);
    this.unknownCount = p.width * p.height;
    this.lineFilled = new Int32Array(p.height + p.width);
    for (let r = 0; r < p.height; r++) {
      const cells = new Int32Array(p.width);
      for (let c = 0; c < p.width; c++) cells[c] = r * p.width + c;
      this.lines.push(buildLine(p.rowClues[r]!, cells));
    }
    for (let c = 0; c < p.width; c++) {
      const cells = new Int32Array(p.height);
      for (let r = 0; r < p.height; r++) cells[r] = r * p.width + c;
      this.lines.push(buildLine(p.colClues[c]!, cells));
    }
  }

  /**
   * Bitset DP for one line against the current grid. Applies every forced
   * cell through assign(). Returns 1 if anything was assigned, 0 if the
   * line is consistent and forces nothing, -1 on contradiction.
   */
  solveLine(li: number, dirty: Uint8Array, dirtyList: number[]): number {
    const line = this.lines[li]!;
    const { n, cells, fillMask, gapMask, stayMask, acceptBit, fwd, bwd } = line;
    const grid = this.grid;
    fwd[0] = 1n;
    for (let i = 0; i < n; i++) {
      const cell = grid[cells[i]!]!;
      let next = 0n;
      const set = fwd[i]!;
      if (cell !== EMPTY) next |= (set & fillMask) << 1n;
      if (cell !== FILLED) next |= ((set & gapMask) << 1n) | (set & stayMask);
      fwd[i + 1] = next;
      if (next === 0n) return -1;
    }
    if ((fwd[n]! & acceptBit) === 0n) return -1;
    bwd[n] = acceptBit;
    for (let i = n - 1; i >= 0; i--) {
      const cell = grid[cells[i]!]!;
      const next = bwd[i + 1]!;
      let set = 0n;
      if (cell !== EMPTY) set |= (next >> 1n) & fillMask;
      if (cell !== FILLED) set |= ((next >> 1n) & gapMask) | (next & stayMask);
      bwd[i] = set;
    }
    if ((bwd[0]! & 1n) === 0n) return -1;
    let changed = 0;
    for (let i = 0; i < n; i++) {
      const gi = cells[i]!;
      if (grid[gi] !== UNKNOWN) continue;
      const set = fwd[i]!;
      const next = bwd[i + 1]!;
      const canF = (((set & fillMask) << 1n) & next) !== 0n;
      const canE = ((((set & gapMask) << 1n) | (set & stayMask)) & next) !== 0n;
      if (!canF && !canE) return -1;
      if (canF !== canE) {
        this.assign(gi, canF ? FILLED : EMPTY, dirty, dirtyList);
        changed = 1;
      }
    }
    return changed;
  }

  assign(gi: number, v: number, dirty: Uint8Array, dirtyList: number[]): void {
    this.grid[gi] = v;
    this.trail.push(gi);
    this.unknownCount--;
    const r = (gi / this.width) | 0;
    const c = gi % this.width;
    this.lines[r]!.unknowns--;
    this.lines[this.height + c]!.unknowns--;
    if (v === FILLED) {
      this.lineFilled[r]!++;
      this.lineFilled[this.height + c]!++;
    }
    if (!dirty[r]) { dirty[r] = 1; dirtyList.push(r); }
    const ci = this.height + c;
    if (!dirty[ci]) { dirty[ci] = 1; dirtyList.push(ci); }
  }

  /** Propagate a seed set of lines to a fixed point. -1 on contradiction. */
  propagate(seed: number[]): number {
    const dirty = new Uint8Array(this.lines.length);
    const list: number[] = [];
    for (const li of seed) if (!dirty[li]) { dirty[li] = 1; list.push(li); }
    while (list.length > 0) {
      const li = list.pop()!;
      dirty[li] = 0;
      if (this.solveLine(li, dirty, list) < 0) return -1;
    }
    return 0;
  }

  undo(toLength: number): void {
    while (this.trail.length > toLength) {
      const gi = this.trail.pop()!;
      const v = this.grid[gi]!;
      this.grid[gi] = UNKNOWN;
      this.unknownCount++;
      const r = (gi / this.width) | 0;
      const c = gi % this.width;
      this.lines[r]!.unknowns++;
      this.lines[this.height + c]!.unknowns++;
      if (v === FILLED) {
        this.lineFilled[r]!--;
        this.lineFilled[this.height + c]!--;
      }
    }
  }

  /** Set every cell that `snap` knows and the current grid does not. */
  applyDiff(snap: Int8Array): void {
    const dirty = new Uint8Array(this.lines.length);
    const list: number[] = [];
    for (let i = 0; i < snap.length; i++) {
      if (this.grid[i] === UNKNOWN && snap[i] !== UNKNOWN) {
        this.assign(i, snap[i]!, dirty, list);
      }
    }
  }

  /**
   * Tentatively set cell gi to v and propagate. Returns the resulting
   * status and, unless contradictory, a snapshot of the resulting grid.
   * The grid is restored before returning.
   */
  trial(gi: number, v: number): { status: Status; snap: Int8Array | null } {
    const mark = this.trail.length;
    const r = (gi / this.width) | 0;
    const c = gi % this.width;
    const dirty = new Uint8Array(this.lines.length);
    const list: number[] = [];
    this.assign(gi, v, dirty, list);
    const res = this.propagate(list);
    if (res < 0) {
      this.undo(mark);
      return { status: 'contradiction', snap: null };
    }
    const snap = this.grid.slice();
    const status: Status = this.unknownCount === 0 ? 'solved' : 'stuck';
    this.undo(mark);
    return { status, snap };
  }

  /**
   * Probing to a fixed point: every unknown cell is tried both ways; a
   * value that contradicts is ruled out (the other trial's grid is
   * adopted), and cells both trials agree on are set. Assumes the grid is
   * already propagated. Returns the resulting status.
   */
  probe(): Status {
    for (;;) {
      let changed = false;
      for (let gi = 0; gi < this.grid.length; gi++) {
        if (this.grid[gi] !== UNKNOWN) continue;
        if (++this.work > this.workBudget || performance.now() > this.deadline) {
          this.aborted = true;
          return this.unknownCount === 0 ? 'solved' : 'stuck';
        }
        const a = this.trial(gi, FILLED);
        if (a.status === 'solved') {
          this.applyDiff(a.snap!);
          return 'solved';
        }
        const b = this.trial(gi, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          this.applyDiff(b.snap!);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        if (a.status === 'contradiction') {
          this.applyDiff(b.snap!);
          changed = true;
        } else if (b.status === 'contradiction') {
          this.applyDiff(a.snap!);
          changed = true;
        } else {
          // Merge the cells both trials agree on.
          const dirty = new Uint8Array(this.lines.length);
          const list: number[] = [];
          let merged = false;
          for (let i = 0; i < this.grid.length; i++) {
            if (this.grid[i] === UNKNOWN && a.snap![i] !== UNKNOWN && a.snap![i] === b.snap![i]) {
              this.assign(i, a.snap![i]!, dirty, list);
              merged = true;
            }
          }
          if (merged) {
            if (this.propagate(list) < 0) return 'contradiction';
            changed = true;
          }
        }
      }
      if (!changed) return this.unknownCount === 0 ? 'solved' : 'stuck';
    }
  }

  /**
   * Count, for every line, the arrangements consistent with the current
   * grid (deterministic-automaton DP), and for every cell the share of its
   * row's / column's arrangements that fill it. Fills rowFrac / colFrac.
   */
  rowFrac = new Float64Array(0);
  colFrac = new Float64Array(0);
  computeCounts(): void {
    if (this.rowFrac.length !== this.grid.length) {
      this.rowFrac = new Float64Array(this.grid.length);
      this.colFrac = new Float64Array(this.grid.length);
    }
    const grid = this.grid;
    for (const line of this.lines) {
      const { n, states, transF, transE, accept, cntF, cntB, cells } = line;
      cntF.fill(0);
      cntF[0] = 1;
      for (let i = 0; i < n; i++) {
        const cell = grid[cells[i]!]!;
        const off = i * states;
        const noff = (i + 1) * states;
        for (let s = 0; s < states; s++) {
          const v = cntF[off + s]!;
          if (v === 0) continue;
          if (cell !== EMPTY) {
            const t = transF[s]!;
            if (t >= 0) cntF[noff + t] += v;
          }
          if (cell !== FILLED) {
            const t = transE[s]!;
            if (t >= 0) cntF[noff + t] += v;
          }
        }
      }
      cntB.fill(0);
      for (let s = 0; s < states; s++) if (accept[s]) cntB[n * states + s] = 1;
      for (let i = n - 1; i >= 0; i--) {
        const cell = grid[cells[i]!]!;
        const off = i * states;
        const noff = (i + 1) * states;
        for (let s = 0; s < states; s++) {
          let v = 0;
          if (cell !== EMPTY) {
            const t = transF[s]!;
            if (t >= 0) v += cntB[noff + t]!;
          }
          if (cell !== FILLED) {
            const t = transE[s]!;
            if (t >= 0) v += cntB[noff + t]!;
          }
          cntB[off + s] = v;
        }
      }
      let total = 0;
      for (let s = 0; s < states; s++) if (accept[s]) total += cntF[n * states + s]!;
      line.total = total;
      for (let i = 0; i < n; i++) {
        const cell = grid[cells[i]!]!;
        if (cell === FILLED) { line.cellFilled[i] = total; continue; }
        if (cell === EMPTY) { line.cellFilled[i] = 0; continue; }
        let f = 0;
        const off = i * states;
        const noff = (i + 1) * states;
        for (let s = 0; s < states; s++) {
          const v = cntF[off + s]!;
          if (v === 0) continue;
          const t = transF[s]!;
          if (t >= 0) f += v * cntB[noff + t]!;
        }
        line.cellFilled[i] = f;
      }
    }
    for (let li = 0; li < this.lines.length; li++) {
      const line = this.lines[li]!;
      const frac = li < this.height ? this.rowFrac : this.colFrac;
      const total = line.total;
      for (let i = 0; i < line.n; i++) {
        frac[line.cells[i]!] = total > 0 ? line.cellFilled[i]! / total : 0;
      }
    }
  }

  /**
   * DFS guided by arrangement counts: branch on the unknown cell whose
   * filled/empty probabilities (row share x column share) are most
   * balanced, trying the more likely value first.
   */
  dfsCount(): boolean {
    if (this.aborted) return false;
    if (++this.work > this.workBudget) { this.aborted = true; return false; }
    if ((this.work & 255) === 0 && performance.now() > this.deadline) {
      this.aborted = true;
      return false;
    }
    if (this.unknownCount === 0) return true;
    this.computeCounts();
    let best = -1;
    let bestBalance = -1;
    let bestPF = 0.5;
    for (let gi = 0; gi < this.grid.length; gi++) {
      if (this.grid[gi] !== UNKNOWN) continue;
      const pR = this.rowFrac[gi]!;
      const pC = this.colFrac[gi]!;
      const pF = pR * pC;
      const pE = (1 - pR) * (1 - pC);
      // 'balance': branch on the most evenly split cell (most informative).
      // 'confident': fix the most biased cell first (BP-style decimation).
      const balance = this.pickConfident
        ? Math.abs(pF - pE) / (pF + pE + 1e-300)
        : Math.min(pF, pE) / (pF + pE + 1e-300);
      if (balance > bestBalance) { bestBalance = balance; best = gi; bestPF = pF / (pF + pE + 1e-300); }
    }
    if (best === -1) return true;
    const order = bestPF >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (!this.preferFilledFirst) order.reverse();
    for (const v of order) {
      const mark = this.trail.length;
      const r = (best / this.width) | 0;
      const c = best % this.width;
      const dirty = new Uint8Array(this.lines.length);
      const list: number[] = [];
      this.assign(best, v, dirty, list);
      let ok = false;
      if (this.propagate(list) === 0) ok = this.dfsCount();
      if (ok) return true;
      this.undo(mark);
      if (this.aborted) return false;
    }
    return false;
  }

  /** Unknown cell of the line (row or column) with the fewest unknowns. */
  pickCell(): number {
    let bestLine = -1;
    let bestUnknowns = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      const u = this.lines[li]!.unknowns;
      if (u > 0 && u < bestUnknowns) { bestUnknowns = u; bestLine = li; }
    }
    if (bestLine === -1) return -1;
    for (const gi of this.lines[bestLine]!.cells) {
      if (this.grid[gi] === UNKNOWN) return gi;
    }
    return -1;
  }

  dfs(depth = 0): boolean {
    if (this.aborted) return false;
    if (++this.work > this.workBudget) { this.aborted = true; return false; }
    if ((this.work & 1023) === 0 && performance.now() > this.deadline) {
      this.aborted = true;
      return false;
    }
    const cell = this.pickCell();
    if (cell === -1) return true;
    const order = this.preferFilledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const mark = this.trail.length;
      const r = (cell / this.width) | 0;
      const c = cell % this.width;
      const dirty = new Uint8Array(this.lines.length);
      const list: number[] = [];
      this.assign(cell, v, dirty, list);
      let ok = false;
      if (this.propagate(list) === 0) {
        if (this.probeAtNodes && depth % this.probeEvery === 0) {
          const st = this.probe();
          if (st === 'solved') ok = true;
          else if (st === 'stuck' && !this.aborted) ok = this.dfs(depth + 1);
        } else {
          ok = this.dfs(depth + 1);
        }
      }
      if (ok) return true;
      this.undo(mark);
      if (this.aborted) return false;
    }
    return false;
  }

  /**
   * Solve with deterministic attempts (propagation + probing, then DFS
   * probing at every node; restarts vary value order and budgets).
   * Returns the solved grid or null.
   */
  solve(deadline: number, big = false, flip = false): Int8Array | null {
    const allLines = this.lines.map((_, i) => i);
    if (big) {
      // Large tier: probing is nearly powerless (a full root sweep forces
      // ~1 cell in 4,000), so spend the slice on count-guided search.
      const attempts: { budget: number; filledFirst: boolean }[] = [
        { budget: 300_000, filledFirst: !flip },
      ];
      for (const a of attempts) {
        this.undo(0);
        this.work = 0;
        this.aborted = false;
        this.workBudget = a.budget;
        this.deadline = deadline;
        this.preferFilledFirst = a.filledFirst;
        if (this.propagate(allLines) === 0 && this.dfsCount()) {
          return this.grid.slice();
        }
        if (performance.now() > deadline) break;
      }
      return null;
    }
    const attempts: { budget: number; filledFirst: boolean }[] = [
      { budget: 30_000, filledFirst: true },
      { budget: 120_000, filledFirst: false },
      { budget: 600_000, filledFirst: true },
    ];
    for (const a of attempts) {
      this.undo(0);
      this.work = 0;
      this.aborted = false;
      this.workBudget = a.budget;
      this.deadline = deadline;
      this.preferFilledFirst = a.filledFirst;
      if (this.propagate(allLines) === 0) {
        const st = this.probe();
        if (st === 'solved') return this.grid.slice();
        if (st === 'stuck' && !this.aborted && this.dfs()) return this.grid.slice();
      }
      if (performance.now() > deadline) break;
    }
    return null;
  }
}

function gridText(p: Puzzle, grid: Int8Array | null): string {
  const rows: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let s = '';
    for (let c = 0; c < p.width; c++) {
      s += grid && grid[r * p.width + c] === FILLED ? '#' : '.';
    }
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const start = performance.now();
  const deadline = start + GLOBAL_BUDGET_MS;
  const ids = readdirSync(INPUT_DIR).sort();
  const puzzles: { id: string; puzzle: Puzzle }[] = [];
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, puzzle });
    // Always write a format-valid fallback first, so no instance is ever
    // left unanswered even if the wall is hit later.
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, null));
  }
  // Small puzzles first: they solve in milliseconds under deterministic
  // work budgets. Large puzzles (>= 2,500 cells) then share the remaining
  // wall in equal slices, so one hard instance can never starve the rest;
  // a second pass redistributes whatever is left to the still-unsolved.
  const order = puzzles.slice().sort((a, b) =>
    a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);
  const isBig = (p: Puzzle) => p.width * p.height >= 2500;
  const unsolved: { id: string; puzzle: Puzzle }[] = [];
  let bigLeft = order.filter(({ puzzle }) => isBig(puzzle)).length;
  for (const { id, puzzle } of order) {
    const big = isBig(puzzle);
    let slice = deadline;
    if (big) {
      slice = Math.min(deadline, performance.now() + (deadline - performance.now()) / Math.max(1, bigLeft));
      bigLeft--;
    }
    const solver = new Solver(puzzle);
    const solved = solver.solve(slice, big);
    if (solved) {
      writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, solved));
      console.error(`${id} solved (${puzzle.width}x${puzzle.height}) in ${(performance.now() - start).toFixed(0)} ms total`);
    } else {
      unsolved.push({ id, puzzle });
      console.error(`${id} NOT solved in first pass (${puzzle.width}x${puzzle.height})`);
    }
    if (performance.now() > deadline) break;
  }
  let round = 0;
  for (const { id, puzzle } of unsolved) {
    if (performance.now() > deadline) break;
    round++;
    const big = isBig(puzzle);
    const solver = new Solver(puzzle);
    const solved = solver.solve(deadline, big, round % 2 === 1);
    if (solved) {
      writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, solved));
      console.error(`${id} solved on second pass`);
    }
  }
}

if (!process.env.MAKEFUN_NO_MAIN) main();

export { Solver, parsePuzzle };
export type { Puzzle };
