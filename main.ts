// Nonogram solver for make.fun nonogram-solver-01.
//
// Strategy: exact line solving (DP over block placements, forward/backward tables) to a
// fixed point, then nested depth-first search. At the root, when line solving leaves a
// moderate number of unknown cells, a probing pass (try each unknown cell both ways and
// keep what both trials agree on / what a contradiction rules out) collapses the puzzle
// before searching. Branching is on a single cell of the most-constrained line (FILLED
// first), with one refinement: a line with exactly two placements is branched on as a
// whole (both placements), which settles that line in one step.
//
// Everything is budgeted by deterministic work (search nodes and probe trials), never by
// the wall clock, so two executions write the same bytes. No dependencies, no randomness.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Puzzle = { width: number; height: number; rows: Clue[]; cols: Clue[] };
type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

// ---------------------------------------------------------------------------
// Puzzle I/O
// ---------------------------------------------------------------------------

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

function lineClue(cells: Int8Array | number[]): Clue {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = p;
  const same = (a: Clue, b: Clue): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver: reusable scratch buffers, no allocation in the hot path.
// ---------------------------------------------------------------------------

class Solver {
  W: number;
  H: number;
  rows: Clue[];
  cols: Clue[];
  maxL: number;
  maxK: number;
  eb: Int32Array;
  fb: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  cntPrev: Int32Array;
  cntCur: Int32Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  lineBuf: Int8Array;
  nodes: number;
  nodeBudget: number;
  probeTrials: number;
  probeBudget: number;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.maxL = Math.max(p.width, p.height);
    let mk = 0;
    for (const r of p.rows) if (r.length > mk) mk = r.length;
    for (const c of p.cols) if (c.length > mk) mk = c.length;
    this.maxK = mk;
    this.eb = new Int32Array(this.maxL + 1);
    this.fb = new Int32Array(this.maxL + 1);
    this.fwd = new Uint8Array((mk + 1) * (this.maxL + 1));
    this.bwd = new Uint8Array((mk + 1) * (this.maxL + 2));
    this.canEmpty = new Uint8Array(this.maxL);
    this.fillMark = new Int32Array(this.maxL + 1);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.cntPrev = new Int32Array(this.maxL + 1);
    this.cntCur = new Int32Array(this.maxL + 1);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    this.lineBuf = new Int8Array(this.maxL);
    this.nodes = 0;
    this.nodeBudget = 0;
    this.probeTrials = 0;
    this.probeBudget = 0;
  }

  // One line solved exactly. Writes the cells every placement agrees on into `out`.
  // Returns false when no placement fits (contradiction).
  solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    const fwd = this.fwd;
    const bwd = this.bwd;
    // Scratch is reused across calls: reset the entries the DP reads but never
    // writes (prefix-sum origins, fwd column 0, bwd column L).
    eb[0] = 0;
    fb[0] = 0;
    for (let j = 1; j <= k; j++) fwd[j * (L + 1)] = 0;
    for (let j = 0; j < k; j++) bwd[j * (L + 2) + L] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => eb[b]! - eb[a]! === 0;
    const noFilled = (a: number, b: number): boolean => fb[b]! - fb[a]! === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    const fillMark = this.fillMark;
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s] = fillMark[s]! + 1;
        fillMark[e] = fillMark[e]! - 1;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Line solving to a fixed point on `grid` (in place), from the dirty lines given.
  lineSolve(grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    const { W, H, rows, cols, rowBuf, rowOut, colBuf, colOut, rowDirty, colDirty } = this;
    rowDirty.set(dirtyRows);
    colDirty.set(dirtyCols);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x]!;
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(rowBuf, rows[y]!, rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = grid[y * W + x]!;
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.solveLine(colBuf, cols[x]!, colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  // Number of placements of a line consistent with its known cells, capped at `cap`.
  countPlacements(line: Int8Array, clue: Clue, cap: number): number {
    const L = line.length;
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => eb[b]! - eb[a]! === 0;
    const noFilled = (a: number, b: number): boolean => fb[b]! - fb[a]! === 0;
    let prev = this.cntPrev;
    let cur = this.cntCur;
    for (let i = 0; i <= L; i++) prev[i] = noFilled(0, i) ? 1 : 0;
    if (k === 0) return prev[L]!;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      cur[0] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? cur[i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += prev[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += prev[s - 1]!;
        }
        cur[i] = v > cap ? cap : v;
      }
      const t = prev;
      prev = cur;
      cur = t;
    }
    return prev[L]!;
  }

  // All placements of a line (up to `limit`), each a full Int8Array of FILLED/EMPTY.
  enumeratePlacements(line: Int8Array, clue: Clue, limit: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const eb = this.eb;
    const fb = this.fb;
    const fwd = this.fwd;
    const bwd = this.bwd;
    eb[0] = 0;
    fb[0] = 0;
    for (let j = 1; j <= k; j++) fwd[j * (L + 1)] = 0;
    for (let j = 0; j < k; j++) bwd[j * (L + 2) + L] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => eb[b]! - eb[a]! === 0;
    const noFilled = (a: number, b: number): boolean => fb[b]! - fb[a]! === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return [];
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    const out: Int8Array[] = [];
    const starts = new Int32Array(k);
    const rec = (j: number, minStart: number, prevEnd: number): void => {
      if (out.length >= limit) return;
      if (j === k) {
        if (!noFilled(prevEnd, L)) return;
        const cells = new Int8Array(L).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          for (let c = starts[b]!; c < starts[b]! + clue[b]!; c++) cells[c] = FILLED;
        }
        out.push(cells);
        return;
      }
      const len = clue[j]!;
      for (let s = minStart; s + len <= L; s++) {
        if (out.length >= limit) return;
        if (!noEmpty(s, s + len)) continue;
        if (!noFilled(prevEnd, s)) continue;
        const e = s + len;
        let right: boolean;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        starts[j] = s;
        rec(j + 1, e + 1, e);
      }
    };
    rec(0, 0, 0);
    return out;
  }

  // One trial: copy the grid, set one cell, line-solve from that cell's row/col.
  private trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.H);
    const dc = new Uint8Array(this.W);
    dr[Math.floor(cell / this.W)] = 1;
    dc[cell % this.W] = 1;
    const st = this.lineSolve(g, dr, dc);
    return { grid: g, status: st };
  }

  // Probing: try each unknown cell both ways; a value that contradicts is ruled out,
  // and cells both trials agree on are set. Repeats until a full pass moves nothing
  // or the probe trial budget is spent. Returns the line-solve status.
  probe(grid: Int8Array): Status {
    const allR = new Uint8Array(this.H).fill(1);
    const allC = new Uint8Array(this.W).fill(1);
    let r = this.lineSolve(grid, allR, allC);
    if (r !== 'stuck') return r;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.probeTrials >= this.probeBudget) return 'stuck';
        this.probeTrials++;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (this.probeTrials >= this.probeBudget) return 'stuck';
        this.probeTrials++;
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const rr = this.lineSolve(grid, allR, allC);
            if (rr !== 'stuck') return rr;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // The unknown cell to branch on: first unknown cell of the line with fewest unknowns.
  private branchCell(grid: Int8Array): number {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Nested depth-first search. `grid` is modified in place; on success it holds a
  // solution. Returns 'solved' | 'dead' (exhausted) | 'budget' (node budget spent).
  search(grid: Int8Array, dirtyRows: Uint8Array, dirtyCols: Uint8Array): Status {
    this.nodes++;
    if (this.nodes > this.nodeBudget) return 'budget';
    const st = this.lineSolve(grid, dirtyRows, dirtyCols);
    if (st === 'solved') return 'solved';
    if (st === 'contradiction') return 'dead';
    const { W, H, rows, cols, lineBuf } = this;
    // Candidate lines: fewest unknowns first; count placements for the top few.
    type Cand = { isRow: boolean; idx: number; unk: number; first: number };
    const cands: Cand[] = [];
    for (let y = 0; y < H; y++) {
      let unk = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          unk++;
          if (first < 0) first = y * W + x;
        }
      }
      if (unk > 0) cands.push({ isRow: true, idx: y, unk, first });
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          unk++;
          if (first < 0) first = y * W + x;
        }
      }
      if (unk > 0) cands.push({ isRow: false, idx: x, unk, first });
    }
    cands.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    // A line with exactly two placements settles that line in one binary branch.
    {
    let two: Cand | null = null;
    for (const c of cands.slice(0, 3)) {
      const len = c.isRow ? W : H;
      for (let i = 0; i < len; i++) lineBuf[i] = c.isRow ? grid[c.idx * W + i]! : grid[i * W + c.idx]!;
      const clue = c.isRow ? rows[c.idx]! : cols[c.idx]!;
      if (this.countPlacements(lineBuf.subarray(0, len), clue, 3) === 2) {
        two = c;
        break;
      }
    }
    if (two !== null) {
      const t: Cand = two;
      const len = t.isRow ? W : H;
      for (let i = 0; i < len; i++) lineBuf[i] = t.isRow ? grid[t.idx * W + i]! : grid[i * W + t.idx]!;
      const clue = t.isRow ? rows[t.idx]! : cols[t.idx]!;
      const placements = this.enumeratePlacements(lineBuf.subarray(0, len), clue, 2);
      for (const pl of placements) {
        const g = grid.slice();
        for (let i = 0; i < len; i++) {
          if (t.isRow) g[t.idx * W + i] = pl[i]!;
          else g[i * W + t.idx] = pl[i]!;
        }
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (t.isRow) {
          dr[t.idx] = 1;
          dc.fill(1);
        } else {
          dc[t.idx] = 1;
          dr.fill(1);
        }
        const r = this.search(g, dr, dc);
        if (r === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (r === 'budget') return 'budget';
      }
      return 'dead';
    }
    }
    // Single-cell branch on the most-constrained line, FILLED first.
    const cell = cands[0]!.first;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[Math.floor(cell / W)] = 1;
      dc[cell % W] = 1;
      const r = this.search(g, dr, dc);
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (r === 'budget') return 'budget';
    }
    return 'dead';
  }
}

// ---------------------------------------------------------------------------
// Driver: solve every instance, smallest first, on a deterministic work budget.
// ---------------------------------------------------------------------------

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (deterministic counts, never the clock). Calibrated so the whole run
// stays well inside the 60s wall on one CPU: the search runs at roughly 10k nodes/s
// on the reference machine, and probing is capped separately.
const TOTAL_NODE_BUDGET = 20000;
const PROBE_BUDGET = 30000;
const PROBE_MAX_UNKNOWN = 2500;

type Job = { id: string; puzzle: Puzzle; cells: number };
const jobs: Job[] = [];
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  jobs.push({ id, puzzle, cells: puzzle.width * puzzle.height });
}
jobs.sort((a, b) => a.cells - b.cells || (a.id < b.id ? -1 : 1));

let nodesLeft = TOTAL_NODE_BUDGET;
let probeLeft = PROBE_BUDGET;
for (let ji = 0; ji < jobs.length; ji++) {
  const job = jobs[ji]!;
  const p = job.puzzle;
  const solver = new Solver(p);
  const grid = new Int8Array(p.width * p.height);
  const remaining = jobs.length - ji;
  // Fair share of the remaining node budget, with a floor for the small puzzles
  // (they solve in tens of nodes) and a cap so one puzzle cannot eat everything.
  const share = Math.floor(nodesLeft / remaining);
  const cap = Math.min(60000, Math.max(4000, share));
  solver.nodeBudget = Math.min(cap, nodesLeft);
  solver.probeBudget = probeLeft;
  solver.probeTrials = 0;
  const allR = new Uint8Array(p.height).fill(1);
  const allC = new Uint8Array(p.width).fill(1);
  let status = solver.lineSolve(grid, allR, allC);
  if (status === 'stuck') {
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown > 0 && unknown <= PROBE_MAX_UNKNOWN && probeLeft > 0) {
      status = solver.probe(grid);
      probeLeft -= solver.probeTrials;
    }
  }
  if (status === 'stuck') {
    solver.nodes = 0;
    const r = solver.search(grid, allR, allC);
    nodesLeft -= solver.nodes;
    status = r === 'solved' ? 'solved' : r;
  }
  if (status !== 'solved') {
    // Keep the partial grid (unknown cells read as '.'); a valid-format answer.
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  }
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), gridText(p, grid));
}
