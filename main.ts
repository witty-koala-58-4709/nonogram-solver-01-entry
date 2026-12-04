// Nonogram solver — self-written from scratch.
// Method:
//  1. Exact line solving by dynamic programming (a cell is forced only if
//     every placement consistent with the clues and the known cells agrees on
//     it), iterated to a fixed point over rows and columns (dirty-line
//     worklist).
//  2. Iterated probing: for each unknown cell, try both values with full
//     propagation; a value that contradicts forces the other. Repeats until
//     no cell is forced. This is what cracks the dense random puzzles that
//     line solving alone cannot finish.
//  3. Nested backtracking search (branch on the line with the fewest
//     consistent placements, else on a single cell) for whatever is left.
// Deterministic: fixed orders everywhere and a fixed work budget counted in
// line solves (never the wall clock), so two executions write identical
// bytes. No model calls.
// Input: $MAKEFUN_INPUT_DIR/<id>/puzzle.txt ("W H", then H row-clue lines,
// then W column-clue lines). Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt,
// one line a row, '#' filled, '.' empty. Only mkdirSync + writeFileSync
// touch the output dir.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budget, counted in line solves across the whole set.
// Keeps the run far inside the 60 s wall even if a puzzle turns pathological;
// unsolved puzzles still get a format-valid answer (unknown cells as '.').
let workUnits = 0;
const WORK_LIMIT = 1300000;
const PROBE_LIMIT_PER_PUZZLE = 700000;
const SEARCH_LIMIT_PER_PUZZLE = 30000;
const BRANCH_CAP = 64;

// ---------------------------------------------------------------------------
// Scratch buffers, reused across every line solve of one puzzle so the hot
// path allocates nothing.
// ---------------------------------------------------------------------------
function makeScratch(maxN, maxK) {
  const cells = (maxN + 1) * (maxK + 1);
  return {
    maxN,
    maxK,
    G: new Uint8Array(cells),
    H: new Uint8Array(cells),
    C: new Float64Array(cells),
    canFill: new Uint8Array(maxN),
    canEmpty: new Uint8Array(maxN),
    fillPref: new Int32Array(maxN + 1),
    possFill: new Uint8Array(maxN),
    lineBuf: new Int8Array(maxN),
    forcedBuf: new Int8Array(maxN),
    rowDirty: new Uint8Array(maxN),
    colDirty: new Uint8Array(maxN),
  };
}

// Fill the scratch tables for one line. Returns false when the line is
// inconsistent with its clues and known cells.
function computeTables(S, n, clues, known) {
  const k = clues.length;
  const { G, H, canFill, canEmpty, fillPref } = S;
  const stride = k + 1;
  // The scratch arrays are reused across calls with different strides, so
  // the two cells this call never writes (G[0][j>0], H[n][j<k]) would keep
  // stale values from an earlier line. Zero just those.
  for (let j = 1; j <= k; j++) G[j] = 0;
  for (let j = 0; j < k; j++) H[n * stride + j] = 0;
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] === EMPTY ? 0 : 1;
    canEmpty[i] = known[i] === FILLED ? 0 : 1;
  }
  fillPref[0] = 0;
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i] + canFill[i];
  G[0] = 1;
  for (let i = 1; i <= n; i++) {
    G[i * stride] = G[(i - 1) * stride] && canEmpty[i - 1] ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let v = G[(i - 1) * stride + j] && canEmpty[i - 1] ? 1 : 0;
      if (!v) {
        const len = clues[j - 1];
        if (i >= len && fillPref[i] - fillPref[i - len] === len) {
          if (i - len === 0) {
            if (j - 1 === 0) v = 1;
          } else if (G[(i - len - 1) * stride + (j - 1)] && canEmpty[i - len - 1]) {
            v = 1;
          }
        }
      }
      G[i * stride + j] = v;
    }
  }
  if (!G[n * stride + k]) return false;
  H[n * stride + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    H[i * stride + k] = H[(i + 1) * stride + k] && canEmpty[i] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = H[(i + 1) * stride + j] && canEmpty[i] ? 1 : 0;
      if (!v) {
        const len = clues[j];
        if (i + len <= n && fillPref[i + len] - fillPref[i] === len) {
          if (i + len === n) {
            if (j + 1 === k) v = 1;
          } else if (canEmpty[i + len] && H[(i + len + 1) * stride + (j + 1)]) {
            v = 1;
          }
        }
      }
      H[i * stride + j] = v;
    }
  }
  return true;
}

// Forced cells of a line from the scratch tables. Writes into out, returns
// false on contradiction.
function forcedFromTables(S, n, clues, out) {
  const { G, H, canEmpty, fillPref, possFill } = S;
  const k = clues.length;
  const stride = k + 1;
  possFill.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const len = clues[j];
    for (let s = 0; s + len <= n; s++) {
      if (fillPref[s + len] - fillPref[s] !== len) continue;
      const preOK = s === 0 ? j === 0 : G[(s - 1) * stride + j] && canEmpty[s - 1];
      if (!preOK) continue;
      const e = s + len - 1;
      const sufOK =
        e + 1 === n ? j + 1 === k : canEmpty[e + 1] && H[(e + 2) * stride + (j + 1)];
      if (!sufOK) continue;
      for (let p = s; p <= e; p++) possFill[p] = 1;
    }
  }
  for (let p = 0; p < n; p++) {
    let possEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (G[p * stride + j] && H[(p + 1) * stride + j]) {
        possEmpty = 1;
        break;
      }
    }
    if (possFill[p] && !possEmpty) out[p] = FILLED;
    else if (possEmpty && !possFill[p]) out[p] = EMPTY;
    else if (!possFill[p] && !possEmpty) return false;
    else out[p] = UNKNOWN;
  }
  return true;
}

// One exact line solve into out. Returns false on contradiction.
function solveLineInto(S, n, clues, known, out) {
  workUnits++;
  if (!computeTables(S, n, clues, known)) return false;
  return forcedFromTables(S, n, clues, out);
}

// Number of consistent placements of a line, capped at cap+1.
function countPlacements(S, n, clues, known, cap) {
  const k = clues.length;
  const { C, canFill, canEmpty, fillPref } = S;
  const stride = k + 1;
  for (let j = 1; j <= k; j++) C[j] = 0;
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] === EMPTY ? 0 : 1;
    canEmpty[i] = known[i] === FILLED ? 0 : 1;
  }
  fillPref[0] = 0;
  for (let i = 0; i < n; i++) fillPref[i + 1] = fillPref[i] + canFill[i];
  C[0] = 1;
  for (let i = 1; i <= n; i++) {
    C[i * stride] = C[(i - 1) * stride] && canEmpty[i - 1] ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= k; j++) {
      let v = C[(i - 1) * stride + j] && canEmpty[i - 1] ? C[(i - 1) * stride + j] : 0;
      const len = clues[j - 1];
      if (i >= len && fillPref[i] - fillPref[i - len] === len) {
        if (i - len === 0) {
          if (j - 1 === 0) v += 1;
        } else if (canEmpty[i - len - 1]) {
          v += C[(i - len - 1) * stride + (j - 1)];
        }
      }
      C[i * stride + j] = v > cap ? cap + 1 : v;
    }
  }
  return C[n * stride + k];
}

// Enumerate every consistent placement of a line (caller guarantees the count
// is small). Each placement is an Int8Array of FILLED/EMPTY.
function enumeratePlacements(n, clues, known, limit) {
  const k = clues.length;
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] === EMPTY ? 0 : 1;
    canEmpty[i] = known[i] === FILLED ? 0 : 1;
  }
  const out = [];
  const cur = new Int8Array(n);
  const rec = (pos, j) => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < n; i++) {
        if (!canEmpty[i]) return;
        cur[i] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    const len = clues[j];
    if (pos < n && canEmpty[pos]) {
      cur[pos] = EMPTY;
      rec(pos + 1, j);
    }
    if (pos + len <= n) {
      let ok = true;
      for (let i = pos; i < pos + len; i++) {
        if (!canFill[i]) {
          ok = false;
          break;
        }
      }
      if (ok && (pos + len === n || canEmpty[pos + len])) {
        for (let i = pos; i < pos + len; i++) cur[i] = FILLED;
        if (pos + len < n) cur[pos + len] = EMPTY;
        rec(pos + len + 1, j + 1);
      }
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation with a dirty-line worklist. Mutates grid. Returns
// false on contradiction, true otherwise. seedRow/seedCol name the one cell
// that just changed (a probe): only its row and column start dirty.
// ---------------------------------------------------------------------------
function propagate(S, grid, width, height, rowClues, colClues, seedRow = -1, seedCol = -1) {
  const rowDirty = S.rowDirty;
  const colDirty = S.colDirty;
  const { lineBuf, forcedBuf } = S;
  rowDirty.fill(0, 0, height);
  colDirty.fill(0, 0, width);
  if (seedRow < 0) {
    rowDirty.fill(1, 0, height);
    colDirty.fill(1, 0, width);
  } else {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  let guard = 0;
  for (;;) {
    let anyDirty = false;
    for (let r = 0; r < height; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      anyDirty = true;
      if (++guard > 1000000) return false;
      for (let c = 0; c < width; c++) lineBuf[c] = grid[r * width + c];
      if (!solveLineInto(S, width, rowClues[r], lineBuf, forcedBuf)) return false;
      for (let c = 0; c < width; c++) {
        if (forcedBuf[c] !== UNKNOWN && grid[r * width + c] === UNKNOWN) {
          grid[r * width + c] = forcedBuf[c];
          colDirty[c] = 1;
        }
      }
    }
    for (let c = 0; c < width; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      anyDirty = true;
      if (++guard > 1000000) return false;
      for (let r = 0; r < height; r++) lineBuf[r] = grid[r * width + c];
      if (!solveLineInto(S, height, colClues[c], lineBuf, forcedBuf)) return false;
      for (let r = 0; r < height; r++) {
        if (forcedBuf[r] !== UNKNOWN && grid[r * width + c] === UNKNOWN) {
          grid[r * width + c] = forcedBuf[r];
          rowDirty[r] = 1;
        }
      }
    }
    if (!anyDirty) return true;
  }
}

function countUnknown(grid) {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

// ---------------------------------------------------------------------------
// Iterated probing: try both values of every unknown cell with full
// propagation; a value that contradicts forces the other. Cells are probed
// most-constrained first so forcing cascades early in a round. Repeats until
// a round forces nothing. Returns false when the work budget is spent.
// ---------------------------------------------------------------------------
function probeRounds(S, grid, width, height, rowClues, colClues, deadline) {
  const size = width * height;
  for (let round = 0; round < 200; round++) {
    const rowUnk = new Int32Array(height);
    const colUnk = new Int32Array(width);
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        if (grid[r * width + c] === UNKNOWN) {
          rowUnk[r]++;
          colUnk[c]++;
        }
      }
    }
    const order = [];
    for (let i = 0; i < size; i++) {
      if (grid[i] === UNKNOWN) order.push(i);
    }
    order.sort((a, b) => {
      const sa = rowUnk[(a / width) | 0] + colUnk[a % width];
      const sb = rowUnk[(b / width) | 0] + colUnk[b % width];
      return sa - sb || a - b;
    });
    let forced = 0;
    for (let n = 0; n < order.length; n++) {
      if ((n & 15) === 0 && workUnits > deadline) return false;
      const idx = order[n];
      if (grid[idx] !== UNKNOWN) continue;
      let okF = false;
      let okE = false;
      for (const v of [FILLED, EMPTY]) {
        const g2 = grid.slice();
        g2[idx] = v;
        if (propagate(S, g2, width, height, rowClues, colClues, (idx / width) | 0, idx % width)) {
          if (v === FILLED) okF = true;
          else okE = true;
        }
      }
      if (okF && !okE) {
        grid[idx] = FILLED;
        forced++;
      } else if (okE && !okF) {
        grid[idx] = EMPTY;
        forced++;
      }
    }
    if (!propagate(S, grid, width, height, rowClues, colClues)) return false;
    if (process.env.NONO_DEBUG) {
      console.error(`  [debug] probe round ${round}: forced=${forced} unknown=${countUnknown(grid)} work=${workUnits}`);
    }
    if (forced === 0) return true;
    if (countUnknown(grid) === 0) return true;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Search: propagate, then branch on the line with the fewest placements.
// Returns a solved grid or null (budget spent / no solution under the budget).
// ---------------------------------------------------------------------------
function search(S, grid, width, height, rowClues, colClues, nodes, deadline) {
  if (workUnits > deadline) return null;
  if (!propagate(S, grid, width, height, rowClues, colClues)) return null;
  nodes.count++;
  if (countUnknown(grid) === 0) return grid;

  let bestCount = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  let bestKnown = null;
  const { lineBuf } = S;
  for (let r = 0; r < height; r++) {
    let unk = 0;
    for (let c = 0; c < width; c++) {
      lineBuf[c] = grid[r * width + c];
      if (grid[r * width + c] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const cnt = countPlacements(S, width, rowClues[r], lineBuf, BRANCH_CAP);
    if (cnt < bestCount) {
      bestCount = cnt;
      bestIsRow = true;
      bestIdx = r;
      bestKnown = lineBuf.slice();
      if (cnt <= 2) break;
    }
  }
  for (let c = 0; c < width; c++) {
    let unk = 0;
    for (let r = 0; r < height; r++) {
      lineBuf[r] = grid[r * width + c];
      if (grid[r * width + c] === UNKNOWN) unk++;
    }
    if (unk === 0) continue;
    const cnt = countPlacements(S, height, colClues[c], lineBuf, BRANCH_CAP);
    if (cnt < bestCount) {
      bestCount = cnt;
      bestIsRow = false;
      bestIdx = c;
      bestKnown = lineBuf.slice();
      if (cnt <= 2) break;
    }
  }

  if (bestCount <= BRANCH_CAP) {
    const n = bestIsRow ? width : height;
    const clues = bestIsRow ? rowClues[bestIdx] : colClues[bestIdx];
    const placements = enumeratePlacements(n, clues, bestKnown, BRANCH_CAP);
    for (const pl of placements) {
      const next = grid.slice();
      if (bestIsRow) {
        for (let c = 0; c < width; c++) next[bestIdx * width + c] = pl[c];
      } else {
        for (let r = 0; r < height; r++) next[r * width + bestIdx] = pl[r];
      }
      const res = search(S, next, width, height, rowClues, colClues, nodes, deadline);
      if (res !== null) return res;
      if (workUnits > deadline) return null;
    }
    return null;
  }

  let br = -1;
  let bc = -1;
  let bestScore = Infinity;
  const rowUnk = new Int32Array(height);
  const colUnk = new Int32Array(width);
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      if (grid[r * width + c] === UNKNOWN) {
        rowUnk[r]++;
        colUnk[c]++;
      }
    }
  }
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      if (grid[r * width + c] === UNKNOWN) {
        const s = rowUnk[r] + colUnk[c];
        if (s < bestScore) {
          bestScore = s;
          br = r;
          bc = c;
        }
      }
    }
  }
  for (const v of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[br * width + bc] = v;
    const res = search(S, next, width, height, rowClues, colClues, nodes, deadline);
    if (res !== null) return res;
    if (workUnits > deadline) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Puzzle I/O and driver.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const raw = text.split('\n');
  while (raw.length > 0 && raw[raw.length - 1].trim() === '') raw.pop();
  const [w, h] = raw[0].trim().split(/\s+/).map(Number);
  const parseClue = (line) => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues = [];
  for (let r = 0; r < h; r++) rowClues.push(parseClue(raw[1 + r]));
  const colClues = [];
  for (let c = 0; c < w; c++) colClues.push(parseClue(raw[1 + h + c]));
  return { width: w, height: h, rowClues, colClues };
}

function render(grid, width, height) {
  const lines = [];
  for (let r = 0; r < height; r++) {
    let s = '';
    for (let c = 0; c < width; c++) s += grid[r * width + c] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function solveOne(puzzle) {
  const { width, height, rowClues, colClues } = puzzle;
  let maxK = 0;
  for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
  for (const cl of colClues) maxK = Math.max(maxK, cl.length);
  const S = makeScratch(Math.max(width, height), maxK);
  const grid = new Int8Array(width * height);
  const workBefore = workUnits;
  const nodes = { count: 0 };
  if (!propagate(S, grid, width, height, rowClues, colClues)) {
    return { grid, solved: false, nodes: 0, work: workUnits - workBefore };
  }
  if (countUnknown(grid) > 0) {
    const probeDeadline = Math.min(WORK_LIMIT, workBefore + PROBE_LIMIT_PER_PUZZLE);
    probeRounds(S, grid, width, height, rowClues, colClues, probeDeadline);
    if (countUnknown(grid) > 0 && workUnits <= WORK_LIMIT) {
      const searchDeadline = Math.min(WORK_LIMIT, workUnits + SEARCH_LIMIT_PER_PUZZLE);
      const res = search(S, grid, width, height, rowClues, colClues, nodes, searchDeadline);
      if (res !== null) {
        return { grid: res, solved: true, nodes: nodes.count, work: workUnits - workBefore };
      }
    }
  }
  return { grid, solved: countUnknown(grid) === 0, nodes: nodes.count, work: workUnits - workBefore };
}

const ids = readdirSync(INPUT_DIR).sort();
const jobs = [];
for (const id of ids) {
  try {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    jobs.push({ id, puzzle, area: puzzle.width * puzzle.height });
  } catch {
    jobs.push({ id, puzzle: null, area: 0 });
  }
}
jobs.sort((a, b) => a.area - b.area);

for (const { id, puzzle } of jobs) {
  let text;
  if (puzzle === null) {
    text = '';
  } else {
    const { grid, solved, nodes, work } = solveOne(puzzle);
    text = render(grid, puzzle.width, puzzle.height);
    console.error(`${id}: ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${nodes} work=${work}`);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), text);
}
console.error(`total work=${workUnits}`);
