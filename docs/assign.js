// "Each artwork once": give every slot its own tile so that the total cost is as low as possible.
// This is the assignment problem. It is solved exactly with the Hungarian method
// (shortest augmenting paths with potentials). No DOM here: it runs in a Web Worker and in Node tests.

// cost: Float64Array of n * m numbers (row = slot, column = tile), n <= m.
// Returns an Int32Array: the column given to each row.
// Shortest augmenting paths (the same method as scipy.optimize.linear_sum_assignment, after D. F. Crouse, 2016),
// with an exact warm start: rows whose cheapest column is still free take it straight away.
export function solveAssignment(cost, n, m) {
  if (n > m) throw new Error(`more rows (${n}) than columns (${m})`);
  const INF = Infinity;
  const u = new Float64Array(n), v = new Float64Array(m);
  const col4row = new Int32Array(n).fill(-1), row4col = new Int32Array(m).fill(-1);
  const path = new Int32Array(m), dist = new Float64Array(m), remaining = new Int32Array(m);
  const SR = new Uint8Array(n), SC = new Uint8Array(m);
  // Warm start: u = row minimum, v = 0. Reduced costs stay >= 0 and free columns keep v = 0, as optimality needs.
  const todo = [];
  for (let i = 0; i < n; i++) {
    const row = i * m;
    let best = INF, bj = 0;
    for (let j = 0; j < m; j++) { const c = cost[row + j]; if (c < best) { best = c; bj = j; } }
    u[i] = best;
    if (row4col[bj] === -1) { row4col[bj] = i; col4row[i] = bj; } else todo.push(i);
  }
  for (const cur of todo) {
    // Dijkstra from row `cur` over reduced costs, until it reaches a free column
    let nRem = m;
    for (let j = 0; j < m; j++) remaining[j] = m - j - 1;
    dist.fill(INF); SR.fill(0); SC.fill(0);
    let i = cur, minVal = 0, sink = -1;
    while (sink === -1) {
      SR[i] = 1;
      const row = i * m, base = minVal - u[i];
      let index = -1, lowest = INF;
      for (let it = 0; it < nRem; it++) {
        const j = remaining[it];
        const r = base + cost[row + j] - v[j];
        if (r < dist[j]) { path[j] = i; dist[j] = r; }
        const d = dist[j];
        if (d < lowest || (d === lowest && row4col[j] === -1)) { lowest = d; index = it; }
      }
      minVal = lowest;
      const j = remaining[index];
      if (row4col[j] === -1) sink = j; else i = row4col[j];
      SC[j] = 1;
      remaining[index] = remaining[--nRem];
    }
    // update the potentials
    u[cur] += minVal;
    for (let r = 0; r < n; r++) if (SR[r] && r !== cur) u[r] += minVal - dist[col4row[r]];
    for (let j = 0; j < m; j++) if (SC[j]) v[j] -= minVal - dist[j];
    // flip the path
    let j = sink;
    for (;;) {
      const r = path[j];
      row4col[j] = r;
      const t = col4row[r]; col4row[r] = j; j = t;
      if (r === cur) break;
    }
  }
  return col4row;
}

// How many times each tile may be used so that every slot can be filled.
export const maxUses = (nSlots, nTiles) => Math.max(1, Math.ceil(nSlots / nTiles));

// Pattern cost of every slot against every tile, with each tile repeated `uses` times as extra columns.
// slotQLab: n * 12 numbers (4 quarters x CIELAB), tileQLab: nTiles * 12.
export function patternCostMatrix(slotQLab, n, tileQLab, nTiles) {
  const uses = maxUses(n, nTiles), m = nTiles * uses;
  const cost = new Float64Array(n * m);
  for (let i = 0; i < n; i++) {
    const a = 12 * i;
    for (let t = 0; t < nTiles; t++) {
      const b = 12 * t;
      let s = 0;
      for (let k = 0; k < 12; k++) { const d = slotQLab[a + k] - tileQLab[b + k]; s += d * d; }
      const d = Math.sqrt(s / 4);
      for (let r = 0; r < uses; r++) cost[i * m + r * nTiles + t] = d;
    }
  }
  return { cost, m, uses };
}

// Slots -> tile index (0..nTiles-1), each tile used at most maxUses times, lowest total pattern cost.
export function assignUnique(slotQLab, n, tileQLab, nTiles) {
  const { cost, m } = patternCostMatrix(slotQLab, n, tileQLab, nTiles);
  const cols = solveAssignment(cost, n, m);
  const out = new Int32Array(n);
  let total = 0;
  for (let i = 0; i < n; i++) { out[i] = cols[i] % nTiles; total += cost[i * m + cols[i]]; }
  return { tiles: out, total };
}
