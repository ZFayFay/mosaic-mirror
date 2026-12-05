// "Each artwork once": give every slot its own tile so that the total cost is as low as possible.
// This is the assignment problem. It is solved exactly with the Hungarian method
// (shortest augmenting paths with potentials). No DOM here: it runs in a Web Worker and in Node tests.

// base: Float64Array of n * nTiles costs (row = slot, column = tile). Each tile may be used `uses` times:
// the solver sees nTiles * uses columns, column j being tile j % nTiles, without copying the matrix.
// Returns an Int32Array: the tile given to each row.
// Shortest augmenting paths (the same method as scipy.optimize.linear_sum_assignment, after D. F. Crouse, 2016),
// with an exact warm start: a row whose cheapest tile still has a free copy takes it straight away.
export function solveAssignment(base, n, nTiles, uses = 1) {
  const m = nTiles * uses;
  if (n > m) throw new Error(`more rows (${n}) than columns (${m})`);
  const INF = Infinity;
  const tileOf = new Int32Array(m);
  for (let j = 0; j < m; j++) tileOf[j] = j % nTiles;
  const u = new Float64Array(n), v = new Float64Array(m);
  const col4row = new Int32Array(n).fill(-1), row4col = new Int32Array(m).fill(-1);
  const path = new Int32Array(m), dist = new Float64Array(m), remaining = new Int32Array(m);
  const SR = new Uint8Array(n), SC = new Uint8Array(m);
  // Warm start: u = row minimum, v = 0. Reduced costs stay >= 0 and free columns keep v = 0, as optimality
  // needs when there are more columns than rows. All copies of a tile cost the same, so any free copy is tight.
  const todo = [];
  for (let i = 0; i < n; i++) {
    const row = i * nTiles;
    let best = INF, bt = 0;
    for (let t = 0; t < nTiles; t++) { const c = base[row + t]; if (c < best) { best = c; bt = t; } }
    u[i] = best;
    let j = bt;
    while (j < m && row4col[j] !== -1) j += nTiles;
    if (j < m) { row4col[j] = i; col4row[i] = j; } else todo.push(i);
  }
  for (const cur of todo) {
    // Dijkstra from row `cur` over reduced costs, until it reaches a free column
    let nRem = m;
    for (let j = 0; j < m; j++) remaining[j] = m - j - 1;
    dist.fill(INF); SR.fill(0); SC.fill(0);
    let i = cur, minVal = 0, sink = -1;
    while (sink === -1) {
      SR[i] = 1;
      const row = i * nTiles, b = minVal - u[i];
      let index = -1, lowest = INF;
      for (let it = 0; it < nRem; it++) {
        const j = remaining[it];
        const r = b + base[row + tileOf[j]] - v[j];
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
  return col4row.map((j) => tileOf[j]);
}

// How many times each tile may be used so that every slot can be filled.
export const maxUses = (nSlots, nTiles) => Math.max(1, Math.ceil(nSlots / nTiles));

// Pattern cost of every slot against every tile: n * nTiles numbers.
// slotQLab: n * 12 numbers (4 quarters x CIELAB), tileQLab: nTiles * 12.
export function patternCostMatrix(slotQLab, n, tileQLab, nTiles) {
  const cost = new Float64Array(n * nTiles);
  for (let i = 0; i < n; i++) {
    const a = 12 * i;
    for (let t = 0; t < nTiles; t++) {
      const b = 12 * t;
      let s = 0;
      for (let k = 0; k < 12; k++) { const d = slotQLab[a + k] - tileQLab[b + k]; s += d * d; }
      cost[i * nTiles + t] = Math.sqrt(s / 4);
    }
  }
  return cost;
}

// Slots -> tile index (0..nTiles-1), each tile used at most maxUses times, lowest total pattern cost.
export function assignUnique(slotQLab, n, tileQLab, nTiles) {
  const cost = patternCostMatrix(slotQLab, n, tileQLab, nTiles);
  const tiles = solveAssignment(cost, n, nTiles, maxUses(n, nTiles));
  let total = 0;
  for (let i = 0; i < n; i++) total += cost[i * nTiles + tiles[i]];
  return { tiles, total };
}
