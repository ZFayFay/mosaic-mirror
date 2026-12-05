// Solves an assignment problem with docs/assign.js. Used by tests/test_core.py.
import { readFileSync } from 'node:fs';
import { assignUnique } from '../docs/assign.js';
const { n, nTiles, slotQLab, tileQLab } = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const t0 = performance.now();
const { tiles, total } = assignUnique(Float64Array.from(slotQLab), n, Float64Array.from(tileQLab), nTiles);
console.log(JSON.stringify({ tiles: [...tiles], total, ms: performance.now() - t0 }));
