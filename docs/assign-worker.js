// Runs the "each artwork once" solver off the main thread, so the page stays responsive.
import { assignUnique, maxUses } from './assign.js?v7';

self.onmessage = (e) => {
  const { slotQLab, n, tileQLab, nTiles } = e.data;
  const t0 = performance.now();
  const { tiles, total } = assignUnique(slotQLab, n, tileQLab, nTiles);
  self.postMessage({ tiles, total, ms: performance.now() - t0, uses: maxUses(n, nTiles) }, [tiles.buffer]);
};
