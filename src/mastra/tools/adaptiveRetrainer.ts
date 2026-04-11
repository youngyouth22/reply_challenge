import { createTool } from '@mastra/core/tools';
import { z } from 'zod';
import * as fs from 'fs';
import { fileURLToPath } from 'url';
import * as path from 'path';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ─── State save path between levels ─────────────────────────────────────────
const STATE_FILE = path.resolve(process.cwd(), 'data/retrainer_state.json');

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const adaptiveRetrainerTool = createTool({
  id: 'adaptive-retrain',
  description:
    'Merges old training data with new data' +
    ' from the next level. Applies a sliding window to prioritize recent data.' +
    ' Saves the state for next execution. Called between levels 1→2 and 2→3.',

  inputSchema: z.object({
    newFeatures: z.array(z.record(z.string(), z.any())).describe(
      'Features of new citizens (data from the new level)'
    ),
    newLabels: z.array(z.number()).describe(
      '0/1 labels of new citizens (if available, otherwise empty list)'
    ),
    windowSize: z.number().default(2000).describe(
      'Max number of observations in the sliding window'
    ),
    saveState: z.boolean().default(true).describe(
      'Save the updated dataset for next levels'
    ),
  }),

  outputSchema: z.object({
    updatedFeatures: z.array(z.record(z.string(), z.any())),
    updatedLabels:   z.array(z.number()),
    nTotal:          z.number(),
    nOld:            z.number(),
    nNew:            z.number(),
    windowApplied:   z.boolean(),
    message:         z.string(),
  }),

  execute: async (context) => {
    const { newFeatures, newLabels, windowSize = 2000, saveState = true } = context;

    // ── Load previous state (if exists) ──────────────────────────────────────
    let oldFeatures: any[] = [];
    let oldLabels:   number[] = [];

    if (fs.existsSync(STATE_FILE)) {
      try {
        const saved = JSON.parse(fs.readFileSync(STATE_FILE, 'utf-8'));
        oldFeatures = saved.features ?? [];
        oldLabels   = saved.labels   ?? [];
        console.log(`[AdaptiveRetrainer] Loaded: ${oldFeatures.length} previous observations`);
      } catch {
        console.warn('[AdaptiveRetrainer] Could not load previous state, starting from scratch');
      }
    }

    const nOld = oldFeatures.length;
    const nNew = newFeatures.length;

    // ── Fusion (old + new) ───────────────────────────────────────────────────
    let mergedFeatures = [...oldFeatures, ...newFeatures];
    let mergedLabels   = [...oldLabels,   ...newLabels];

    // Ensure features and labels have the same size
    const minLen = Math.min(mergedFeatures.length, mergedLabels.length);
    mergedFeatures = mergedFeatures.slice(0, minLen);
    mergedLabels   = mergedLabels.slice(0, minLen);

    // ── Sliding window ────────────────────────────────────────────────────────
    // We keep the N most recent observations
    // (they are at the end of the array because we always push to the end)
    let windowApplied = false;
    if (mergedFeatures.length > windowSize) {
      const start    = mergedFeatures.length - windowSize;
      mergedFeatures = mergedFeatures.slice(start);
      mergedLabels   = mergedLabels.slice(start);
      windowApplied  = true;
      console.log(`[AdaptiveRetrainer] Sliding window applied: ${mergedFeatures.length}/${windowSize} obs kept`);
    }

    // ── Save updated state ───────────────────────────────────────────────────
    if (saveState) {
      const dir = path.dirname(STATE_FILE);
      if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
      fs.writeFileSync(STATE_FILE, JSON.stringify({
        features:  mergedFeatures,
        labels:    mergedLabels,
        updatedAt: new Date().toISOString(),
      }));
      console.log(`[AdaptiveRetrainer] State saved: ${mergedFeatures.length} obs → ${STATE_FILE}`);
    }

    const message = windowApplied
      ? `Sliding window applied. ${nOld} old + ${nNew} new → window of ${mergedFeatures.length}`
      : `Merging without truncation. ${nOld} old + ${nNew} new = ${mergedFeatures.length} total`;

    return {
      updatedFeatures: mergedFeatures,
      updatedLabels:   mergedLabels,
      nTotal:          mergedFeatures.length,
      nOld,
      nNew,
      windowApplied,
      message,
    };
  },
});
