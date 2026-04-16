import { createTool } from '@mastra/core/tools';
import { z } from 'zod';

// ─── Helpers ─────────────────────────────────────────────────────────────────

function computeF1(actual: number[], predicted: number[]): number {
  let tp = 0, fp = 0, fn = 0;
  actual.forEach((a, i) => {
    const p = predicted[i] ?? 0;
    if (a === 1 && p === 1) tp++;
    if (a === 0 && p === 1) fp++;
    if (a === 1 && p === 0) fn++;
  });
  const precision = tp / (tp + fp + 1e-9);
  const recall    = tp / (tp + fn + 1e-9);
  return 2 * precision * recall / (precision + recall + 1e-9);
}

/**
 * Optimizes for asymmetric cost: Score = TP - λ*FP - μ*FN
 * Typical: μ=10, λ=1 (Missing a fraud is 10x worse than false alarm)
 */
function computeAsymmetricScore(actual: number[], predicted: number[], lambda = 1, mu = 10): number {
  let tp = 0, fp = 0, fn = 0;
  actual.forEach((a, i) => {
    const p = predicted[i] ?? 0;
    if (a === 1 && p === 1) tp++;
    if (a === 0 && p === 1) fp++;
    if (a === 1 && p === 0) fn++;
  });
  return tp - lambda * fp - mu * fn;
}

/**
 * Optimizes the decision threshold by sweeping from 0.01 to 0.99.
 * Uses asymmetric cost as the objective.
 */
function sweepThreshold(
  probas: number[],
  labels: number[],
  mode: 'f1' | 'asymmetric' = 'asymmetric'
): { threshold: number; score: number } {
  let best = { threshold: 0.5, score: -Infinity };
  
  for (let t = 1; t <= 99; t++) {
    const threshold = t / 100;
    const preds     = probas.map(p => (p >= threshold ? 1 : 0));
    const score     = mode === 'f1' ? computeF1(labels, preds) : computeAsymmetricScore(labels, preds);
    
    if (score > best.score) {
      best = { threshold, score };
    }
  }
  return best;
}

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const arbiterTool = createTool({
  id: 'optimize-and-decide',
  description:
    'Optimizes the fraud decision threshold using asymmetric cost (TP - lambda*FP - mu*FN).',

  inputSchema: z.object({
    probas: z.array(z.number()).describe('P(y=1) for each transaction'),
    transactionIds: z.array(z.string()).describe('List of transaction IDs'),
    thresholdFromClassifier: z.number().optional().describe('Initial threshold from LightGBM CV'),
    valProbas: z.array(z.number()).optional(),
    valLabels: z.array(z.number()).optional(),
    thresholdAdjust: z.number().optional().describe('Drift adjustment from DriftMonitor'),
  }),

  outputSchema: z.object({
    finalThreshold:    z.number(),
    scoreOnValidation: z.number(),
    positiveTransactionIds: z.array(z.string()),
    nPositives:        z.number(),
    nTotal:            z.number(),
    positiveRate:      z.number(),
    decisions:         z.array(z.object({
      transaction_id: z.string(),
      proba:    z.number(),
      decision: z.number(),
    })),
  }),

  execute: async (context) => {
    const {
      probas,
      transactionIds,
      thresholdFromClassifier,
      valProbas,
      valLabels,
      thresholdAdjust = 0,
    } = context;

    let finalThreshold = thresholdFromClassifier ?? 0.5;
    let scoreOnValidation = 0;

    // ── Refine threshold if validation labels (pseudo-labels) are available ────
    if (valProbas && valLabels && valProbas.length === valLabels.length && valProbas.length > 0) {
      const { threshold, score } = sweepThreshold(valProbas, valLabels, 'asymmetric');
      finalThreshold = threshold;
      scoreOnValidation = score;
      console.log(`[Arbiter] Threshold optimized for asymmetric cost: ${threshold.toFixed(2)} (Score=${score.toFixed(0)})`);
    } else {
      console.log(`[Arbiter] Using initial threshold: ${finalThreshold.toFixed(2)}`);
    }

    // ── Apply drift adjustment ──
    if (thresholdAdjust !== 0) {
      finalThreshold = Math.max(0.01, Math.min(0.99, finalThreshold + thresholdAdjust));
      console.log(`[Arbiter] Applied drift adjustment: ${thresholdAdjust} -> ${finalThreshold.toFixed(2)}`);
    }

    // ── Safety Guard ──
    // In level 1, if we are very unsure, we stay in a reasonable range
    if (probas.length < 50) {
       finalThreshold = Math.max(0.3, Math.min(0.7, finalThreshold));
    }

    // ── Apply decisions ──
    const decisions = probas.map((p, i) => ({
      transaction_id: transactionIds[i] ?? `TXN_UNKNOWN_${i}`,
      proba:    Math.round(p * 10000) / 10000,
      decision: p >= finalThreshold ? 1 : 0,
    }));

    const positives = decisions.filter(d => d.decision === 1);
    const positiveRate = decisions.length ? positives.length / decisions.length : 0;

    console.log(`[Arbiter] ${positives.length}/${decisions.length} fraudulent transactions detected (${(positiveRate * 100).toFixed(1)}%)`);

    return {
      finalThreshold:  Math.round(finalThreshold * 100) / 100,
      scoreOnValidation,
      positiveTransactionIds: positives.map(d => d.transaction_id),
      nPositives:      positives.length,
      nTotal:          decisions.length,
      positiveRate:    Math.round(positiveRate * 10000) / 10000,
      decisions,
    };
  },
});
