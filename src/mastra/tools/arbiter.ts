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
 * Optimizes the F1 threshold on the interval [0.05, 0.95].
 * Returns { threshold, f1 }.
 */
function sweepThreshold(
  probas: number[],
  labels: number[],
): { threshold: number; f1: number } {
  let best = { threshold: 0.5, f1: 0 };
  for (let t = 5; t <= 95; t++) {
    const threshold = t / 100;
    const preds     = probas.map(p => (p >= threshold ? 1 : 0));
    const f1        = computeF1(labels, preds);
    if (f1 > best.f1) best = { threshold, f1 };
  }
  return best;
}

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const arbiterTool = createTool({
  id: 'optimize-and-decide',
  description:
    'Takes Classifier probabilities and drift report.' +
    ' Optimizes the decision threshold to maximize F1.' +
    ' Returns final 0/1 decisions for each citizen.',

  inputSchema: z.object({
    probas: z.array(z.number()).describe(
      'Probabilities P(y=1) for each citizen, in the same order as userIds'
    ),
    userIds: z.array(z.string()).describe(
      'CitizenID of each citizen, in the same order as probas'
    ),
    thresholdFromClassifier: z.number().optional().describe(
      'Suggested optimal threshold from classifier.py (from CV)'
    ),
    // Optional: refine here if validation labels are available
    valProbas:  z.array(z.number()).optional(),
    valLabels:  z.array(z.number()).optional(),
    // Ajustement issu du DriftMonitor
    thresholdAdjust: z.number().optional().describe(
      'Suggested adjustment from DriftMonitor (e.g., -0.05 if critical drift)'
    ),
  }),

  outputSchema: z.object({
    finalThreshold:    z.number(),
    f1OnValidation:    z.number(),
    positiveUserIds:   z.array(z.string()),
    nPositives:        z.number(),
    nTotal:            z.number(),
    positiveRate:      z.number(),
    decisions:         z.array(z.object({
      user_id:  z.string(),
      proba:    z.number(),
      decision: z.number(),
    })),
  }),

  execute: async (context) => {
    const {
      probas,
      userIds,
      thresholdFromClassifier,
      valProbas,
      valLabels,
      thresholdAdjust = 0,
    } = context;

    let finalThreshold = thresholdFromClassifier ?? 0.5;
    let f1OnValidation = 0;

    // ── Refine threshold if validation labels are available ──────────────────
    if (valProbas && valLabels && valProbas.length === valLabels.length && valProbas.length > 0) {
      const { threshold, f1 } = sweepThreshold(valProbas, valLabels);
      finalThreshold = threshold;
      f1OnValidation = f1;
      console.log(`[Arbiter] Threshold refined on validation: ${threshold.toFixed(2)} (F1=${f1.toFixed(4)})`);
    } else {
      console.log(`[Arbiter] Using classifier threshold: ${finalThreshold.toFixed(2)}`);
    }

    // ── Apply drift adjustment ───────────────────────────────────────────────
    if (thresholdAdjust !== 0) {
      const before = finalThreshold;
      finalThreshold = Math.max(0.1, Math.min(0.9, finalThreshold + thresholdAdjust));
      console.log(`[Arbiter] Drift adjustment ${thresholdAdjust > 0 ? '+' : ''}${thresholdAdjust} → threshold ${before.toFixed(2)} → ${finalThreshold.toFixed(2)}`);
    }

    // ── SAFETY BARRIER ── prevents extreme thresholds on tiny datasets
    // We keep a minimum 0.25 (not 0.40) since deep GPS features now provide
    // a reliable signal even with n < 30 citizens.
    const SAFETY_MIN = 0.25;
    const SAFETY_MAX = 0.70;

    if (probas.length < 30) {
      const before = finalThreshold;
      finalThreshold = Math.max(SAFETY_MIN, Math.min(SAFETY_MAX, finalThreshold));
      if (before !== finalThreshold) {
        console.log(
          `[Arbiter] Safety barrier (n=${probas.length}): ${before.toFixed(2)} → ${finalThreshold.toFixed(2)}`
        );
      }
    }

    // ── Apply final threshold ────────────────────────────────────────────────
    const decisions = probas.map((p, i) => ({
      user_id:  userIds[i] ?? `UNKNOWN_${i}`,
      proba:    Math.round(p * 10000) / 10000,
      decision: p >= finalThreshold ? 1 : 0,
    }));

    const positives    = decisions.filter(d => d.decision === 1);
    const positiveRate = decisions.length ? positives.length / decisions.length : 0;

    console.log(`[Arbiter] ${positives.length}/${decisions.length} citizens classified at risk (${(positiveRate * 100).toFixed(1)}%)`);

    return {
      finalThreshold:  Math.round(finalThreshold * 100) / 100,
      f1OnValidation:  Math.round(f1OnValidation * 10000) / 10000,
      positiveUserIds: positives.map(d => d.user_id),
      nPositives:      positives.length,
      nTotal:          decisions.length,
      positiveRate:    Math.round(positiveRate * 10000) / 10000,
      decisions,
    };
  },
});
