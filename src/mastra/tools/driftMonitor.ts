import { createTool } from '@mastra/core/tools';
import { z } from 'zod';

// ─── Schemas ─────────────────────────────────────────────────────────────────

const featureDriftSchema = z.object({
  feature:  z.string(),
  psi:      z.number(),
  status:   z.enum(['stable', 'warning', 'critical']),
  trainMean: z.number(),
  evalMean:  z.number(),
  meanDiff:  z.number(),
});

// ─── Detection Algorithms ────────────────────────────────────────────────────

/**
 * PSI (Population Stability Index)
 * PSI < 0.1  → stable         (no adjustment needed)
 * PSI < 0.2  → warning        (monitor, slight adjustment)
 * PSI >= 0.2 → critical       (retraining recommended)
 *
 * Formula: PSI = Σ (eval_pct - train_pct) * ln(eval_pct / train_pct)
 */
function computePSI(trainVals: number[], evalVals: number[], nBins = 10): number {
  const allVals = [...trainVals, ...evalVals];
  if (!allVals.length) return 0;

  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);
  if (minV === maxV) return 0; // constant feature = no drift

  const binSize = (maxV - minV) / nBins;
  let psi = 0;

  for (let i = 0; i < nBins; i++) {
    const lo = minV + i * binSize;
    const hi = i === nBins - 1 ? maxV + 1e-9 : lo + binSize;

    const trainPct = (trainVals.filter(v => v >= lo && v < hi).length / (trainVals.length || 1)) + 1e-6;
    const evalPct  = (evalVals.filter(v => v >= lo && v < hi).length  / (evalVals.length  || 1)) + 1e-6;

    psi += (evalPct - trainPct) * Math.log(evalPct / trainPct);
  }

  return Math.abs(psi);
}

function mean(arr: number[]): number {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function extractNumericCol(features: any[], col: string): number[] {
  return features.map(r => (typeof r[col] === 'number' ? r[col] : parseFloat(r[col]) || 0));
}

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const driftMonitorTool = createTool({
  id: 'check-drift',
  description:
    'Compares feature distribution between training data' +
    ' and new data (PSI). Alerts if drift > 0.2.' +
    ' Recommends retraining if necessary.',

  inputSchema: z.object({
    trainFeatures: z.array(z.record(z.string(), z.any())).describe(
      'Features calculated on training data'
    ),
    evalFeatures: z.array(z.record(z.string(), z.any())).describe(
      'Features calculated on new data to evaluate'
    ),
  }),

  outputSchema: z.object({
    driftReport:      z.array(featureDriftSchema),
    hasCriticalDrift: z.boolean(),
    nCritical:        z.number(),
    nWarning:         z.number(),
    recommendation:   z.string(),
    thresholdAdjust:  z.number(),   // suggested adjustment for decision threshold
  }),

  execute: async (context) => {
    const { trainFeatures, evalFeatures } = context;

    // Numeric columns to monitor (excludes user_id)
    const numericCols = [
      'pai_mean', 'pai_mean_7d', 'pai_min', 'pai_trend',
      'sqi_mean', 'sqi_mean_7d', 'sqi_min', 'sqi_trend',
      'eel_mean', 'eel_max',
      'n_events', 'coaching_ratio', 'screening_ratio',
      'n_distinct_cities', 'pct_home_city', 'loc_frequency',
      'age', 'job_risk_encoded',
      'persona_risk_score',
    ];

    const driftReport: z.infer<typeof featureDriftSchema>[] = [];
    let nCritical = 0;
    let nWarning  = 0;

    for (const col of numericCols) {
      const trainVals = extractNumericCol(trainFeatures, col);
      const evalVals  = extractNumericCol(evalFeatures,  col);

      if (!trainVals.length || !evalVals.length) continue;

      const psi      = computePSI(trainVals, evalVals);
      const trainMn  = mean(trainVals);
      const evalMn   = mean(evalVals);
      const status   = psi < 0.1 ? 'stable' : psi < 0.2 ? 'warning' : 'critical';

      if (status === 'critical') nCritical++;
      if (status === 'warning')  nWarning++;

      driftReport.push({
        feature:   col,
        psi:       Math.round(psi * 1000) / 1000,
        status,
        trainMean: Math.round(trainMn * 100) / 100,
        evalMean:  Math.round(evalMn  * 100) / 100,
        meanDiff:  Math.round((evalMn - trainMn) * 100) / 100,
      });
    }

    // Sort by descending PSI (most drifted first)
    driftReport.sort((a, b) => b.psi - a.psi);

    const hasCriticalDrift = nCritical > 0;

    // Threshold adjustment suggestion:
    // If critical drift → lower threshold by 0.05 to capture more positives
    const thresholdAdjust = hasCriticalDrift ? -0.05 : 0;

    const recommendation = hasCriticalDrift
      ? `RETRAINING REQUIRED: ${nCritical} critical feature(s), ${nWarning} in warning. Call AdaptiveRetrainer.`
      : nWarning > 0
        ? `MONITORING: ${nWarning} feature(s) in slight drift. Model usable but monitor closely.`
        : 'OK: stable distributions. Current model reliable.';

    console.log(`[DriftMonitor] ${recommendation}`);

    return { driftReport, hasCriticalDrift, nCritical, nWarning, recommendation, thresholdAdjust };
  },
});
