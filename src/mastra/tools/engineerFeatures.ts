import { createTool } from '@mastra/core/tools';
import { z } from 'zod';

// ─── Schemas ─────────────────────────────────────────────────────────────────

export const featureRowSchema = z.object({
  user_id: z.string(),
  // Physical activity features
  pai_mean:       z.number(),
  pai_mean_7d:    z.number(),
  pai_min:        z.number(),
  pai_trend:      z.number(),   // slope on all events
  // Sleep features
  sqi_mean:       z.number(),
  sqi_mean_7d:    z.number(),
  sqi_min:        z.number(),
  sqi_trend:      z.number(),
  // Environmental exposure
  eel_mean:       z.number(),
  eel_max:        z.number(),
  // Behavioral features (event type)
  n_events:              z.number(),
  coaching_ratio:        z.number(),   // % of 'lifestyle coaching session'
  screening_ratio:       z.number(),   // % of 'preventive screening'
  // GPS mobility features
  n_distinct_cities:     z.number(),
  pct_home_city:         z.number(),   // 0=never at home, 1=always
  loc_frequency:         z.number(),   // total nb GPS localizations
  // Demographic features
  age:                   z.number(),
  job_risk_encoded:      z.number(),   // 0=low risk, 1=high risk (sedentary)
  // Persona features (Agent 7)
  persona_risk_score:    z.number(),
  persona_withdrawal:    z.number(),   // 0 or 1
  persona_sleep_issues:  z.number(),   // 0 or 1
  persona_mob_declining: z.number(),   // 0 or 1
  persona_routine_broken:z.number(),   // 0 or 1
});

export type FeatureRow = z.infer<typeof featureRowSchema>;

// ─── Mathematical Helpers ───────────────────────────────────────────────────

function mean(arr: number[]): number {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}

function minVal(arr: number[]): number {
  return arr.length ? Math.min(...arr) : 0;
}

function maxVal(arr: number[]): number {
  return arr.length ? Math.max(...arr) : 0;
}

/** Simple linear regression → returns the slope (trend) */
function linearSlope(arr: number[]): number {
  const n = arr.length;
  if (n < 2) return 0;
  const sumX  = (n * (n - 1)) / 2;
  const sumY  = arr.reduce((a, b) => a + b, 0);
  const sumXY = arr.reduce((acc, v, i) => acc + i * v, 0);
  const sumX2 = arr.reduce((acc, _, i) => acc + i * i, 0);
  const denom = n * sumX2 - sumX * sumX;
  return denom === 0 ? 0 : (n * sumXY - sumX * sumY) / denom;
}

/** Jobs considered high risk (sedentary, stress) */
const HIGH_RISK_JOBS = [
  'clerk', 'accountant', 'administrator', 'secretary',
  'cashier', 'receptionist', 'data entry', 'assistant',
];

function encodeJobRisk(job: string | undefined): number {
  if (!job) return 0;
  const j = job.toLowerCase();
  return HIGH_RISK_JOBS.some(k => j.includes(k)) ? 1 : 0;
}

// ─── Feature engineering for a single citizen ───────────────────────────────

function buildFeaturesForUser(
  userId: string,
  events: any[],
  personaScore: any,
): FeatureRow {
  // Sort by ascending timestamp (oldest first)
  const sorted = [...events].sort(
    (a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime()
  );

  const pai = sorted.map(e => e.physical_activity_index as number);
  const sqi = sorted.map(e => e.sleep_quality_index       as number);
  const eel = sorted.map(e => e.environmental_exposure     as number);

  // Sliding window: last 7 events ≈ last 7 days
  const last7 = <T>(arr: T[]) => arr.slice(-Math.min(7, arr.length));

  // Event ratios
  const nEvents = sorted.length;
  const coachingCount  = sorted.filter(e => e.event_type === 'lifestyle coaching session').length;
  const screeningCount = sorted.filter(e => e.event_type === 'preventive screening').length;

  // GPS features
  const cities       = sorted.map(e => e.nearest_city).filter(Boolean) as string[];
  const nDistinct    = new Set(cities).size;
  const residenceCity = sorted[0]?.residence_city || '';
  const pctHome      = cities.length
    ? cities.filter(c => c === residenceCity).length / cities.length
    : 0.5;  // neutral if no GPS data
  const locFrequency  = cities.length;  // total nb of GPS pings for this citizen

  // Age (2026 = challenge year)
  const birthYear = sorted[0]?.birth_year;
  const age = birthYear ? 2026 - birthYear : 35;

  return {
    user_id: userId,
    // PAI
    pai_mean:    mean(pai),
    pai_mean_7d: mean(last7(pai)),
    pai_min:     minVal(pai),
    pai_trend:   linearSlope(pai),
    // SQI
    sqi_mean:    mean(sqi),
    sqi_mean_7d: mean(last7(sqi)),
    sqi_min:     minVal(sqi),
    sqi_trend:   linearSlope(sqi),
    // EEL
    eel_mean: mean(eel),
    eel_max:  maxVal(eel),
    // Comportemental
    n_events:        nEvents,
    coaching_ratio:  coachingCount  / (nEvents || 1),
    screening_ratio: screeningCount / (nEvents || 1),
    // GPS
    n_distinct_cities: nDistinct,
    pct_home_city:     pctHome,
    loc_frequency:     locFrequency,
    // Demographic
    age,
    job_risk_encoded: encodeJobRisk(sorted[0]?.job),
    // Personas
    persona_risk_score:     personaScore?.risk_score     ?? 5,
    persona_withdrawal:     personaScore?.social_withdrawal   ? 1 : 0,
    persona_sleep_issues:   personaScore?.sleep_issues        ? 1 : 0,
    persona_mob_declining:  personaScore?.mobility_trend === 'declining' ? 1 : 0,
    persona_routine_broken: personaScore?.routine_disruption  ? 1 : 0,
  };
}

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const engineerFeaturesTool = createTool({
  id: 'engineer-features',
  description:
    'Transforms the merged dataset + persona scores into numeric features' +
    ' ready for LightGBM. One feature line per unique citizen.',

  inputSchema: z.object({
    rows: z.array(z.record(z.string(), z.any())).describe(
      'Merged dataset returned by join-sources'
    ),
    personaScores: z.array(z.record(z.string(), z.any())).optional().describe(
      'Scores returned by parse-personas'
    ),
  }),

  outputSchema: z.object({
    features: z.array(featureRowSchema),
    nCitizens: z.number(),
    featureNames: z.array(z.string()),
  }),

  execute: async (context) => {
    const { rows, personaScores = [] } = context;

    // Index personas by user_id
    const personaMap: Record<string, any> = {};
    personaScores.forEach((p: any) => { personaMap[p.user_id] = p; });

    // Group events by citizen
    const byUser: Record<string, any[]> = {};
    rows.forEach((row: any) => {
      if (!byUser[row.user_id]) byUser[row.user_id] = [];
      byUser[row.user_id].push(row);
    });

    // Calculate features for each citizen
    const features: FeatureRow[] = Object.entries(byUser).map(([userId, events]) =>
      buildFeaturesForUser(userId, events, personaMap[userId])
    );

    const featureNames = Object.keys(features[0] || {}).filter(k => k !== 'user_id');

    return { features, nCitizens: features.length, featureNames };
  },
});
