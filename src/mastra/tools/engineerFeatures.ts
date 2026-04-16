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
  specialist_ratio:      z.number(),   // % of 'specialist consultation' (escalation signal)
  followup_ratio:        z.number(),   // % of 'follow-up assessment' (monitoring signal)
  // GPS mobility features (basic)
  n_distinct_cities:     z.number(),
  pct_home_city:         z.number(),   // 0=never at home, 1=always
  loc_frequency:         z.number(),   // total nb GPS localizations
  // GPS mobility features (DEEP — temporal analysis)
  radius_of_gyration:    z.number(),   // sqrt(mean squared distance from home) in km
  mean_dist_from_home:   z.number(),   // average GPS distance from home in km
  max_dist_from_home:    z.number(),   // max distance ever reached
  home_concentration:    z.number(),   // fraction of pings within 5km of home
  mobility_decline_ratio:z.number(),   // late_90d_mean_dist / early_90d_mean_dist (< 1 = declining)
  late_ping_density:     z.number(),   // pings in last 90d vs total (0.5=stable, <0.5=slowing down)
  max_inactivity_gap_h:  z.number(),   // max hours without any GPS ping (recent 90d)
  inter_ping_gap_mean_h: z.number(),   // mean inter-ping gap in hours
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

/** Haversine distance in km between two GPS coordinates */
function haversine(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) *
    Math.sin(dLon / 2) ** 2;
  return R * 2 * Math.asin(Math.sqrt(a));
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

/**
 * Deep GPS mobility analysis.
 * Computes temporal features comparing early vs late period (first/last 90 days).
 * Returns rich mobility indicators that capture behavioral decline.
 */
function computeMobilityFeatures(
  locationEvents: any[],  // GPS pings for this user (from locations.json)
  homeLat: number,
  homeLng: number,
): {
  radius_of_gyration:    number;
  mean_dist_from_home:   number;
  max_dist_from_home:    number;
  home_concentration:    number;
  mobility_decline_ratio:number;
  late_ping_density:     number;
  max_inactivity_gap_h:  number;
  inter_ping_gap_mean_h: number;
} {
  // Neutral fallback if no GPS data
  const neutral = {
    radius_of_gyration:    0,
    mean_dist_from_home:   0,
    max_dist_from_home:    0,
    home_concentration:    0.5,
    mobility_decline_ratio:1.0,
    late_ping_density:     0.5,
    max_inactivity_gap_h:  0,
    inter_ping_gap_mean_h: 0,
  };

  if (!locationEvents || locationEvents.length < 2) return neutral;

  // Sort by ascending timestamp
  const sorted = [...locationEvents].sort(
    (a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime()
  );

  const times = sorted.map(l => new Date(l.timestamp).getTime());
  const dists = sorted.map(l => haversine(l.lat, l.lng, homeLat, homeLng));

  // Radius of gyration = sqrt(mean squared distance from home)
  const meanSqDist = dists.reduce((s, d) => s + d * d, 0) / dists.length;
  const radius_of_gyration = Math.sqrt(meanSqDist);
  const mean_dist_from_home = mean(dists);
  const max_dist_from_home  = maxVal(dists);

  // Home concentration: fraction of pings within 5 km of home
  const home_concentration = dists.filter(d => d < 5).length / dists.length;

  // Inter-ping gaps in hours
  const gaps_h = [];
  for (let i = 1; i < times.length; i++) {
    gaps_h.push((times[i] - times[i - 1]) / 3_600_000);
  }
  const inter_ping_gap_mean_h = mean(gaps_h);

  // ── Temporal mobility trend ────────────────────────────────────────────────
  // Compare mean distance in first 90 days vs last 90 days.
  // A sharp drop (ratio << 1) = strong signal of behavioural decline.
  const WINDOW_MS = 90 * 24 * 3_600_000;
  const t_start = times[0];
  const t_end   = times[times.length - 1];

  const early_dists = dists.filter((_, i) => times[i] <= t_start + WINDOW_MS);
  const late_dists  = dists.filter((_, i) => times[i] >= t_end   - WINDOW_MS);

  const early_mean = mean(early_dists) || 0;
  const late_mean  = mean(late_dists)  || 0;

  // Ratio: < 0.5 = major decline, ~1.0 = stable, > 1.5 = increasing
  const mobility_decline_ratio = early_mean > 1
    ? late_mean / early_mean
    : 1.0;  // neutral if early activity was already zero

  // Ping density in last 90 days vs total (< 0.4 = freq dropping)
  const late_pings  = sorted.filter(l => new Date(l.timestamp).getTime() >= t_end - WINDOW_MS).length;
  const late_ping_density = late_pings / sorted.length;

  // Max inactivity gap in last 90 days (long gaps = isolation bursts)
  const late_gaps_h = gaps_h.filter((_, i) => times[i + 1] >= t_end - WINDOW_MS);
  const max_inactivity_gap_h = late_gaps_h.length ? maxVal(late_gaps_h) : 0;

  return {
    radius_of_gyration,
    mean_dist_from_home,
    max_dist_from_home,
    home_concentration,
    mobility_decline_ratio,
    late_ping_density,
    max_inactivity_gap_h,
    inter_ping_gap_mean_h,
  };
}

// ─── Feature engineering for a single citizen ───────────────────────────────

function buildFeaturesForUser(
  userId: string,
  events: any[],
  personaScore: any,
  locationEvents: any[],  // GPS pings from locations.json for this user
  homeLat: number,
  homeLng: number,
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

  // Event type ratios
  const nEvents = sorted.length;
  const coachingCount   = sorted.filter(e => e.event_type === 'lifestyle coaching session').length;
  const screeningCount  = sorted.filter(e => e.event_type === 'preventive screening').length;
  const specialistCount = sorted.filter(e => e.event_type === 'specialist consultation').length;
  const followupCount   = sorted.filter(e => e.event_type === 'follow-up assessment').length;

  // Basic GPS features (from merged status rows)
  const cities       = sorted.map(e => e.nearest_city).filter(Boolean) as string[];
  const nDistinct    = new Set(cities).size;
  const residenceCity = sorted[0]?.residence_city || '';
  const pctHome      = cities.length
    ? cities.filter(c => c === residenceCity).length / cities.length
    : 0.5;
  const locFrequency = cities.length;

  // Deep GPS mobility analysis (from locations.json)
  const mobility = computeMobilityFeatures(locationEvents, homeLat, homeLng);

  // Age: dynamic from current year
  const birthYear = sorted[0]?.birth_year;
  const currentYear = new Date().getFullYear();
  const age = birthYear ? currentYear - birthYear : 35;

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
    // Behavioral (event types)
    n_events:        nEvents,
    coaching_ratio:  coachingCount   / (nEvents || 1),
    screening_ratio: screeningCount  / (nEvents || 1),
    specialist_ratio:specialistCount / (nEvents || 1),
    followup_ratio:  followupCount   / (nEvents || 1),
    // Basic GPS
    n_distinct_cities: nDistinct,
    pct_home_city:     pctHome,
    loc_frequency:     locFrequency,
    // Deep GPS mobility
    radius_of_gyration:    mobility.radius_of_gyration,
    mean_dist_from_home:   mobility.mean_dist_from_home,
    max_dist_from_home:    mobility.max_dist_from_home,
    home_concentration:    mobility.home_concentration,
    mobility_decline_ratio:mobility.mobility_decline_ratio,
    late_ping_density:     mobility.late_ping_density,
    max_inactivity_gap_h:  mobility.max_inactivity_gap_h,
    inter_ping_gap_mean_h: mobility.inter_ping_gap_mean_h,
    // Demographic
    age,
    job_risk_encoded: encodeJobRisk(sorted[0]?.job),
    // Personas (LLM Agent output)
    persona_risk_score:     personaScore?.risk_score          ?? 5,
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
    // All raw GPS pings per user from locations.json (for deep analysis)
    locationPings: z.record(z.string(), z.array(z.record(z.string(), z.any()))).optional().describe(
      'Map userId → array of {lat, lng, timestamp} pings from locations.json'
    ),
  }),

  outputSchema: z.object({
    features: z.array(featureRowSchema),
    nCitizens: z.number(),
    featureNames: z.array(z.string()),
  }),

  execute: async (context) => {
    const { rows, personaScores = [], locationPings = {} } = context;

    // Index personas by user_id
    const personaMap: Record<string, any> = {};
    personaScores.forEach((p: any) => { personaMap[p.user_id] = p; });

    // Group status events by citizen
    const byUser: Record<string, any[]> = {};
    rows.forEach((row: any) => {
      if (!byUser[row.user_id]) byUser[row.user_id] = [];
      byUser[row.user_id].push(row);
    });

    // Build a user→home coordinates index (from first event's residence data)
    const homeCoords: Record<string, { lat: number; lng: number }> = {};
    rows.forEach((row: any) => {
      if (row.user_id && row.residence_lat && row.residence_lng && !homeCoords[row.user_id]) {
        homeCoords[row.user_id] = {
          lat: typeof row.residence_lat === 'number' ? row.residence_lat : parseFloat(row.residence_lat),
          lng: typeof row.residence_lng === 'number' ? row.residence_lng : parseFloat(row.residence_lng),
        };
      }
    });

    // Use real GPS pings from locations.json if available (preferred),
    // otherwise fall back to nearest_lat/lng from the status join.
    const locationsByUser: Record<string, any[]> = {};

    // Priority 1: real pings from locationPings (locations.json)
    Object.entries(locationPings as Record<string, any[]>).forEach(([uid, pings]) => {
      locationsByUser[uid] = pings.map((p: any) => ({
        lat:       typeof p.lat === 'number' ? p.lat : parseFloat(p.lat),
        lng:       typeof p.lng === 'number' ? p.lng : parseFloat(p.lng),
        timestamp: p.timestamp,
      }));
    });

    // Priority 2 (fallback): nearest_lat/lng from status join (1 point per event)
    rows.forEach((row: any) => {
      if (row.user_id && !locationsByUser[row.user_id] && row.nearest_lat != null && row.nearest_lng != null) {
        if (!locationsByUser[row.user_id]) locationsByUser[row.user_id] = [];
        locationsByUser[row.user_id].push({
          lat:       typeof row.nearest_lat === 'number' ? row.nearest_lat : parseFloat(row.nearest_lat),
          lng:       typeof row.nearest_lng === 'number' ? row.nearest_lng : parseFloat(row.nearest_lng),
          timestamp: row.timestamp,
        });
      }
    });

    // Calculate features for each citizen
    const features: FeatureRow[] = Object.entries(byUser).map(([userId, events]) => {
      const home = homeCoords[userId] ?? { lat: 0, lng: 0 };
      const locs = locationsByUser[userId] ?? [];
      return buildFeaturesForUser(userId, events, personaMap[userId], locs, home.lat, home.lng);
    });

    const featureNames = Object.keys(features[0] || {}).filter(k => k !== 'user_id');
    const usingRealPings = Object.keys(locationPings as object).length > 0;
    console.log(`[FeatureEngineer] ${features.length} citizens, ${featureNames.length} features (GPS: ${usingRealPings ? 'real pings from locations.json' : 'fallback nearest-point'})`);

    return { features, nCitizens: features.length, featureNames };
  },
});
