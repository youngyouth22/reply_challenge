import { createTool } from '@mastra/core/tools';
import { z } from 'zod';
import * as fs from 'fs';

// ─── Output schemas ──────────────────────────────────────────────────────────

const mergedRowSchema = z.object({
  user_id: z.string(),
  event_id: z.string(),
  event_type: z.string(),
  physical_activity_index: z.number(),
  sleep_quality_index: z.number(),
  environmental_exposure: z.number(),
  timestamp: z.string(),
  // users.json fields
  birth_year: z.number().optional(),
  job: z.string().optional(),
  residence_city: z.string().optional(),
  residence_lat: z.number().optional(),
  residence_lng: z.number().optional(),
  // GPS field closest in time
  nearest_city: z.string().optional(),
  nearest_lat: z.number().optional(),
  nearest_lng: z.number().optional(),
});

// ─── Tool ────────────────────────────────────────────────────────────────────

export const joinSourcesTool = createTool({
  id: 'join-sources',
  description:
    'Reads and merges status.csv, locations.json, and users.json into a single dataset.' +
    ' Handles critical mapping CitizenID (CSV) ↔ user_id (JSON).',

  inputSchema: z.object({
    statusPath:    z.string().describe('Path to status.csv'),
    locationsPath: z.string().describe('Path to locations.json'),
    usersPath:     z.string().describe('Path to users.json'),
  }),

  outputSchema: z.object({
    rows:  z.array(mergedRowSchema),
    nRows: z.number(),
    // All raw GPS pings per user (for deep mobility analysis)
    locationPings: z.record(z.string(), z.array(z.object({
      lat: z.number(),
      lng: z.number(),
      timestamp: z.string(),
    }))),
  }),

  execute: async (context) => {
    const { statusPath, locationsPath, usersPath } = context;

    // ── 1. Read status.csv ──────────────────────────────────────────────────
    const csvRaw   = fs.readFileSync(statusPath, 'utf-8');
    const csvLines = csvRaw.trim().split('\n');
    const headers  = csvLines[0].split(',').map(h => h.trim());

    const statusRows = csvLines.slice(1).map(line => {
      const vals = line.split(',');
      return Object.fromEntries(headers.map((h, i) => [h, vals[i]?.trim() ?? '']));
    });

    // ── 2. Read users.json ──────────────────────────────────────────────────
    const users: any[] = JSON.parse(fs.readFileSync(usersPath, 'utf-8'));
    // Index by user_id for O(1) lookup
    const usersMap: Record<string, any> = {};
    users.forEach(u => { usersMap[u.user_id] = u; });

    // ── 3. Read locations.json ──────────────────────────────────────────────
    const locations: any[] = JSON.parse(fs.readFileSync(locationsPath, 'utf-8'));
    // Group by user_id
    const locsByUser: Record<string, any[]> = {};
    locations.forEach(loc => {
      if (!locsByUser[loc.user_id]) locsByUser[loc.user_id] = [];
      locsByUser[loc.user_id].push(loc);
    });

    // ── 4. Merge ────────────────────────────────────────────────────────────
    const rows = statusRows.map(row => {
      // CRITICAL CORRECTION: CitizenID in CSV = user_id in JSON
      const userId = row['CitizenID'] || row['citizen_id'] || row['user_id'] || '';

      const userInfo = usersMap[userId] || {};
      const eventTime = new Date(row['Timestamp'] || row['timestamp']).getTime();

      // Find the closest GPS location in time for this citizen
      const userLocs = locsByUser[userId] || [];
      let nearest: any = null;
      let minDiff = Infinity;
      userLocs.forEach(loc => {
        const diff = Math.abs(new Date(loc.timestamp).getTime() - eventTime);
        if (diff < minDiff) { minDiff = diff; nearest = loc; }
      });

      return {
        user_id:                   userId,
        event_id:                  row['EventID'] || row['event_id'] || '',
        event_type:                row['EventType'] || row['event_type'] || '',
        physical_activity_index:   parseFloat(row['PhysicalActivityIndex'] || row['physical_activity_index'] || '0'),
        sleep_quality_index:       parseFloat(row['SleepQualityIndex'] || row['sleep_quality_index'] || '0'),
        environmental_exposure:    parseFloat(row['EnvironmentalExposureLevel'] || row['environmental_exposure'] || '0'),
        timestamp:                 row['Timestamp'] || row['timestamp'] || '',
        // Users
        birth_year:   userInfo.birth_year  ? parseInt(userInfo.birth_year)  : undefined,
        job:          userInfo.job         || undefined,
        residence_city: userInfo.residence?.city || undefined,
        residence_lat:  userInfo.residence?.lat  ? parseFloat(userInfo.residence.lat) : undefined,
        residence_lng:  userInfo.residence?.lng  ? parseFloat(userInfo.residence.lng) : undefined,
        // GPS closest
        nearest_city: nearest?.city || undefined,
        nearest_lat:  nearest?.lat  || undefined,
        nearest_lng:  nearest?.lng  || undefined,
      } satisfies z.infer<typeof mergedRowSchema>;
    });

    return { rows, nRows: rows.length, locationPings: locsByUser };
  },
});
