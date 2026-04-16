/**
 * src/langfuseTracker.ts
 * ───────────────────────
 * Central Langfuse tracking module for the Reply Mirror hackathon.
 * Records LLM traces for billing / metrics (since Reply measures cost via session IDs).
 */

import 'dotenv/config';
import { ulid } from 'ulid';
import { Langfuse } from 'langfuse';

// ── Globals ──────────────────────────────────────────────────────────────────
export const langfuse = new Langfuse({
  publicKey: process.env.LANGFUSE_PUBLIC_KEY,
  secretKey: process.env.LANGFUSE_SECRET_KEY,
  baseUrl: process.env.LANGFUSE_HOST || "https://us.cloud.langfuse.com",
});

// Reply specific format: {TEAM_NAME}-{ULID}
export const CURRENT_SESSION_ID = `${process.env.TEAM_NAME || 'antigravity'}-${ulid()}`;

export function getSessionId(): string {
  return CURRENT_SESSION_ID;
}

/**
 * Creates / updates the root trace for the given agent and level.
 */
export function tagTrace(agentName: string, level: number) {
  const trace = langfuse.trace({
    sessionId: CURRENT_SESSION_ID,
    name: agentName,
    metadata: {
      agent: agentName,
      level: level,
      team: process.env.TEAM_NAME || 'antigravity',
    },
  });
  return trace;
}

/**
 * Flush all traces before closing the app.
 */
export async function flush(): Promise<void> {
  await langfuse.flushAsync();
  console.log(`[Langfuse] Traces envoyées — session : ${CURRENT_SESSION_ID}`);
}

/**
 * Approximates cost locally (not required for Reply's backend, but good for debug).
 * The official score is computed server-side by Reply based on our sesson_id.
 */
export async function printSessionCost(): Promise<void> {
  console.log(`[Langfuse] Coût et telemetry en cours de traitement par Reply pour la session ${CURRENT_SESSION_ID}`);
}
