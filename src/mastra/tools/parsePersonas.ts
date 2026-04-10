import { createTool } from '@mastra/core/tools';
import { z } from 'zod';
import * as fs from 'fs';
import Anthropic from '@anthropic-ai/sdk';

const client = new Anthropic();

// ─── Schemas ─────────────────────────────────────────────────────────────────

const personaScoreSchema = z.object({
  user_id:              z.string(),
  mobility_trend:       z.enum(['increasing', 'stable', 'declining']),
  social_withdrawal:    z.boolean(),
  sleep_issues:         z.boolean(),
  routine_disruption:   z.boolean(),
  risk_score:           z.number().min(0).max(10),
});

// ─── Helpers ─────────────────────────────────────────────────────────────────

/**
 * Splits the personas.md file into sections by citizen.
 * Each section starts with a line "## USER_ID - ..."
 */
function splitPersonasFile(content: string): Record<string, string> {
  const sections: Record<string, string> = {};
  // Split on level 2 headings
  const parts = content.split(/\n(?=## )/).filter(p => p.trim());
  parts.forEach(part => {
    const firstLine = part.split('\n')[0];
    // Extract ID (sequence of uppercase letters/digits at the beginning of the title)
    const match = firstLine.match(/^##\s+([A-Z0-9]{6,})/);
    if (match) {
      sections[match[1]] = part.trim();
    }
  });
  return sections;
}

/**
 * Prompt sent to Claude to analyze a persona profile.
 */
const PERSONA_PROMPT = `You are a highly skilled Preventive Health Analyst specializing in the early detection of physiological and behavioral risks.

Your task is to analyze a citizen's descriptive profile and extract structured risk indicators.

### INSTRUCTIONS:
1. Carefully read the citizen's profile provided below.
2. Evaluate specifically for the following markers:
   - Mobility trend (increasing, stable, declining)
   - Social withdrawal (evidence of isolation or reduced social activity)
   - Sleep issues (insomnia, poor quality, or irregular patterns)
   - Routine disruption (breaks in daily habits or significant life changes)
3. Assign a 'risk_score' from 0 to 10 based on these rules:
   - 0-2: Active lifestyle, stable, socially connected, no warning signals.
   - 3-5: Isolated minor signals, overall healthy lifestyle.
   - 6-7: Multiple converging signals, vigilance recommended.
   - 8-9: Significant decline, isolation, marked behavioral issues.
   - 10: Preventive emergency, multiple critical signals occurring simultaneously.

### OUTPUT FORMAT:
Return ONLY a valid JSON object. No markdown tags, no preamble, no explanation.
Strictly follow this schema:
{
  "mobility_trend": "increasing" | "stable" | "declining",
  "social_withdrawal": boolean,
  "sleep_issues": boolean,
  "routine_disruption": boolean,
  "risk_score": integer (0-10)
}

### PROFILE TO ANALYZE:
`;

async function analyzeOnepersona(userId: string, text: string): Promise<z.infer<typeof personaScoreSchema>> {
  try {
    const response = await client.messages.create({
      model: 'claude-haiku-4-5-20251001',   // Haiku = fast and economical for this simple task
      max_tokens: 256,
      messages: [{ role: 'user', content: PERSONA_PROMPT + text }],
    });

    const raw = response.content
      .filter((b: any) => b.type === 'text')
      .map((b: any) => (b as any).text)
      .join('');

    const cleaned = raw.replace(/```json|```/g, '').trim();
    const parsed = JSON.parse(cleaned);

    return {
      user_id:            userId,
      mobility_trend:     parsed.mobility_trend     ?? 'stable',
      social_withdrawal:  parsed.social_withdrawal  ?? false,
      sleep_issues:       parsed.sleep_issues        ?? false,
      routine_disruption: parsed.routine_disruption ?? false,
      risk_score:         Math.min(10, Math.max(0, parseInt(String(parsed.risk_score)) || 5)),
    };
  } catch (err) {
    // In case of error (JSON parsing failed, timeout...), return neutral values
    console.error(`[PersonaParser] Error for ${userId}:`, err);
    return {
      user_id:            userId,
      mobility_trend:     'stable',
      social_withdrawal:  false,
      sleep_issues:       false,
      routine_disruption: false,
      risk_score:         5,
    };
  }
}

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const parsePersonasTool = createTool({
  id: 'parse-personas',
  description:
    'Reads the personas.md file, analyzes each profile with Claude (Haiku),' +
    ' and returns structured risk scores for each citizen.' +
    ' This is the differentiating advantage vs. other teams.',

  inputSchema: z.object({
    personasPath: z.string().describe('Path to personas.md'),
  }),

  outputSchema: z.object({
    scores: z.array(personaScoreSchema),
    nPersonas: z.number(),
  }),

  execute: async (context) => {
    const { personasPath } = context;
    const content = fs.readFileSync(personasPath, 'utf-8');
    const sections = splitPersonasFile(content);

    const scores: z.infer<typeof personaScoreSchema>[] = [];

    // Analyze personas sequentially (avoid rate limiting)
    for (const [userId, text] of Object.entries(sections)) {
      const score = await analyzeOnepersona(userId, text);
      scores.push(score);
      console.log(`[PersonaParser] ${userId} → risk_score=${score.risk_score}, withdrawal=${score.social_withdrawal}`);
    }

    return { scores, nPersonas: scores.length };
  },
});
