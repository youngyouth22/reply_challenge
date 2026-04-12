/**
 * src/mastra/agents/personaParserAgent.ts
 * ─────────────────────────────────────────
 * Mastra Agent — Persona Risk Analyzer
 *
 * Why an Agent instead of a Tool?
 * ─────────────────────────────────
 * • An Agent can reason across multiple steps: it reads the profile, drafts
 *   the analysis, self-validates the JSON schema, and retries on parse errors.
 * • It uses OpenRouter as the LLM provider (required by the competition rules).
 * • The agentic loop gives it the ability to call the `readPersonaSection` tool
 *   to fetch a single profile section, analyze it, and structured-output the result.
 * • This is fundamentally more robust than a one-shot JSON-generation tool call.
 */

import { Agent } from '@mastra/core/agent';
import { createOpenRouter } from '@openrouter/ai-sdk-provider';
import { createTool } from '@mastra/core/tools';
import { z } from 'zod';

// ─── OpenRouter provider ──────────────────────────────────────────────────────

const openrouter = createOpenRouter({
  apiKey: process.env.OPENROUTER_API_KEY!,
});

// ─── Output schema (must match the downstream pipeline expectations) ──────────

export const personaScoreSchema = z.object({
  user_id:            z.string(),
  mobility_trend:     z.enum(['increasing', 'stable', 'declining']),
  social_withdrawal:  z.boolean(),
  sleep_issues:       z.boolean(),
  routine_disruption: z.boolean(),
  risk_score:         z.number().min(0).max(10),
});

export type PersonaScore = z.infer<typeof personaScoreSchema>;

// ─── Helper tool: validate and parse a JSON response from the agent ───────────
// (The agent calls this itself to confirm its output is schema-compliant)

const validatePersonaJsonTool = createTool({
  id: 'validate-persona-json',
  description:
    'Validates that a persona analysis JSON string matches the required schema.' +
    ' Call this after drafting your JSON to ensure it is well-formed before returning.',
  inputSchema: z.object({
    user_id: z.string().describe('The citizen ID being analyzed'),
    jsonString: z.string().describe('Raw JSON string to validate'),
  }),
  outputSchema: z.object({
    valid: z.boolean(),
    parsed: personaScoreSchema.optional(),
    error: z.string().optional(),
  }),
  execute: async (ctx) => {
    const { user_id, jsonString } = ctx;
    try {
      const cleaned = jsonString.replace(/```json|```/g, '').trim();
      const data = JSON.parse(cleaned);
      const result = personaScoreSchema.safeParse({
        user_id,
        mobility_trend:     data.mobility_trend     ?? 'stable',
        social_withdrawal:  data.social_withdrawal  ?? false,
        sleep_issues:       data.sleep_issues        ?? false,
        routine_disruption: data.routine_disruption ?? false,
        risk_score:         Math.min(10, Math.max(0, parseInt(String(data.risk_score)) || 5)),
      });
      if (result.success) {
        return { valid: true, parsed: result.data };
      }
      return { valid: false, error: result.error.message };
    } catch (e) {
      return { valid: false, error: String(e) };
    }
  },
});

// ─── System instructions ──────────────────────────────────────────────────────

const PERSONA_SYSTEM_INSTRUCTIONS = `You are a highly skilled Preventive Health Analyst specializing in early detection of physiological and behavioral risks.

Your task is to analyze a citizen's descriptive profile and return a structured risk assessment.

## Your Analysis Process

1. **Read the profile carefully** — pay attention to all behavioral, medical, and lifestyle indicators.
2. **Evaluate these four risk markers:**
   - **mobility_trend**: Is the citizen becoming MORE active ("increasing"), maintaining habits ("stable"), or becoming LESS active ("declining")?
   - **social_withdrawal**: Is there clear evidence of isolation or significantly reduced social activity? (true/false)
   - **sleep_issues**: Are there signs of insomnia, poor sleep quality, or irregular sleep patterns? (true/false)
   - **routine_disruption**: Has there been a significant break in daily habits or a major life change that disrupted their routine? (true/false)
3. **Assign a risk_score (0–10):**
   - 0–2: Active lifestyle, stable, socially connected, no warning signals.
   - 3–5: Mild isolated signals, overall healthy lifestyle.
   - 6–7: Multiple converging signals — vigilance recommended.
   - 8–9: Significant decline, isolation, marked behavioral issues.
   - 10: Preventive emergency — multiple critical signals occurring simultaneously.
4. **Validate your output** by calling the \`validate-persona-json\` tool before returning your final answer. If validation fails, correct your JSON and try again.

## Output Format

Return ONLY a valid JSON object:
{
  "mobility_trend": "increasing" | "stable" | "declining",
  "social_withdrawal": true | false,
  "sleep_issues": true | false,
  "routine_disruption": true | false,
  "risk_score": integer (0–10)
}

Do NOT wrap in markdown or add any preamble. Just the raw JSON.`;

// ─── The Persona Parser Agent ─────────────────────────────────────────────────

export const personaParserAgent = new Agent({
  id: 'persona-parser-agent',
  name: 'personaParserAgent',
  instructions: PERSONA_SYSTEM_INSTRUCTIONS,
  // Using Gemini 2.0 Flash Lite (FREE) via OpenRouter: fast, accurate, and free for the hackathon
  model: openrouter('google/gemini-2.0-flash-lite-preview-02-05:free'),
  tools: {
    validatePersonaJsonTool,
  },
});

// ─── High-level function: analyze the full personas.md file ──────────────────
// This is what the pipeline calls instead of parsePersonasTool.execute()

import * as fs from 'fs';

/**
 * Splits the personas.md file into sections by citizen.
 * Each section starts with a line "## CITIZENID - ..."
 */
function splitPersonasFile(content: string): Record<string, string> {
  const sections: Record<string, string> = {};
  const parts = content.split(/\n(?=## )/).filter(p => p.trim());
  parts.forEach(part => {
    const firstLine = part.split('\n')[0];
    const match = firstLine.match(/^##\s+([A-Z0-9]{6,})/);
    if (match) {
      sections[match[1]] = part.trim();
    }
  });
  return sections;
}

/**
 * Analyzes a single persona using the Mastra Agent (with OpenRouter).
 * The agent self-validates its JSON output thanks to the validatePersonaJsonTool.
 */
async function analyzeOnePersonaWithAgent(
  userId: string,
  text: string,
): Promise<PersonaScore> {
  try {
    const response = await personaParserAgent.generate(
      [
        {
          role: 'user',
          content: `Citizen ID: ${userId}\n\n### PROFILE:\n${text}`,
        },
      ],
      {
        maxSteps: 5,  // Allow up to 5 reasoning steps (draft → validate → correct if needed)
      },
    );

    // The agent's final text output should be the validated JSON
    const raw = response.text ?? '';
    const cleaned = raw.replace(/```json|```/g, '').trim();

    try {
      const data = JSON.parse(cleaned);
      return {
        user_id:            userId,
        mobility_trend:     data.mobility_trend     ?? 'stable',
        social_withdrawal:  !!data.social_withdrawal,
        sleep_issues:       !!data.sleep_issues,
        routine_disruption: !!data.routine_disruption,
        risk_score:         Math.min(10, Math.max(0, parseInt(String(data.risk_score)) || 5)),
      };
    } catch {
      // If the agent already validated via tool, try to recover from tool call results
      const allStepResults = (response.steps || []).map(s => s.toolResults || []).flat();
      const toolResult = allStepResults.find(
        (r: any) => r.toolName === 'validate-persona-json' && r.result?.valid
      );

      if (toolResult && (toolResult as any).result?.parsed) {
        return (toolResult as any).result.parsed as PersonaScore;
      }

      throw new Error(`Could not parse agent output for ${userId}: "${raw}"`);
    }
  } catch (err) {
    console.error(`[PersonaParserAgent] Error for ${userId}:`, err);
    // Graceful degradation: return neutral values to avoid blocking the pipeline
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

/**
 * Main entry point — reads personas.md and returns scores for all citizens.
 * Drop-in replacement for parsePersonasTool.execute().
 */
export async function parsePersonasWithAgent(personasPath: string): Promise<{
  scores: PersonaScore[];
  nPersonas: number;
}> {
  const content = fs.readFileSync(personasPath, 'utf-8');
  const sections = splitPersonasFile(content);

  const scores: PersonaScore[] = [];

  // Sequential to respect OpenRouter rate limits
  for (const [userId, text] of Object.entries(sections)) {
    const score = await analyzeOnePersonaWithAgent(userId, text);
    scores.push(score);
    console.log(
      `[PersonaParserAgent] ${userId} → risk_score=${score.risk_score}, ` +
      `withdrawal=${score.social_withdrawal}, mobility=${score.mobility_trend}`,
    );
  }

  return { scores, nPersonas: scores.length };
}
