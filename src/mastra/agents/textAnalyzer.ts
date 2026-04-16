/**
 * src/mastra/agents/textAnalyzer.ts
 * ──────────────────────────────────
 * Mastra Agent — Financial Fraud & Phishing Analyzer
 *
 * This agent analyzes emails and SMS messages to detect:
 * • Phishing attempts (fake links, urgent tone)
 * • Social engineering (impersonation, pressure)
 * • Fraudulent intent
 *
 * It uses google/gemini-2.0-flash via OpenRouter for high-speed, accurate analysis.
 */

import { Agent } from '@mastra/core/agent';
import { createOpenRouter } from '@openrouter/ai-sdk-provider';
import { z } from 'zod';
import { tagTrace } from '../../langfuseTracker';

// ─── OpenRouter provider ──────────────────────────────────────────────────────

const openrouter = createOpenRouter({
  apiKey: process.env.OPENROUTER_API_KEY!,
  fetch: (url, options) => {
    return fetch(url, {
      ...options,
      signal: AbortSignal.timeout(60000), 
    });
  },
});

// ─── Output Schema ────────────────────────────────────────────────────────────

export const textAnalysisSchema = z.object({
  user_id:                  z.string(),
  suspicious_keywords_score: z.number().min(0).max(1),
  social_engineering_risk:  z.boolean(),
  phishing_attempt:         z.boolean(),
  urgency_level:            z.enum(['low', 'medium', 'high']),
  summary:                  z.string(),
});

export type TextAnalysis = z.infer<typeof textAnalysisSchema>;

// ─── System Instructions ──────────────────────────────────────────────────────

const TEXT_ANALYZER_SYSTEM_INSTRUCTIONS = `You are an elite Cyber-Security and Financial Fraud Analyst.
Your task is to analyze intercepted communications (Mails and SMS) to detect fraudulent activity targeting a specific user.

## Analysis Criteria

1. **Phishing Detection**: Look for suspicious URLs, spoofed senders (e.g., "Amaz0n", "Paypa1"), and requests for sensitive information.
2. **Social Engineering**: Identify tactics like creating a false sense of urgency, impersonating official authorities, or offering unexpected rewards.
3. **Behavioral Context**: Correlate the message content with typical fraud patterns (e.g., "unusual login", "account locked", "payment failed").

## Risk Indicators

- **suspicious_keywords_score**: A value from 0 to 1 based on the density of red-flag terms (urgent, verify, alert, win, prize, blocked).
- **social_engineering_risk**: True if the message uses psychological manipulation.
- **phishing_attempt**: True if there is a clear attempt to steal credentials or redirect to a fake site.
- **urgency_level**: 'high' if the message demands immediate action (within minutes/hours).

## Output Format

Return ONLY a valid JSON object. No preamble.
{
  "suspicious_keywords_score": float (0-1),
  "social_engineering_risk": boolean,
  "phishing_attempt": boolean,
  "urgency_level": "low" | "medium" | "high",
  "summary": "Short 1-sentence analysis"
}`;

// ─── The Text Analyzer Agent ──────────────────────────────────────────────────

export const textAnalyzerAgent = new Agent({
  id: 'text-analyzer-agent',
  name: 'textAnalyzerAgent',
  instructions: TEXT_ANALYZER_SYSTEM_INSTRUCTIONS,
  model: openrouter('google/gemini-2.0-flash-001'),
});

// ─── Helper function for batch analysis ───────────────────────────────────────

/**
 * Analyzes a message (SMS or Mail) for a specific user.
 */
export async function analyzeMessage(
  userId: string,
  content: string,
  type: 'sms' | 'mail'
): Promise<TextAnalysis> {
  const currentLevel = parseInt(process.env.CURRENT_LEVEL || '1', 10);
  const trace = tagTrace("TextAnalyzer", currentLevel);
  const prompt = `User ID: ${userId}\nMessage Type: ${type.toUpperCase()}\n\n### MESSAGE CONTENT:\n${content}`;
  
  const generation = trace.generation({
    name: "analyze_text_message",
    model: "google/gemini-2.0-flash-001",
    input: prompt,
  });

  try {
    const response = await textAnalyzerAgent.generate([{ role: 'user', content: prompt }]);

    generation.end({
      output: response.text,
      usage: {
        totalTokens: response.usage?.totalTokens || 0,
        promptTokens: (response.usage as any)?.promptTokens || 0,
        completionTokens: (response.usage as any)?.completionTokens || 0
      }
    });

    const raw = response.text ?? '';
    const jsonMatch = raw.match(/\{[\s\S]*\}/);
    const cleaned = jsonMatch ? jsonMatch[0].trim() : raw.trim();

    const data = JSON.parse(cleaned);

    return {
      user_id:                  userId,
      suspicious_keywords_score: data.suspicious_keywords_score ?? 0,
      social_engineering_risk:  !!data.social_engineering_risk,
      phishing_attempt:         !!data.phishing_attempt,
      urgency_level:            data.urgency_level            ?? 'low',
      summary:                  data.summary                  ?? '',
    };
  } catch (err) {
    console.error(`[TextAnalyzerAgent] Error for ${userId}:`, err);
    return {
      user_id:                  userId,
      suspicious_keywords_score: 0,
      social_engineering_risk:  false,
      phishing_attempt:         false,
      urgency_level:            'low',
      summary:                  'Analysis failed, default safe result returned.',
    };
  }
}
