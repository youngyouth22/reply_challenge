import { createTool } from '@mastra/core/tools';
import { z } from 'zod';
import * as fs from 'fs';
import * as path from 'path';

export const outputFormatterTool = createTool({
  id: 'write-output',
  description:
    'Takes the list of CitizenIDs classified as 1 (at risk) and writes the' +
    ' output.txt file in the exact format expected by the Reply Mirror hackathon.' +
    ' One CitizenID per line, ASCII, no commas or spaces.',

  inputSchema: z.object({
    positiveUserIds: z.array(z.string()).describe(
      'List of CitizenIDs to include in the submission file (class 1 only)'
    ),
    outputPath: z.string().default('output.txt').describe(
      'Output file path'
    ),
    level: z.number().optional().describe(
      'Level number (1, 2, or 3) — to name the file if needed'
    ),
  }),

  outputSchema: z.object({
    outputPath:      z.string(),
    nCitizensAtRisk: z.number(),
    preview:         z.array(z.string()),
    isValid:         z.boolean(),
    validationErrors: z.array(z.string()),
    status:          z.string(),
  }),

  execute: async (context) => {
    const { positiveUserIds, outputPath = 'output.txt', level } = context;

    // Resolve filename based on level
    const resolvedPath: string = level
      ? outputPath.replace('.txt', `_level${level}.txt`)
      : outputPath;

    const validationErrors: string[] = [];

    // ── ID Validation ────────────────────────────────────────────────────────
    const cleanIds: string[] = [];
    positiveUserIds.forEach((id: string, i: number) => {
      if (!id || typeof id !== 'string') {
        validationErrors.push(`Index ${i}: Empty or invalid ID`);
        return;
      }
      const trimmed = id.trim();
      if (trimmed.includes(' ') || trimmed.includes(',') || trimmed.includes('\n')) {
        validationErrors.push(`Index ${i}: ID '${trimmed}' contains forbidden characters`);
        return;
      }
      if (trimmed.length === 0) {
        validationErrors.push(`Index ${i}: Empty ID after trim`);
        return;
      }
      cleanIds.push(trimmed);
    });

    // ── Deduplicate (just in case) ───────────────────────────────────────────
    const uniqueIds = [...new Set(cleanIds)];
    if (uniqueIds.length !== cleanIds.length) {
      console.warn(`[OutputFormatter] ${cleanIds.length - uniqueIds.length} duplicates removed`);
    }

    // ── Write ASCII file ─────────────────────────────────────────────────────
    // Format: one CitizenID per line, ended by \n
    const content = uniqueIds.join('\n') + (uniqueIds.length > 0 ? '\n' : '');

    const dir = path.dirname(path.resolve(resolvedPath));
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });

    fs.writeFileSync(resolvedPath, content, { encoding: 'ascii' });

    // ── Verification after write ─────────────────────────────────────────────
    const written    = fs.readFileSync(resolvedPath, 'ascii');
    const writtenIds = written.trim().split('\n').filter(l => l.trim());

    if (writtenIds.length !== uniqueIds.length) {
      validationErrors.push(`Verification failed: ${writtenIds.length} lines written vs ${uniqueIds.length} expected`);
    }

    const isValid = validationErrors.length === 0;

    console.log(`[OutputFormatter] File written: ${resolvedPath}`);
    console.log(`[OutputFormatter] ${uniqueIds.length} citizens at risk`);
    if (!isValid) {
      console.error(`[OutputFormatter] Validation errors:`, validationErrors);
    }

    return {
      outputPath:       resolvedPath,
      nCitizensAtRisk:  uniqueIds.length,
      preview:          uniqueIds.slice(0, 10),     // First 10 for quick verification
      isValid,
      validationErrors,
      status: isValid ? 'OK — ready for submission' : 'WARNING — check errors',
    };
  },
});
