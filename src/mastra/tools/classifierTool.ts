import { createTool } from '@mastra/core/tools';
import { z } from 'zod';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';
import * as path from 'path';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ─── Path to Python script ───────────────────────────────────────────────────

const PYTHON_SCRIPT = path.resolve(__dirname, '../../python/classifier.py');
const PYTHON_BIN    = process.env['PYTHON_BIN'] || 'python3';

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const classifierTool = createTool({
  id: 'train-and-predict',
  description:
    'Trains LightGBM (Python) on training features and returns' +
    ' risk probabilities P(y=1) for each citizen in the eval set.' +
    ' Uses TimeSeriesSplit for cross-validation.',

  inputSchema: z.object({
    trainFeatures: z.array(z.record(z.string(), z.any())).describe(
      'Citizen features with known labels (historical data)'
    ),
    trainLabels: z.array(z.number()).describe(
      '0/1 labels corresponding to trainFeatures'
    ),
    evalFeatures: z.array(z.record(z.string(), z.any())).describe(
      'Citizen features to predict (no labels)'
    ),
  }),

  outputSchema: z.object({
    probas:       z.array(z.number()).describe('P(y=1) for each eval citizen'),
    cvF1Mean:     z.number().describe('Mean F1 on temporal cross-validation'),
    thresholdOpt: z.number().describe('Optimal threshold found by F1 optimizer'),
    error:        z.string().optional(),
  }),

  execute: async (context) => {
    const { trainFeatures, trainLabels, evalFeatures } = context;

    if (!trainFeatures.length || !evalFeatures.length) {
      return { probas: evalFeatures.map(() => 0.5), cvF1Mean: 0, thresholdOpt: 0.5 };
    }

    const payload = JSON.stringify({ train_features: trainFeatures, train_labels: trainLabels, eval_features: evalFeatures });

    try {
      // Synchronous call to Python script
      // Payload is passed via stdin to avoid shell argument limits
      const stdout = execSync(
        `${PYTHON_BIN} "${PYTHON_SCRIPT}"`,
        {
          input:    payload,
          encoding: 'utf-8',
          maxBuffer: 50 * 1024 * 1024,  // 50 MB buffer
          timeout:   120_000,            // 2 minutes max
          env: {
            ...process.env,
            // Force inclusion of macOS user-level site-packages (using dynamic HOME)
            PYTHONPATH: `${process.env.PYTHONPATH || ''}:${process.env.HOME}/Library/Python/3.9/lib/python/site-packages`,
            // Fix for LightGBM on Apple Silicon Macs: point to Homebrew's libomp
            DYLD_LIBRARY_PATH: `${process.env.DYLD_LIBRARY_PATH || ''}:/opt/homebrew/lib:/opt/homebrew/opt/libomp/lib`
          },
        }
      );

      const result = JSON.parse(stdout.trim());

      if (result.error) {
        console.error('[ClassifierTool] Python Error:', result.error);
        return {
          probas:       evalFeatures.map(() => 0.5),
          cvF1Mean:     0,
          thresholdOpt: 0.5,
          error:        result.error,
        };
      }

      console.log(`[ClassifierTool] CV F1=${result.cv_f1_mean?.toFixed(4)}, optimal threshold=${result.threshold_opt}`);

      return {
        probas:       result.probas        ?? evalFeatures.map(() => 0.5),
        cvF1Mean:     result.cv_f1_mean    ?? 0,
        thresholdOpt: result.threshold_opt ?? 0.5,
      };
    } catch (err: any) {
      console.error('[ClassifierTool] Python exec error:', err.message);
      // Fallback: return 0.5 for all (neutral threshold)
      return {
        probas:       evalFeatures.map(() => 0.5),
        cvF1Mean:     0,
        thresholdOpt: 0.5,
        error:        err.message as string,
      };
    }
  },
});
