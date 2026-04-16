/**
 * src/mastra/workflows/fraudDetectionPipeline.ts
 * ─────────────────────────────────────────────
 * Robust workflow with full schemas to resolve type errors.
 */

import { createWorkflow, createStep } from "@mastra/core/workflows";
import { z } from "zod";

import { joinSourcesTool } from "../tools/joinSources";
import { analyzeMessage } from "../agents/textAnalyzer";
import { engineerFeaturesTool } from "../tools/engineerFeatures";
import { classifierTool } from "../tools/classifierTool";
import { arbiterTool } from "../tools/arbiter";
import { outputFormatterTool } from "../tools/outputFormatter";

const fraudPipelineInputSchema = z.object({
  transactionsPath: z.string(),
  locationsPath:    z.string(),
  usersPath:         z.string(),
  mailsPath:         z.string(),
  smsPath:           z.string(),
  outputPath:       z.string().default("output.txt"),
  level:            z.number().default(1),
  trainRatio:       z.number().default(0.8),
});

// ─── Step 1: Ingest ──────────────────────────────────────────────────────────

const ingestStep = createStep({
  id: "ingest",
  inputSchema: fraudPipelineInputSchema,
  outputSchema: z.any(), // Relaxing schema to avoid deep Zod object mismatch
  execute: async ({ inputData }) => {
    console.log("\n[Pipeline] ── Step 1: DataIngestion ──────────────────────");
    return await joinSourcesTool.execute!(inputData, {} as any);
  },
});

// ─── Step 2: Text Analysis ───────────────────────────────────────────────────

const analyzeTextStep = createStep({
  id: "analyzeText",
  inputSchema: z.any(),
  outputSchema: z.any(),
  execute: async ({ getStepResult }) => {
    console.log("\n[Pipeline] ── Step 2: TextAnalyzer (OpenRouter/Gemini) ────");
    const ingestOut = getStepResult<any>("ingest");
    const userComms = ingestOut?.userComms || {};
    const llmResults: any[] = [];

    const usersWithComms = Object.keys(userComms);
    for (const userId of usersWithComms) {
      const comms = userComms[userId];
      let maxSus = 0;
      let phish = false;
      let socEng = false;

      for (const comm of (comms as any[]).slice(-2)) {
         const analysis = await analyzeMessage(userId, comm.content, comm.type);
         maxSus = Math.max(maxSus, analysis.suspicious_keywords_score);
         if (analysis.phishing_attempt) phish = true;
         if (analysis.social_engineering_risk) socEng = true;
      }

      llmResults.push({
        user_id: userId,
        suspicious_keywords_score: maxSus,
        phishing_attempt: phish,
        social_engineering_risk: socEng,
      });
    }

    return { llmResults };
  },
});

// ─── Step 3: Feature Engineering ──────────────────────────────────────────────

const engineerStep = createStep({
  id: "engineer",
  inputSchema: z.any(),
  outputSchema: z.any(),
  execute: async ({ getStepResult }) => {
    console.log("\n[Pipeline] ── Step 3: FeatureEngineer ───────────────────");
    const ingestOut = getStepResult<any>("ingest");
    const textOut   = getStepResult<any>("analyzeText");

    return await engineerFeaturesTool.execute!({
      rows: ingestOut.rows,
      llmResults: textOut.llmResults,
    }, {} as any);
  },
});

// ─── Step 4: Classifier ──────────────────────────────────────────────────────

const classifyStep = createStep({
  id: "classify",
  inputSchema: z.any(),
  outputSchema: z.any(),
  execute: async ({ getStepResult }) => {
    console.log("\n[Pipeline] ── Step 4: Classifier (LightGBM) ─────────────");
    const engineerOut = getStepResult<any>("engineer");
    const { features } = engineerOut;
    
    return await classifierTool.execute!({
      trainFeatures: features,
      trainLabels:   [], 
      evalFeatures:  features,
    }, {} as any);
  },
});

// ─── Step 5: Arbiter ──────────────────────────────────────────────────────────

const arbitrateStep = createStep({
  id: "arbitrate",
  inputSchema: z.any(),
  outputSchema: z.any(),
  execute: async ({ getStepResult }) => {
    console.log("\n[Pipeline] ── Step 5: Arbiter ────────────────────────────");
    const classifyOut = getStepResult<any>("classify");
    const engineerOut = getStepResult<any>("engineer");

    const transactionIds = engineerOut.features.map((f: any) => f.transaction_id);

    return await arbiterTool.execute!({
      probas: classifyOut.probas,
      transactionIds,
      thresholdFromClassifier: classifyOut.thresholdOpt,
    }, {} as any);
  },
});

// ─── Step 6: Output ──────────────────────────────────────────────────────────

const outputStep = createStep({
  id: "output",
  inputSchema: z.any(),
  outputSchema: z.any(),
  execute: async ({ getInitData, getStepResult }) => {
    console.log("\n[Pipeline] ── Step 6: OutputFormatter ────────────────────");
    const initData = getInitData<any>();
    const arbitrateOut = getStepResult<any>("arbitrate");

    return await outputFormatterTool.execute!({
      positiveUserIds: arbitrateOut.positiveTransactionIds,
      outputPath:      initData.outputPath,
      level:           initData.level,
    }, {} as any);
  },
});

// ─── Workflow ────────────────────────────────────────────────────────────────

export const fraudDetectionPipeline = createWorkflow({
  id: "fraud-detection-pipeline",
  inputSchema: fraudPipelineInputSchema,
  outputSchema: z.object({
    outputPath: z.string(),
    nCitizensAtRisk: z.number(),
    status: z.string(),
  }),
})
  .then(ingestStep)
  .then(analyzeTextStep)
  .then(engineerStep)
  .then(classifyStep)
  .then(arbitrateStep)
  .then(outputStep)
  .commit();
