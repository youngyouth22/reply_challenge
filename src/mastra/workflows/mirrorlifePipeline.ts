// /**
//  * workflows/mirrorlifePipeline.ts
//  * ────────────────────────────────
//  * Main workflow for the Reply Mirror hackathon.
//  * Orchestrates the 7 agents in the correct order.
//  *
//  * Mastra v1 syntax: createWorkflow + createStep + .then() + .commit()
//  *
//  * DATA-FLOW NOTE
//  * ──────────────
//  * Mastra's .then() passes only the immediately preceding step's output to the
//  * next step's inputSchema. To share data across non-adjacent steps we use a
//  * "carry-forward" pattern: each step re-emits all fields that downstream steps
//  * will need, in addition to its own new outputs.
//  */

// import { createWorkflow, createStep } from "@mastra/core/workflows";
// import { z } from "zod";

// import { joinSourcesTool } from "../tools/joinSources";
// import { parsePersonasWithAgent } from "../agents/personaParserAgent";
// import { engineerFeaturesTool } from "../tools/engineerFeatures";
// import { driftMonitorTool } from "../tools/driftMonitor";
// import { classifierTool } from "../tools/classifierTool";
// import { arbiterTool } from "../tools/arbiter";
// import { adaptiveRetrainerTool } from "../tools/adaptiveRetrainer";
// import { outputFormatterTool } from "../tools/outputFormatter";

// // ─── Shared sub-schemas ───────────────────────────────────────────────────────

// const rowsSchema = z.array(z.record(z.string(), z.any()));
// const featureArraySchema = z.array(z.record(z.string(), z.any()));

// // ─── Workflow Input Schema ────────────────────────────────────────────────────

// const pipelineInputSchema = z.object({
//   statusPath: z.string().describe("Path to status.csv"),
//   locationsPath: z.string().describe("Path to locations.json"),
//   usersPath: z.string().describe("Path to users.json"),
//   personasPath: z.string().describe("Path to personas.md"),
//   outputPath: z.string().default("output.txt").describe("Submission file path"),
//   level: z.number().default(1).describe("Challenge level (1, 2, or 3)"),
//   // train/eval ratio (default: 80 % train, 20 % eval sorted by timestamp)
//   trainRatio: z.number().default(0.8),
//   // Optional: labels if known for some citizens
//   knownLabels: z
//     .record(z.string(), z.any())
//     .optional()
//     .describe(
//       "Map CitizenID → label (0 or 1) if you have labels for certain citizens",
//     ),
// });

// // ─── Step 1: Data Ingestion ───────────────────────────────────────────────────

// const ingestStep = createStep({
//   id: "ingest",
//   description: "Reads and merges status.csv, locations.json, users.json",
//   inputSchema: pipelineInputSchema,
//   outputSchema: z.object({
//     // carry-forward fields needed by downstream steps
//     personasPath: z.string(),
//     outputPath: z.string(),
//     level: z.number(),
//     trainRatio: z.number(),
//     knownLabels: z.record(z.string(), z.any()).optional(),
//     // own output
//     rows: rowsSchema,
//     nRows: z.number(),
//     locationPings: z.record(z.string(), z.array(z.record(z.string(), z.any()))),
//   }),
//   execute: async ({ inputData }) => {
//     console.log("\n[Pipeline] ── Step 1: DataIngestion ──────────────────────");
//     const result = await joinSourcesTool.execute!(
//       {
//         statusPath: inputData.statusPath,
//         locationsPath: inputData.locationsPath,
//         usersPath: inputData.usersPath,
//       },
//       {} as any,
//     ) as any;
//     console.log(`[Pipeline] Merged dataset: ${result.nRows} events`);
//     return {
//       // carry-forward
//       personasPath: inputData.personasPath,
//       outputPath: inputData.outputPath,
//       level: inputData.level,
//       trainRatio: inputData.trainRatio,
//       knownLabels: inputData.knownLabels,
//       // own
//       rows: result.rows,
//       nRows: result.nRows,
//       locationPings: result.locationPings ?? {},
//     };
//   },
// });

// // ─── Step 2: Persona Analysis ─────────────────────────────────────────────────

// const parsePersonasStep = createStep({
//   id: "parsePersonas",
//   description:
//     "Analyzes personas.md with the PersonaParserAgent (OpenRouter + claude-haiku-4-5). " +
//     "The agent uses multi-step reasoning and self-validates its JSON via an embedded tool.",
//   inputSchema: pipelineInputSchema,
//   outputSchema: z.object({
//     // own output
//     scores: z.array(z.record(z.string(), z.any())),
//     nPersonas: z.number(),
//   }),
//   execute: async ({ inputData }) => {
//     console.log("\n[Pipeline] ── Step 2: PersonaParserAgent (OpenRouter) ────");
//     const result = await parsePersonasWithAgent(inputData.personasPath);
//     console.log(`[Pipeline] ${result.nPersonas} personas analyzed by agent`);
//     return {
//       scores: result.scores,
//       nPersonas: result.nPersonas,
//     };
//   },
// });

// // ─── Step 3: Feature Engineering ──────────────────────────────────────────────

// const engineerStep = createStep({
//   id: "engineer",
//   description: "Calculates all ML features per citizen",
//   inputSchema: z.object({
//     ingest: z.object({
//       rows: rowsSchema,
//       nRows: z.number(),
//       locationPings: z.record(z.string(), z.array(z.record(z.string(), z.any()))).optional(),
//     }),
//     parsePersonas: z.object({
//       scores: z.array(z.record(z.string(), z.any())),
//       nPersonas: z.number(),
//     }),
//   }),
//   outputSchema: z.object({
//     // carry-forward for driftStep + classifyStep
//     outputPath: z.string(),
//     level: z.number(),
//     // own output
//     features: featureArraySchema,
//     nCitizens: z.number(),
//     featureNames: z.array(z.string()),
//     trainFeatures: featureArraySchema,
//     trainLabels: z.array(z.number()),
//     evalFeatures: featureArraySchema,
//     evalUserIds: z.array(z.string()),
//   }),
//   execute: async ({ inputData, getInitData }) => {
//     console.log("\n[Pipeline] ── Step 3: FeatureEngineer ───────────────────");

//     const ingestOut = inputData.ingest;
//     const personaOut = inputData.parsePersonas;

//     const engineerResult = await engineerFeaturesTool.execute!(
//       {
//         rows: ingestOut.rows,
//         personaScores: personaOut.scores,
//         locationPings: ingestOut.locationPings ?? {},
//       },
//       {} as any,
//     ) as any;
//     const { features, nCitizens, featureNames } = engineerResult;

//     console.log(
//       `[Pipeline] ${nCitizens} citizens, ${featureNames.length} features`,
//     );

//     // ── train / eval separation ──────────────────────────────────────────────
//     const context = getInitData<any>();
//     const knownLabels = context.knownLabels ?? {};
//     const hasLabels = Object.keys(knownLabels).length > 0;

//     let trainFeatures: any[] = [];
//     let trainLabels: number[] = [];
//     let evalFeatures: any[] = [];
//     let evalUserIds: string[] = [];

//     if (hasLabels) {
//       (features as any[]).forEach((f: any) => {
//         const label = knownLabels[f.user_id];
//         if (label !== undefined) {
//           trainFeatures.push(f);
//           trainLabels.push(Number(label));
//         }
//       });
//       // For prediction, we always include EVERYONE
//       evalFeatures = features as any[];
//       evalUserIds = evalFeatures.map((f: any) => f.user_id);

//       console.log(
//         `[Pipeline] Label split: ${trainFeatures.length} train, ${evalFeatures.length} total predict`,
//       );
//     } else {
//       const splitIdx = Math.floor((features as any[]).length * context.trainRatio);

//       // We still use a split for internal training/calibration (80% by default)
//       trainFeatures = (features as any[]).slice(0, splitIdx);
//       trainLabels = trainFeatures.map(() => 0); // placeholder — LLM scores provide the signal

//       // BUT we predict for EVERYONE in the final output
//       evalFeatures = features as any[];
//       evalUserIds = evalFeatures.map((f: any) => f.user_id);

//       console.log(
//         `[Pipeline] Dataset coverage: ${trainFeatures.length} train (calibration), ${evalFeatures.length} total (prediction)`,
//       );
//       console.log(
//         "[Pipeline] ⚠ Level 1 Mode: Using full dataset for evaluation to ensure complete submission",
//       );
//     }

//     return {
//       // carry-forward
//       outputPath: context.outputPath,
//       level: context.level,
//       // own
//       features,
//       nCitizens,
//       featureNames,
//       trainFeatures,
//       trainLabels,
//       evalFeatures,
//       evalUserIds,
//     };
//   },
// });

// // ─── Step 4a: Drift Monitor ───────────────────────────────────────────────────

// const driftStep = createStep({
//   id: "driftCheck",
//   description: "Checks distribution drift between train and eval",
//   inputSchema: z.object({
//     // carry-forward
//     outputPath: z.string(),
//     level: z.number(),
//     trainLabels: z.array(z.number()),
//     evalUserIds: z.array(z.string()),
//     // own inputs
//     trainFeatures: featureArraySchema,
//     evalFeatures: featureArraySchema,
//   }),
//   outputSchema: z.object({
//     // carry-forward
//     outputPath: z.string(),
//     level: z.number(),
//     trainFeatures: featureArraySchema,
//     trainLabels: z.array(z.number()),
//     evalFeatures: featureArraySchema,
//     evalUserIds: z.array(z.string()),
//     // own output
//     driftReport: z.array(z.record(z.string(), z.any())),
//     hasCriticalDrift: z.boolean(),
//     nCritical: z.number(),
//     nWarning: z.number(),
//     thresholdAdjust: z.number(),
//     recommendation: z.string(),
//   }),
//   execute: async ({ getStepResult }) => {
//     console.log("\n[Pipeline] ── Step 4: DriftMonitor ─────────────────────");
//     const engineerOut = getStepResult<any>("engineer");
//     const { trainFeatures, evalFeatures } = engineerOut;
//     const result = await driftMonitorTool.execute!(
//       {
//         trainFeatures,
//         evalFeatures,
//       },
//       {} as any,
//     ) as any;
//     console.log(`[Pipeline] Drift: ${result.recommendation}`);
//     return result;
//   },
// });

// // ─── Step 5: Adaptive Retrainer (Level 2/3) ──────────────────────────────────

// const retrainStep = createStep({
//   id: "retrain",
//   description: "Merges current training data with historical Level 1/2 data",
//   inputSchema: z.any(),
//   outputSchema: z.object({
//     updatedFeatures: featureArraySchema,
//     updatedLabels: z.array(z.number()),
//     nTotal: z.number(),
//     message: z.string(),
//   }),
//   execute: async ({ getStepResult }) => {
//     console.log("\n[Pipeline] ── Step 5: AdaptiveRetrainer ─────────────────");
//     const engineerOut = getStepResult<any>("engineer");
//     // Merges new leveled data with history saved in retrainer_state.json
//     const result = await adaptiveRetrainerTool.execute!(
//       {
//         newFeatures: engineerOut.trainFeatures,
//         newLabels: engineerOut.trainLabels,
//         windowSize: 2000,
//         saveState: true,
//       },
//       {} as any,
//     ) as any;
//     console.log(`[Pipeline] Retrainer: ${result.message}`);
//     return {
//       updatedFeatures: result.updatedFeatures,
//       updatedLabels: result.updatedLabels,
//       nTotal: result.nTotal,
//       message: result.message,
//     };
//   },
// });

// // ─── Step 6: Classifier ──────────────────────────────────────────────────────

// const classifyStep = createStep({
//   id: "classify",
//   description: "Trains LightGBM and predicts risk probabilities",
//   inputSchema: z.any(),
//   outputSchema: z.object({
//     // carry-forward
//     outputPath: z.string(),
//     level: z.number(),
//     evalUserIds: z.array(z.string()),
//     thresholdAdjust: z.number(),
//     // own output
//     probas: z.array(z.number()),
//     cvF1Mean: z.number(),
//     thresholdOpt: z.number(),
//     error: z.string().optional(),
//   }),
//   execute: async ({ getInitData, getStepResult }) => {
//     console.log("\n[Pipeline] ── Step 6: Classifier (LightGBM) ─────────────");
//     const retrainOut = getStepResult<any>("retrain");
//     const engineerOut = getStepResult<any>("engineer");
//     const context = getInitData<any>();

//     const result = await classifierTool.execute!(
//       {
//         trainFeatures: retrainOut.updatedFeatures,
//         trainLabels: retrainOut.updatedLabels,
//         evalFeatures: engineerOut.evalFeatures,
//       },
//       {} as any,
//     ) as any;
//     console.log(
//       `[Pipeline] CV F1=${result.cvF1Mean.toFixed(4)}, suggested threshold=${result.thresholdOpt}`,
//     );
//     return {
//       // carry-forward
//       outputPath: context.outputPath,
//       level: context.level,
//       evalUserIds: engineerOut.evalUserIds,
//       thresholdAdjust: 0,
//       // own
//       ...result,
//     };
//   },
// });

// // ─── Step 5: Arbiter ──────────────────────────────────────────────────────────

// const arbiterStep = createStep({
//   id: "arbitrate",
//   description: "Optimizes F1 threshold and takes final decisions",
//   inputSchema: z.object({
//     // carry-forward
//     outputPath: z.string(),
//     level: z.number(),
//     // own inputs (from classifyStep + carry-forward from driftStep)
//     probas: z.array(z.number()),
//     thresholdOpt: z.number(),
//     evalUserIds: z.array(z.string()),
//     thresholdAdjust: z.number(),
//   }),
//   outputSchema: z.object({
//     // carry-forward
//     outputPath: z.string(),
//     level: z.number(),
//     // own output
//     finalThreshold: z.number(),
//     f1OnValidation: z.number(),
//     positiveUserIds: z.array(z.string()),
//     nPositives: z.number(),
//     nTotal: z.number(),
//     positiveRate: z.number(),
//     decisions: z.array(
//       z.object({
//         user_id: z.string(),
//         proba: z.number(),
//         decision: z.number(),
//       }),
//     ),
//   }),
//   execute: async ({ getStepResult }) => {
//     console.log("\n[Pipeline] ── Step 7: Arbiter ────────────────────────────");
//     const classifyOut = getStepResult<any>("classify");
//     const engineerOut = getStepResult<any>("engineer");
//     const driftOut    = getStepResult<any>("driftCheck");

//     const result = await arbiterTool.execute!(
//       {
//         probas:                  classifyOut.probas,
//         userIds:                 engineerOut.evalUserIds,
//         thresholdFromClassifier: classifyOut.thresholdOpt,
//         thresholdAdjust:         driftOut.thresholdAdjust,
//       },
//       {} as any,
//     ) as any;
//     console.log(
//       `[Pipeline] Final threshold=${result.finalThreshold}, ${result.nPositives}/${result.nTotal} at risk`,
//     );
//     return result;
//   },
// });

// // ─── Step 6: OutputFormatter ──────────────────────────────────────────────────

// const outputStep = createStep({
//   id: "output",
//   description: "Writes the final submission file",
//   inputSchema: z.any(),
//   outputSchema: z.object({
//     outputPath: z.string(),
//     nCitizensAtRisk: z.number(),
//     preview: z.array(z.string()),
//     isValid: z.boolean(),
//     validationErrors: z.array(z.string()),
//     status: z.string(),
//   }),
//   execute: async ({ getInitData, getStepResult }) => {
//     console.log("\n[Pipeline] ── Step 8: OutputFormatter ────────────────────");
//     const arbitrateOut = getStepResult<any>("arbitrate");
//     const context = getInitData<any>();
//     const result = await outputFormatterTool.execute!(
//       {
//         positiveUserIds: arbitrateOut.positiveUserIds,
//         outputPath:      context.outputPath,
//         level:           context.level,
//       },
//       {} as any,
//     ) as any;
//     console.log(`[Pipeline] ${result.status}`);
//     console.log(
//       `[Pipeline] Preview: ${result.preview.slice(0, 5).join(", ")}...`,
//     );
//     return result;
//   },
// });

// // ─── Workflow Assembly ────────────────────────────────────────────────────────
// // Steps are chained with .then(). Each step carries forward the fields that
// // downstream steps will need, since .then() only passes the preceding
// // step's output to the next step's inputSchema.

// export const mirrorlifePipeline = createWorkflow({
//   id: "mirrorlife-pipeline",
//   description:
//     "Complete Reply Mirror Pipeline: ingestion → personas → features → drift → retrain → classify → decide → output",
//   inputSchema: pipelineInputSchema,
//   outputSchema: z.object({
//     outputPath: z.string(),
//     nCitizensAtRisk: z.number(),
//     isValid: z.boolean(),
//     status: z.string(),
//   }),
// })
//   .parallel([ingestStep, parsePersonasStep])
//   .then(engineerStep)
//   .then(driftStep)
//   .then(retrainStep)
//   .then(classifyStep)
//   .then(arbiterStep)
//   .then(outputStep)
//   .commit();

