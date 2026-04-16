/**
 * run.ts
 * ───────
 * Runs the MirrorLife pipeline on your real data.
 *
 * Usage:
 *   npx ts-node run.ts --level=1
 *   npx ts-node run.ts --level=2
 *
 * Configuration: edit DATA_DIR and OUTPUT_DIR below.
 */

import "dotenv/config";
import { fileURLToPath } from "url";
import * as path from "path";
import { mastra } from "./src/mastra/index";
import { flush, printSessionCost, getSessionId } from "./src/langfuseTracker";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ─── CONFIGURATION ────────────────────────────────────────────────────────────
// Edit these paths to point to your data files

const DATA_DIR = path.resolve(__dirname, "data");
const OUTPUT_DIR = path.resolve(__dirname, "output");

// Challenge level (1, 2 or 3)
const LEVEL = parseInt(
  process.argv.find((a) => a.startsWith("--level="))?.split("=")[1] ?? "1",
);

// ─── File paths ───────────────────────────────────────────────────────────────

const CONFIG = {
  statusPath: path.join(DATA_DIR, "status.csv"),
  locationsPath: path.join(DATA_DIR, "locations.json"),
  usersPath: path.join(DATA_DIR, "users.json"),
  personasPath: path.join(DATA_DIR, "personas.md"),
  outputPath: path.join(OUTPUT_DIR, "output.txt"),
  level: LEVEL,

  // Train/eval split ratio (80% of citizens for training, 20% to predict)
  trainRatio: 0.8,

  // If you already know the labels for some citizens, put them here:
  // Format: { "GKXTLRIZ": 0, "NANSUMZD": 1, ... }
  // If unknown, leave {} and the model will use its own probabilities
  knownLabels: {} as Record<string, number>,
};

// ─── Entry point ──────────────────────────────────────────────────────────────

async function main() {
  console.log("═══════════════════════════════════════════════════════════");
  console.log(`  REPLY MIRROR — MirrorLife Pipeline — Level ${LEVEL}`);
  console.log("═══════════════════════════════════════════════════════════");
  console.log("Configuration:");
  console.log(`  status.csv    : ${CONFIG.statusPath}`);
  console.log(`  locations.json: ${CONFIG.locationsPath}`);
  console.log(`  users.json    : ${CONFIG.usersPath}`);
  console.log(`  personas.md   : ${CONFIG.personasPath}`);
  console.log(`  output        : ${CONFIG.outputPath}`);
  console.log("");

  // ─── Pre-flight checks ───────────────────────────────────────────────────
  if (!process.env.OPENROUTER_API_KEY || process.env.OPENROUTER_API_KEY.includes("YOUR_KEY")) {
    console.error("\n[ERROR] OPENROUTER_API_KEY is missing or invalid in your .env file.");
    console.error("Please add a valid key to run the persona analysis agent.");
    process.exit(1);
  }

  // Create the output folder if it does not exist
  const fs = await import("fs");
  if (!fs.existsSync(OUTPUT_DIR)) {
    fs.mkdirSync(OUTPUT_DIR, { recursive: true });
  }

  const startTime = Date.now();

  try {
    // Retrieve the workflow
    const workflow = mastra.getWorkflow("mirrorlifePipeline");
    const run = await workflow.createRun();

    // ── Start the pipeline ────────────────────────────────────────────────────
    const result = await run.start({ inputData: CONFIG });

    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);

    console.log(
      "\n═══════════════════════════════════════════════════════════",
    );
    console.log("  FINAL RESULTS");
    console.log("═══════════════════════════════════════════════════════════");

    // Extract results from the individual steps
    const steps = (result as any).steps ?? {};

    const ingestResult = steps["ingest"]?.output;
    const engineResult = steps["engineer"]?.output;
    const driftResult = steps["driftCheck"]?.output;
    const classifyResult = steps["classify"]?.output;
    const arbiterResult = steps["arbitrate"]?.output;
    const outputResult = steps["output"]?.output;

    if (ingestResult)
      console.log(`Ingested rows        : ${ingestResult.nRows} events`);
    if (engineResult)
      console.log(`Citizens analysed    : ${engineResult.nCitizens}`);
    if (driftResult)
      console.log(
        `Drift detected       : ${driftResult.hasCriticalDrift ? "YES (critical)" : "No"}`,
      );
    if (classifyResult)
      console.log(
        `CV F1 (validation)   : ${classifyResult.cvF1Mean?.toFixed(4)}`,
      );
    if (arbiterResult) {
      console.log(`Decision threshold   : ${arbiterResult.finalThreshold}`);
      console.log(
        `Citizens at risk     : ${arbiterResult.nPositives}/${arbiterResult.nTotal} (${(arbiterResult.positiveRate * 100).toFixed(1)}%)`,
      );
    }
    if (outputResult) {
      console.log(`\nSubmission file      : ${outputResult.outputPath}`);
      console.log(`Status               : ${outputResult.status}`);
      if (outputResult.preview.length > 0) {
        console.log(
          `Preview (first 10)   : ${outputResult.preview.join(", ")}`,
        );
      }
    }

    console.log(`\nTotal time           : ${elapsed}s`);
    console.log("═══════════════════════════════════════════════════════════");

    if (outputResult?.isValid) {
      console.log("\n✓ File ready for submission on challenges.reply.com");
    } else {
      console.error(
        "\n✗ VALIDATION ERRORS — check output.txt before submitting",
      );
      outputResult?.validationErrors?.forEach((e: string) =>
        console.error("  -", e),
      );
    }

    // Langfuse Tracking & Session ID
    await flush();
    await printSessionCost();
    const sessionIdPath = path.join(OUTPUT_DIR, "session_id.txt");
    fs.writeFileSync(sessionIdPath, getSessionId());
    
    console.log(`\n[Reply] Session ID à soumettre : ${getSessionId()}`);
    console.log(`[Reply] Session ID sauvegardé : output/session_id.txt`);
  } catch (err: any) {
    console.error("\n[PIPELINE ERROR]", err.message);
    console.error(err.stack);
    process.exit(1);
  }
}

main();
