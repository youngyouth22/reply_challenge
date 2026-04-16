/**
 * run.ts
 * ───────
 * Main entry point for the Reply 2026 Fraud Detection challenge.
 *
 * Usage:
 *   npx ts-node run.ts --level=1
 */

import "dotenv/config";
import { fileURLToPath } from "url";
import * as path from "path";
import * as fs from "fs";
import { mastra } from "./src/mastra/index";
import { flush, printSessionCost, getSessionId } from "./src/langfuseTracker";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ─── CONFIGURATION ────────────────────────────────────────────────────────────

const LEVEL = parseInt(
  process.argv.find((a) => a.startsWith("--level="))?.split("=")[1] ?? "1",
);

const DATA_DIR_ARG = process.argv.find((a) => a.startsWith("--data="))?.split("=")[1];
const DATA_DIR = DATA_DIR_ARG ? path.resolve(process.cwd(), DATA_DIR_ARG) : path.resolve(__dirname, "data");
const OUTPUT_DIR = path.resolve(__dirname, "output");

const CONFIG = {
  transactionsPath: path.join(DATA_DIR, "transactions.csv"),
  locationsPath:    path.join(DATA_DIR, "locations.json"),
  usersPath:         path.join(DATA_DIR, "users.json"),
  mailsPath:         path.join(DATA_DIR, "mails.json"),
  smsPath:           path.join(DATA_DIR, "sms.json"),
  outputPath:       path.join(OUTPUT_DIR, `output_level${LEVEL}.txt`),
  level:            LEVEL,
  trainRatio:       0.8,
};

// ─── Entry Point ──────────────────────────────────────────────────────────────

async function main() {
  console.log("═══════════════════════════════════════════════════════════");
  console.log(`  REPLY CHALLENGE 2026 — Fraud Detection — Level ${LEVEL}`);
  console.log("═══════════════════════════════════════════════════════════");
  
  // Pre-flight check
  if (!fs.existsSync(OUTPUT_DIR)) {
    fs.mkdirSync(OUTPUT_DIR, { recursive: true });
  }

  const startTime = Date.now();

  try {
    const workflow = mastra.getWorkflow("fraudDetectionPipeline");
    console.log("[System] Initializing pipeline run...");
    
    const run = await workflow.createRun();
    const result = await run.start({ inputData: CONFIG });

    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);

    console.log("\n═══════════════════════════════════════════════════════════");
    console.log("  FINAL RESULTS");
    console.log("═══════════════════════════════════════════════════════════");

    const steps = (result as any).steps ?? {};
    const arbitrateOut = steps["arbitrate"]?.output;
    const outputOut    = steps["output"]?.output;

    if (arbitrateOut) {
      console.log(`Decisions          : ${arbitrateOut.nPositives} frauds found / ${arbitrateOut.nTotal} total`);
      console.log(`Fraud Rate         : ${(arbitrateOut.positiveRate * 100).toFixed(1)}%`);
      console.log(`Final Threshold    : ${arbitrateOut.finalThreshold}`);
    }

    if (outputOut) {
      console.log(`Submission file    : ${outputOut.outputPath}`);
      console.log(`Status            : ${outputOut.status}`);
      if (outputOut.preview.length > 0) {
        console.log(`Preview (IDs)      : ${outputOut.preview.slice(0, 5).join(", ")}...`);
      }
    }

    console.log(`\nExecution Time     : ${elapsed}s`);
    console.log("═══════════════════════════════════════════════════════════");

    // Langfuse & Reporting
    await flush();
    const sessionIdPath = path.join(OUTPUT_DIR, "session_id.txt");
    fs.writeFileSync(sessionIdPath, getSessionId());
    console.log(`\n[Reply] Session ID: ${getSessionId()}`);

  } catch (err: any) {
    console.error("\n[PIPELINE ERROR]", err.message);
    console.error(err.stack);
    process.exit(1);
  }
}

main();
