# Financial Fraud Detection Pipeline — Reply Challenge 2026

Fraud Detection system built with **Mastra**. This agentic pipeline is designed to detect fraudulent transactions in real-time by correlating multiple data sources and using advanced LLM reasoning coupled with Machine Learning.

## 🚀 Overview

The pipeline orchestrates 8 specialized agents/tools:
1.  **Data Ingestion**: Merges Transactions (CSV), Locations (JSON), Users (JSON), Mails (JSON), and SMS (JSON).
2.  **Text Analyzer**: Uses **Gemini 2.0 Flash** to detect phishing and social engineering in emails/SMS.
3.  **Feature Engineer**: Computes 30+ features (transactional, behavioral, geospatial, network, and LLM-derived).
4.  **Drift Monitor**: Monitors population stability (PSI) between batches.
5.  **Classifier**: Trains a **LightGBM** model. For Level 1, it implements **Pseudo-labeling** based on LLM suspicion scores.
6.  **Arbiter**: Optimizes the decision threshold using an **asymmetric cost function** (TP - λ*FP - μ*FN).
7.  **Adaptive Retrainer**: Manages a sliding window of historical data across levels.
8.  **Output Formatter**: Generates the final submission file (`output_levelN.txt`).

## 🛠 Prerequisites

### Node.js
- **Version**: >= 22.13.0
- **Install dependencies**:
  ```bash
  npm install
  ```

### Python
- **Version**: >= 3.9
- **Required Libraries**:
  ```bash
  pip install lightgbm scikit-learn numpy
  ```
  *(Or run `npm run install-python`)*

## ⚙️ Configuration

Create a `.env` file in the root directory (use `.env.example` as a template):
```env
OPENROUTER_API_KEY=your_key_here
TEAM_NAME=antigravity
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

## 🏃 Running the Pipeline

### Full Automated Challenge (Levels 1 to 5)
To execute the entire challenge end-to-end (download datasets, run sequentially, and maintain state), use the main automation script:
```bash
./run_all_levels.sh
```

### Individual Levels
You can run a specific level with standard scripts:
```bash
npm run level1
npm run level2
npm run level3
```

### Custom Execution (Flexible)
For more control, use the generic pipeline command to specify a level and a custom data directory:
```bash
# Example: Running Level 4 with data in a custom folder
npm run pipeline -- --level=4 --data=./data/level4
```

> [!NOTE]
> The pipeline automatically saves its state in `data/retrainer_state.json` to maintain continuity between level executions.

## 📊 Monitoring

- **Mastra Studio**: Run `npm run dev` and open `localhost:4111` to view live traces and agent logs.
- **Langfuse**: All LLM calls are tracked in Langfuse for performance and cost auditing.

## 📁 Project Structure

- `src/mastra/agents`: AI Agent definitions (TextAnalyzer, etc.).
- `src/mastra/tools`: Technical tools for data processing and ML.
- `src/mastra/workflows`: The execution pipeline definition.
- `src/python`: LightGBM core logic.
- `data/`: Place challenge datasets here.

