#!/bin/bash

# run_all_levels.sh
# ═══════════════════════════════════════════════════════════
# Automates the Reply Fraud Detection Challenge for Levels 1-5.
# ═══════════════════════════════════════════════════════════

set -e # Exit on error

# ─── Configuration ──────────────────────────────────────────

# Load environment variables if available
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

TEAM_NAME=${TEAM_NAME:-"ootaris-club"}
# Base URL for dataset download (Standard Reply pattern)
BASE_URL="https://challenges.reply.com/tamtamy/challenge/mirror/downloadDataset.action"

# ─── Helper Functions ───────────────────────────────────────

log() {
  echo -e "\033[1;34m[Pipeline Runner]\033[0m $1"
}

success() {
  echo -e "\033[1;32m[Pipeline Success]\033[0m $1"
}

error() {
  echo -e "\033[1;31m[Pipeline Error]\033[0m $1"
}

download_dataset() {
  local level=$1
  local target_dir="./data/level$level"
  
  log "Downloading dataset for Level $level..."
  mkdir -p "$target_dir"
  
  # NOTE: This is a standard pattern. Update the URL if your challenge provides a different one.
  # We assume the API uses cookies from session or a token.
  # If you have a token, you can add: -H "Authorization: Bearer $TOKEN"
  
  # For now, we'll try to download if the files don't exist.
  if [ ! -f "$target_dir/transactions.csv" ]; then
    # Placeholder for the actual download command
    # curl -s -L "$BASE_URL?level=$level" -o "$target_dir/dataset.zip"
    # unzip "$target_dir/dataset.zip" -d "$target_dir" && rm "$target_dir/dataset.zip"
    
    log "Warning: Automatic download endpoint not verified. Please ensure data is in $target_dir"
  else
    log "Dataset for Level $level already exists in $target_dir"
  fi
}

run_pipeline() {
  local level=$1
  local data_dir="./data/level$level"
  
  log "Starting execution for Level $level..."
  
  # Ensure the state file from the previous level is preserved in data/
  # The pipeline uses path.resolve(process.cwd(), 'data/retrainer_state.json')
  
  npm run pipeline -- --level=$level --data=$data_dir
  
  success "Completed Level $level"
}

# ─── Main Logic ─────────────────────────────────────────────

log "Initializing multi-level execution for TEAM: $TEAM_NAME"

for level in {1..5}
do
  echo "───────────────────────────────────────────────────────────"
  log "LEVEL $level"
  echo "───────────────────────────────────────────────────────────"
  
  # 1. Download data
  download_dataset $level
  
  # 2. Run pipeline
  run_pipeline $level
  
  log "Finalizing Level $level..."
done

success "ALL LEVELS COMPLETED SUCCESSFULLY!"
echo "Check output/ for submissions: output_level1.txt to output_level5.txt"
