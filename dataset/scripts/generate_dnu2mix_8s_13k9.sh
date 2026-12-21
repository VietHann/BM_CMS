#!/usr/bin/env bash
set -euo pipefail

# DNU-2Mix-8s-13.9k (3.0s <= dur <= 8.0s, 8 kHz, mode=min, mix_clean)
# Train = 13,900 unique deduplicated cross-speaker pairs (matching Libri2Mix train-100 count).
# Dev = 3,000, Test = 3,000. Strictly isolated from DNU-2Mix (3-10s, 7,900) and DNU-2Mix-8s (3,900).
RAW_DIR="${1:-/content/data/dnu_raw}"
OUT_DIR="${2:-/content/data/DNU-2Mix-8s-13.9k}"
WORKERS="${3:-12}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_MD_DIR="${OUT_DIR}/raw_metadata"
PAIR_MD_DIR="${OUT_DIR}/metadata"
mkdir -p "$RAW_MD_DIR" "$PAIR_MD_DIR"

echo "=== [1/3] Creating raw DNU-ViSpeech metadata (3.0s <= dur <= 8.0s, finite LUFS) ==="
python3 -u "${SCRIPT_DIR}/create_dnu_metadata.py" \
  --dnu_dir "${RAW_DIR}" \
  --min_seconds 3.0 \
  --max_seconds 8.0 \
  --workers "${WORKERS}"
rm -rf "${RAW_MD_DIR}"
cp -r "${RAW_DIR}/metadata" "${RAW_MD_DIR}"

echo "=== [2/3] Pairing 2 speakers (train=13,900 unique pairs, dev/test=3,000) + LUFS [-33, -25] gains ==="
python3 -u "${SCRIPT_DIR}/create_dnu2mix_metadata.py" \
  --dnu_dir "${RAW_DIR}" \
  --dnu_md_dir "${RAW_MD_DIR}" \
  --metadata_outdir "${PAIR_MD_DIR}" \
  --n_src 2 \
  --train_mixtures 13900 \
  --eval_mixtures 3000 \
  --seed 72

echo "=== [3/3] Generating 8 kHz mode=min mix_clean WAVs + SpeechBrain CSVs + audit ==="
python3 -u "${SCRIPT_DIR}/create_dnu2mix_from_metadata.py" \
  --dnu_dir "${RAW_DIR}" \
  --metadata_dir "${PAIR_MD_DIR}" \
  --out_dir "${OUT_DIR}" \
  --n_src 2 \
  --freqs 8k \
  --modes min \
  --types mix_clean \
  --workers "${WORKERS}"
