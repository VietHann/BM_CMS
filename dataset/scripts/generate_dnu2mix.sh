#!/usr/bin/env bash
set -euo pipefail

# DNU-2Mix 8 kHz (min, mix_clean) generation pipeline
# Usage: bash generate_dnu2mix.sh <raw_dnu_vispeech_dir> <out_dnu2mix_dir> [workers]

RAW_DIR="${1:-/content/data/dnu_raw}"
OUT_DIR="${2:-/content/data/DNU-2Mix}"
WORKERS="${3:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW_MD_DIR="${RAW_DIR}/metadata"
PAIR_MD_DIR="${OUT_DIR}/metadata"

echo "=== [1/3] Creating raw DNU-ViSpeech metadata (filtering 3.0s <= dur <= 10.0s, finite LUFS) ==="
python3 -u "${SCRIPT_DIR}/create_dnu_metadata.py" \
  --dnu_dir "${RAW_DIR}" \
  --min_seconds 3.0 \
  --max_seconds 10.0 \
  --workers "${WORKERS}"

echo "=== [2/3] Pairing 2 speakers + computing pyloudnorm LUFS [-33, -25] gains ==="
python3 -u "${SCRIPT_DIR}/create_dnu2mix_metadata.py" \
  --dnu_dir "${RAW_DIR}" \
  --dnu_md_dir "${RAW_MD_DIR}" \
  --metadata_outdir "${PAIR_MD_DIR}" \
  --n_src 2 \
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
