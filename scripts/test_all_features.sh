#!/usr/bin/env bash
set -euo pipefail

echo "======================================="
echo " Running DeepDNAshape on 50 test sequences (Original Features)"
echo "======================================="

# Move to repo root = one level above scripts/
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Paths
BIN_DIR="$ROOT_DIR/bin"
RUN_SCRIPT="$BIN_DIR/run_deepDNAshape.py"

TEST_DIR="$ROOT_DIR/data/test"
TEST_FILE="$TEST_DIR/test_sequences.txt"

OUT_DIR="$ROOT_DIR/test_outputs"

echo "ROOT_DIR  = $ROOT_DIR"
echo "BIN_DIR   = $BIN_DIR"
echo "RUN_PY    = $RUN_SCRIPT"
echo "TEST_FILE = $TEST_FILE"
echo "OUT_DIR   = $OUT_DIR"
echo "======================================="

mkdir -p "$TEST_DIR" "$OUT_DIR"

# ORIGINAL DeepDNAshape features ONLY
FEATURES=(
  bp
  buckle
  hb
  hrise
  htwist
  incl
  major
  minor
  open
  prop
  roll
  shear
  stagger
  stretch
  tilt
  tip
  twist
  xdisp
  ydisp
  zp
)

# Safety checks
if [[ ! -f "$RUN_SCRIPT" ]]; then
  echo "❌ Cannot find run_deepDNAshape.py at: $RUN_SCRIPT"
  exit 1
fi

if [[ ! -f "$TEST_FILE" ]]; then
  echo "❌ Test file missing: $TEST_FILE"
  echo "   Put your 50 sequences in that file."
  exit 1
fi

echo "🚀 Starting predictions..."
echo

# Run each original feature
for f in "${FEATURES[@]}"; do
  OUT_FILE="$OUT_DIR/${f}_pred.txt"
  echo "▶️  Feature: $f"
  echo "    Output: $OUT_FILE"

  python "$RUN_SCRIPT" \
      --file "$TEST_FILE" \
      --feature "$f" \
      --output "$OUT_FILE"

  echo "    ✅ Done"
  echo
done

echo "======================================="
echo " All DeepDNAshape features completed."
echo " Predictions saved to: $OUT_DIR"
echo "======================================="
