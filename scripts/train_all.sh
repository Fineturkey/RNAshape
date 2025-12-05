#!/usr/bin/env bash

echo "======================================="
echo " Auto-training RNA models (20 NASTRUCT features, ~150 epochs)"
echo " Using train_feature_rna.py (sequential, no parallelism)"
echo " Larger model: mp_layers=4, filters=128, lr=1e-3"
echo "======================================="

# Root = ../ from this script (i.e., testing/)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DATA_DIR="$ROOT_DIR/data"
TRAIN_DIR="$DATA_DIR/train"
VAL_DIR="$DATA_DIR/validation"
MODEL_ROOT="$ROOT_DIR/models"
DEEP_DIR="$ROOT_DIR/deepDNAshape"

echo "ROOT_DIR   = $ROOT_DIR"
echo "DATA_DIR   = $DATA_DIR"
echo "TRAIN_DIR  = $TRAIN_DIR"
echo "VAL_DIR    = $VAL_DIR"
echo "MODEL_ROOT = $MODEL_ROOT"
echo "DEEP_DIR   = $DEEP_DIR"
echo "======================================="

mkdir -p "$MODEL_ROOT"

# 20 NASTRUCT features
FEATURES=(
  bp buckle hb hrise htwist incl major minor open prop
  roll shear stagger stretch tilt tip twist xdisp ydisp zp
)

# Hyperparameters for train_feature_rna.py
EPOCHS=150          # good compromise; you can drop to 100 if needed
LR=0.001            # 1e-3 to help larger model learn faster
MP_LAYERS=4         # deeper message passing
MP_STEPS=10
FILTERS=128         # wider conv / MP channels

for f in "${FEATURES[@]}"; do
  TRAIN_FILE="$TRAIN_DIR/${f}.txt"
  VAL_FILE="$VAL_DIR/${f}.txt"

  echo "---------------------------------------"
  echo " Feature: $f"
  echo " Train:   $TRAIN_FILE"
  echo " Val:     $VAL_FILE"

  if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "  Skipping $f — train file NOT found at: $TRAIN_FILE"
    continue
  fi

  # Validation file is optional: train_feature_rna.py will print a message if missing
  if [[ ! -f "$VAL_FILE" ]]; then
    echo "  Warning: validation file NOT found at: $VAL_FILE"
    echo "           Training will still run; validation RMSE will be skipped."
  fi

  echo "▶️  Training feature '$f' with:"
  echo "    epochs    = $EPOCHS"
  echo "    lr        = $LR"
  echo "    mp_layers = $MP_LAYERS"
  echo "    mp_steps  = $MP_STEPS"
  echo "    filters   = $FILTERS"

  python "$DEEP_DIR/train_feature_rna.py" \
    --feature "$f" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --mp_layers "$MP_LAYERS" \
    --mp_steps "$MP_STEPS" \
    --filters "$FILTERS"

  echo "✅ Finished feature '$f'"
done

echo "======================================="
echo " All available trainings completed."
echo " Models saved under: $MODEL_ROOT"
echo "======================================="
