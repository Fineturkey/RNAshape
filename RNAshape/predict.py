import os
import json
import argparse
import numpy as np
import tensorflow as tf

from model import DNAModel
import model_utils


def preprocess_with_selfloop(x):
    n = x.shape[0]
    prev = []
    next_ = []
    for i in range(n):
        if i > 0:
            prev.append([i, i-1])
        else:
            prev.append([i, i])
        if i < n-1:
            next_.append([i, i+1])
        else:
            next_.append([i, i])
    prev = tf.constant(prev, dtype=tf.int64)
    next_ = tf.constant(next_, dtype=tf.int64)
    return x, (prev, next_)


parser = argparse.ArgumentParser()
parser.add_argument("--feature", required=True)
parser.add_argument("--seq", required=True)
parser.add_argument("--mp_layers", type=int, default=4)
parser.add_argument("--hidden", type=int, default=128)
parser.add_argument("--dropout", type=float, default=0.1)

args = parser.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
params_path = os.path.join(script_dir, "params.json")
models_dir = os.path.join(script_dir, "..", "models")

# --- Load normalization + calibration params ---
with open(params_path) as f:
    params = json.load(f)

mean = params[args.feature]["mean"]
std = params[args.feature]["std"]
a = params[args.feature].get("cal_a", 1.0)
b = params[args.feature].get("cal_b", 0.0)

# --- Encode sequence first ---
seq = args.seq.strip().upper()

di_features = ["roll", "tilt", "hrise", "htwist", "incl", "twist", "xdisp", "ydisp", "zp"]

if args.feature in di_features:
    x = model_utils.one_hot_di(seq)
else:
    x = model_utils.one_hot(seq)

x, (p, n) = preprocess_with_selfloop(x)
kmers = tf.constant([len(seq)], dtype=tf.int64)

x_tf = tf.convert_to_tensor(x, dtype=tf.float32)

# --- Build model and load weights ---
model = DNAModel(hidden=args.hidden, mp_layers=args.mp_layers, dropout=args.dropout)

# Build weights with real input
_ = model((x_tf, (p, n), kmers), training=False)

# Load weights
weight_path = os.path.join(
    models_dir,
    args.feature,
    f"{args.feature}.weights.h5"
)

print("Loading weights from:", weight_path)
model.load_weights(weight_path)

# --- Predict ---
pred_z = model((x_tf, (p, n), kmers), training=False).numpy()
pred_phys = pred_z * std + mean
pred_cal = a * pred_phys + b
rmse_z = np.sqrt(np.mean(pred_z**2))
rmse_phys = np.sqrt(np.mean((pred_phys - mean)**2))

print("Pred (raw phys):", pred_phys)
print("Pred (calibrated):", pred_cal)

print("\n---- RMSE ----")
print("RMSE (normalized / training scale):", rmse_z)
print("RMSE (phys units, vs mean baseline):", rmse_phys)

# --- Write output to prediction.txt ---
output_path = os.path.join(script_dir, "prediction.txt")
with open(output_path, "w") as f:
    f.write(f"Sequence: {seq}\n")
    f.write(f"Feature: {args.feature}\n\n")
    f.write("Predicted physical values:\n")
    f.write(" ".join(f"{v:.6f}" for v in pred_phys) + "\n\n")
    f.write("Calibrated values:\n")
    f.write(" ".join(f"{v:.6f}" for v in pred_cal) + "\n\n")
    f.write(f"RMSE (normalized): {rmse_z:.6f}\n")
    f.write(f"RMSE (phys units): {rmse_phys:.6f}\n")

print(f"\nSaved prediction to: {output_path}")
