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
    return tf.constant(prev), tf.constant(next_)


parser = argparse.ArgumentParser()
parser.add_argument("--feature", required=True)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--hidden", type=int, default=128)
parser.add_argument("--mp_layers", type=int, default=4)
parser.add_argument("--dropout", type=float, default=0.1)

args = parser.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(script_dir, "..", "data", "train", f"{args.feature}.txt")
val_path = os.path.join(script_dir, "..", "data", "validation", f"{args.feature}.txt")
model_dir = os.path.join(script_dir, "..", "models")
params_path = os.path.join(script_dir, "params.json")

os.makedirs(model_dir, exist_ok=True)

# Directory for this feature's models
save_dir = os.path.join(model_dir, args.feature)
os.makedirs(save_dir, exist_ok=True)

best_weights_path = os.path.join(save_dir, f"{args.feature}.best.weights.h5")
final_weights_path = os.path.join(save_dir, f"{args.feature}.weights.h5")

# -------------------------
# Load TRAIN data
# -------------------------
seqs = []
labels = []

with open(train_path) as f:
    for line in f:
        p = line.split()
        if not p:
            continue
        seq = p[0].strip()
        vals = np.array(list(map(float, p[1:])), dtype=np.float32)

        # some features are length-1 shorter than seq
        expected = len(seq) - 1 if args.feature in [
            "roll", "hrise", "htwist", "incl", "twist", "xdisp", "ydisp", "zp"
        ] else len(seq)

        if len(vals) != expected:
            continue

        seqs.append(seq)
        labels.append(vals)

labels = np.array(labels, dtype=object)

# Normalization from TRAIN only
mean = float(np.concatenate(labels).mean())
std = float(np.concatenate(labels).std())
if std == 0:
    std = 1.0

# Save/update params.json
if os.path.exists(params_path):
    with open(params_path) as f:
        params = json.load(f)
else:
    params = {}

params[args.feature] = {
    "mean": mean,
    "std": std
}

with open(params_path, "w") as f:
    json.dump(params, f, indent=2)


# -------------------------
# Encode helper
# -------------------------
def encode(seq):
    if args.feature in ["roll", "hrise", "htwist", "incl", "twist", "xdisp", "ydisp", "zp"]:
        return model_utils.one_hot_di(seq)
    return model_utils.one_hot(seq)


encoded = [encode(s) for s in seqs]

# -------------------------
# Optional VALIDATION data
# -------------------------
val_seqs = []
val_labels = []
val_encoded = []

if os.path.exists(val_path):
    with open(val_path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            seq = p[0].strip()
            vals = np.array(list(map(float, p[1:])), dtype=np.float32)

            expected = len(seq) - 1 if args.feature in [
                "roll", "hrise", "htwist", "incl", "twist", "xdisp", "ydisp", "zp"
            ] else len(seq)

            if len(vals) != expected:
                continue

            val_seqs.append(seq)
            val_labels.append(vals)

    val_labels = np.array(val_labels, dtype=object)
    val_encoded = [encode(s) for s in val_seqs]
    print(f"Loaded validation set: {len(val_seqs)} sequences")
else:
    val_labels = np.array([], dtype=object)
    print("No validation file found, training without val RMSE / early stopping.")


# -------------------------
# Build model + optimizer
# -------------------------
model = DNAModel(hidden=args.hidden, mp_layers=args.mp_layers, dropout=args.dropout)
optimizer = tf.keras.optimizers.Adam(args.lr)


# -------------------------
# Eval helper (RMSE on any dataset)
# -------------------------
def compute_rmse(encoded_list, labels_array, batch_size):
    if len(encoded_list) == 0:
        return None

    total = 0.0
    count = 0

    for i in range(0, len(encoded_list), batch_size):
        xs = encoded_list[i:i+batch_size]
        ys = labels_array[i:i+batch_size]

        y_concat = np.concatenate([(y - mean) / std for y in ys])

        merged_x = np.concatenate(xs, axis=0)
        kmers = [len(x) for x in xs]

        prev_all = []
        next_all = []
        offset = 0
        for k in kmers:
            p, n = preprocess_with_selfloop(np.zeros((k,)))
            prev_all.append(p + offset)
            next_all.append(n + offset)
            offset += k

        prev_all = tf.concat(prev_all, axis=0)
        next_all = tf.concat(prev_all, axis=0)

        x_tf = tf.convert_to_tensor(merged_x, dtype=tf.float32)
        y_tf = tf.convert_to_tensor(y_concat, dtype=tf.float32)
        kmers_tf = tf.convert_to_tensor(kmers, dtype=tf.int64)

        pred = model((x_tf, (prev_all, next_all), kmers_tf), training=False)
        pred = tf.reshape(pred, (-1,))
        loss = tf.reduce_mean((pred - y_tf) ** 2)

        total += float(loss)
        count += 1

    return (total / count) ** 0.5


# -------------------------
# Training loop with early stopping
# -------------------------
PATIENCE = 100          # still stop if no improvement for 10 epochs
MIN_EPOCHS = 100        # but only start checking after 50 epochs

best_val = float("inf")
epochs_without_improve = 0


for epoch in range(args.epochs):
    idx = np.random.permutation(len(seqs))
    total = 0.0
    count = 0

    # --- Training over mini-batches ---
    for i in range(0, len(seqs), args.batch):
        batch = idx[i:i+args.batch]
        xs = [encoded[j] for j in batch]
        ys = [labels[j] for j in batch]

        y_concat = np.concatenate([(y - mean) / std for y in ys])

        merged_x = np.concatenate(xs, axis=0)
        kmers = [len(x) for x in xs]

        prev_all = []
        next_all = []
        offset = 0
        for k in kmers:
            p, n = preprocess_with_selfloop(np.zeros((k,)))
            prev_all.append(p + offset)
            next_all.append(n + offset)
            offset += k

        prev_all = tf.concat(prev_all, axis=0)
        next_all = tf.concat(next_all, axis=0)

        x_tf = tf.convert_to_tensor(merged_x, dtype=tf.float32)
        y_tf = tf.convert_to_tensor(y_concat, dtype=tf.float32)
        kmers_tf = tf.convert_to_tensor(kmers, dtype=tf.int64)

        with tf.GradientTape() as tape:
            pred = model((x_tf, (prev_all, next_all), kmers_tf), training=True)
            pred = tf.reshape(pred, (-1,))
            loss = tf.reduce_mean((pred - y_tf) ** 2)

        grads = tape.gradient(loss, model.trainable_variables)
        # gradient clipping for stability
        grads = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        total += float(loss)
        count += 1

    train_rmse = (total / count) ** 0.5

    # --- Validation RMSE + early stopping ---
    if len(val_encoded) > 0:
        val_rmse = compute_rmse(val_encoded, val_labels, args.batch)
        print(f"Epoch {epoch+1}/{args.epochs}, train_rmse_z={train_rmse:.4f}, val_rmse_z={val_rmse:.4f}")

        if val_rmse + 1e-4 < best_val:
            best_val = val_rmse
            epochs_without_improve = 0
            model.save_weights(best_weights_path)
            print("  -> New best val RMSE, saving best weights")
        else:
            epochs_without_improve += 1
            if (epoch + 1) >= MIN_EPOCHS and epochs_without_improve >= PATIENCE:
                print(
                    f"Early stopping at epoch {epoch+1} "
                    f"(no val improvement for {PATIENCE} epochs after {MIN_EPOCHS}+ epochs)"
                )
                break
    else:
        # no validation: only report train RMSE
        print(f"Epoch {epoch+1}/{args.epochs}, train_rmse_z={train_rmse:.4f}")


# -------------------------
# Save final weights
# -------------------------
if os.path.exists(best_weights_path):
    # reload best before saving final
    model.load_weights(best_weights_path)
    model.save_weights(final_weights_path)
    print("Saved best model to:", final_weights_path)
else:
    # no val set or no improvement tracking
    model.save_weights(final_weights_path)
    print("Saved last model to:", final_weights_path)
