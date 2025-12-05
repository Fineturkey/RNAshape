import os
import sys
import json
import argparse   # <- this fixes "argparse is not defined"
import numpy as np
import tensorflow as tf

from .model import DNAModel
from .model_utils import getBasesMapping  # <- import function directly

# ---------- CLI ----------
parser = argparse.ArgumentParser(description='Predict any sequence.')
parser.add_argument("--feature", dest="feature", required=True)
parser.add_argument("--seq", dest="seq", help="Single sequence for prediction.")
parser.add_argument("--file", dest="file", help="If no seq is provided, read sequences from file.")
parser.add_argument("--output", dest="output", default="prediction.txt")
parser.add_argument("--steps", dest="steps", default=10, type=int)
parser.add_argument("--batch_size", dest="batch_size", default=1, type=int)
parser.add_argument("--mp_layers", dest="mp_layers", default=1, type=int)
parser.add_argument("--filters", dest="filters", default=64, type=int)
parser.add_argument("--weight_decay", dest="weight_decay", default=0.0, type=float)
parser.add_argument("--multiply", dest="multiply", action="store_true")
parser.add_argument("--add", dest="add", action="store_true")
parser.add_argument("--alllayers", dest="constraints", action="store_true")
parser.add_argument("--self_layer", dest="if_self_layer", action="store_true")
parser.add_argument("--padding", dest="padding", action="store_true")
parser.add_argument("--phychem_encoding", dest="if_phychem", action="store_true")
parser.add_argument("--5mc", dest="if_5mc", action="store_true")
parser.add_argument("--nobn", dest="if_nobn", action="store_true")
parser.add_argument("--nogru", dest="if_nogru", action="store_true")
args = parser.parse_args()

# ---------- feature sets ----------
x_axis_features = {
    'Shift', 'Tilt', 'Shear', 'Buckle',
    'shear', 'buckle', 'tilt'
}

intrabase_features = {
    "Shear", "Stretch", "Stagger", "Buckle", "ProT", "Opening",
    "MGW", "EP", "Shear-FL", "Stretch-FL", "Stagger-FL",
    "Buckle-FL", "ProT-FL", "Opening-FL", "MGW-FL",  "EP-FL",
    "bp", "buckle", "hb", "major", "minor", "open", "prop",
    "shear", "stagger", "stretch", "tip"
}

interbase_features = {
    "Shift", "Slide", "Rise", "Tilt", "Roll", "HelT",
    "Shift-FL", "Slide-FL", "Rise-FL", "Tilt-FL",
    "Roll-FL", "HelT-FL",
    "hrise", "htwist", "incl", "roll", "tilt", "twist",
    "xdisp", "ydisp", "zp"
}

feature = args.feature
featuremodel = feature
if len(feature.split("_")) > 1:
    feature = feature.split("_")[0]

basestepfeatures = 1 if feature in interbase_features else 0
basefeatures = 1 if feature in intrabase_features else 0

seq = args.seq
filename = args.file
outputfile = args.output
if_nobn = args.if_nobn
if_nogru = args.if_nogru
filters = args.filters
if_self_layer = args.if_self_layer
padded = args.padding
if padded:
    exclude_bp = 2
weight_decay = args.weight_decay
multiply = args.multiply
ifadd = args.add
if multiply and ifadd:
    multiply = "add"
ifconstraints = args.constraints
batch_size = args.batch_size

# Path to this file's folder (deepDNAshape/)
HERE = os.path.dirname(os.path.abspath(__file__))

params_path = os.path.join(HERE, "params.json")
with open(params_path) as json_file:
    minmax_params = json.load(json_file)


pairs, diPairs = getBasesMapping(args.if_phychem, args.if_5mc)


def oneHot(seq):
    return np.array(list(map(lambda x: pairs[x], seq)))

def revSeq(seq):
    revpairs = {"A":"U", "U":"A", "C":"G", "G":"C", "N":"N", "M":"g", "g":"M"}
    return "".join(list(map(lambda x: revpairs[x], seq))[::-1])

def oneHotDi(seq):
    return np.array(list(map(lambda i: diPairs[(seq[i], seq[i+1])], range(len(seq)-1))))

def rescale(predictions, feature, minmax_params):
    # lower-case features = already physical units (RNA / NASTRUCT)
    if feature.islower():
        return predictions

    if feature not in minmax_params:
        return predictions

    p = minmax_params[feature]
    method = p["method"]

    if method == "minmax":
        return predictions * (p["max"] - p["min"]) + p["min"]
    elif method == "minmax2":
        return (predictions + 1) * (p["max"] - p["min"]) / 2 + p["min"]
    elif method == "sin":
        return np.arcsin(predictions) / np.pi * 180.0
    elif method == "standard":
        return predictions * p["std"] + p["mean"]
    else:  # robust
        return predictions * p["percentile_range"] + p["median"]

def preprocess_with_selfloop(x):
    num_linkages = x.shape[0]

    # 🔧 make x a dense Tensor, not numpy
    x = tf.convert_to_tensor(x, dtype=tf.float32)

    linkages = tf.range(num_linkages - 1, dtype=tf.int64)
    linkages = tf.reshape(tf.repeat(linkages, 4), (-1, 4)) + tf.pad(
        tf.ones((num_linkages - 1, 2), dtype=tf.int64), ((0, 0), (1, 1))
    )
    linkages = tf.reshape(linkages, (-1, 2))
    linkages = tf.concat(
        [tf.zeros((1, 2), dtype=tf.int64), linkages,
         tf.ones((1, 2), dtype=tf.int64) * (num_linkages - 1)],
        axis=0
    )
    linkages = tf.reshape(linkages, (-1, 4))
    linkagesPrev = linkages[:, :2]
    linkagesNext = linkages[:, 2:]
    return x, (linkagesPrev, linkagesNext)

def prebatch_with_selfloop(inputs):
    mergedInput = inputs.merge_dims(outer_axis=0, inner_axis=1)
    batch_size = inputs.shape[0]
    kmers = inputs.row_lengths()
    num_linkages = tf.reduce_sum(kmers) - batch_size
    linkages = tf.range(num_linkages, dtype=tf.int64)
    linkages = tf.reshape(tf.repeat(linkages, 4), (-1, 4)) + tf.pad(
        tf.ones((num_linkages, 2), dtype=tf.int64), ((0, 0), (1, 1))
    )
    linkages = linkages + tf.reshape(
        tf.repeat(tf.repeat(tf.range(batch_size, dtype=tf.int64), (kmers - 1)), 4),
        (-1, 4)
    )
    linkages = tf.reshape(linkages, [-1])
    linkages = tf.RaggedTensor.from_row_lengths(linkages, (kmers - 1) * 4)
    pad = tf.cumsum(kmers)
    pad1 = tf.reshape(tf.repeat(pad - kmers, 2), (-1, 2))
    pad2 = tf.reshape(tf.repeat(pad - 1, 2), (-1, 2))
    linkages = tf.concat([pad1, linkages, pad2], axis=1)
    linkages = linkages.merge_dims(0, 1)
    linkages = tf.reshape(linkages, (-1, 4))
    linkagesPrev = linkages[:, :2]
    linkagesNext = linkages[:, 2:]
    return (mergedInput, (linkagesPrev, linkagesNext)), kmers


if feature in intrabase_features:
    feature_count = len(pairs["A"])
else:
    feature_count = len(diPairs[("A", "A")])

@tf.function
def predict_step(inputs):
    return model(inputs, training=False)
# ---------- build and load model ----------
print(f"[predict_only] Loading weights for feature '{feature}' (input_features={feature_count})")

model = DNAModel(
    mp_layer=args.mp_layers,
    mp_steps=args.steps,
    basefeatures=1,
    filter_size=filters,
    weight_decay=weight_decay,
    constraints=ifconstraints,
    multiply=multiply,
    selflayer=if_self_layer,
    input_features=feature_count,
    bn_layer=not if_nobn,
    gru_layer=not if_nogru,
)

# --- build model once with dense tensors so Conv1D is happy ---
dummy_x = tf.zeros((1, feature_count), dtype=tf.float32)      # shape (L=1, F)
dummy_pairs_prev = tf.constant([[0, 0]], dtype=tf.int64)      # shape (E=1, 2)
dummy_pairs_next = tf.constant([[0, 0]], dtype=tf.int64)      # shape (E=1, 2)
dummy_kmers = tf.constant([1], dtype=tf.int64)                # one "kmer" of length 1

_ = model((dummy_x, (dummy_pairs_prev, dummy_pairs_next), dummy_kmers),
          training=False)

# ✅ Point to testing/models/<feature>/<feature>
weights_path = os.path.normpath(
    os.path.join(HERE, "..", "models", feature, feature)
)
print("[DEBUG] loading weights from:", weights_path)

status = model.load_weights(weights_path)
status.expect_partial()  # we *know* not everything is used

model.model().summary()


# ---------- prediction helpers ----------
def predict_single(seq, fout):
    if feature in interbase_features:
        x = oneHotDi(seq)
        rev = oneHotDi(revSeq(seq))
    else:
        x = oneHot(seq)
        rev = oneHot(revSeq(seq))

    x, pairs_ = preprocess_with_selfloop(x)
    kmers = tf.constant([x.shape[0]], dtype=tf.int64)   # length of this sequence

    pred = predict_step((x, pairs_, kmers)).numpy()

    rev, rev_pairs = preprocess_with_selfloop(rev)
    # same kmers because rev has same length
    rev_pred = predict_step((rev, rev_pairs, kmers)).numpy()


    pred = rescale(pred, feature, minmax_params)
    rev_pred = rescale(rev_pred, feature, minmax_params)

    if feature in x_axis_features:
        rev_pred = -rev_pred

    pred = (pred + rev_pred[::-1]) / 2.0

    fout.write(seq + " ")
    np.savetxt(fout, pred, newline=" ", fmt="%.4f")
    fout.write("\n")


def predict_batch(seqBatch, fout):
    if feature in interbase_features:
        encodefunc = oneHotDi
    else:
        encodefunc = oneHot

    seqs = [encodefunc(s) for s in seqBatch]
    revs = [encodefunc(revSeq(s)) for s in seqBatch]

    seqtensor = tf.ragged.constant(seqs, ragged_rank=1)
    revtensor = tf.ragged.constant(revs, ragged_rank=1)

    (x, pairs_), kmers = prebatch_with_selfloop(seqtensor)
    pred = rescale(predict_step((x, pairs_, kmers)).numpy(), feature, minmax_params)

    (x, pairs_), kmers = prebatch_with_selfloop(revtensor)
    rev_pred = rescale(predict_step((x, pairs_, kmers)).numpy(), feature, minmax_params)

    if feature in x_axis_features:
        rev_pred = -rev_pred

    pred = tf.RaggedTensor.from_row_lengths(pred, kmers)
    rev_pred = tf.RaggedTensor.from_row_lengths(rev_pred, kmers)
    rev_pred = rev_pred[:, ::-1]

    pred = (pred + rev_pred) / 2.0

    np.savetxt(fout, pred.numpy(), newline="\n", fmt="%.4f")


# ---------- main ----------
if __name__ == "__main__":
    if seq:
        with (open(outputfile, "w") if outputfile else sys.stdout) as fout:
            predict_single(seq, fout)
    elif filename:
        with open(outputfile, "w") as fout:
            batch = []
            with open(filename) as fin:
                for line in fin:
                    s = line.strip().split()[0]
                    batch.append(s)
                    if len(batch) == batch_size:
                        predict_batch(batch, fout)
                        batch = []
                if batch:
                    predict_batch(batch, fout)
