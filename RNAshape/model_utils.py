import numpy as np

# RNA bases for single-base encoding
BASES = ["A", "C", "G", "U", "N"]
BASE2IDX = {b: i for i, b in enumerate(BASES)}

# Dinucleotide combinations for step features
DINUC = [(a, b) for a in BASES for b in BASES]
DINUC2IDX = {pair: i for i, pair in enumerate(DINUC)}

def one_hot(seq):
    """One-hot encode single-base features."""
    arr = np.zeros((len(seq), len(BASES)), dtype=np.float32)
    for i, b in enumerate(seq):
        arr[i, BASE2IDX.get(b, BASE2IDX["N"])] = 1.0
    return arr

def one_hot_di(seq):
    """One-hot encode dinucleotide (step) features."""
    k = len(seq) - 1
    arr = np.zeros((k, len(DINUC)), dtype=np.float32)
    for i in range(k):
        pair = (seq[i], seq[i+1])
        arr[i, DINUC2IDX.get(pair, DINUC2IDX[("N","N")])] = 1.0
    return arr
