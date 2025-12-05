import tensorflow as tf
import tensorflow as tf
from tensorflow import keras

layers = keras.layers
models = keras.models


class MPNNLayer(tf.keras.layers.Layer):
    def __init__(self, hidden_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.msg_dense = layers.Dense(hidden_dim, activation="relu")
        self.update_gru = layers.GRUCell(hidden_dim)
        self.dropout = layers.Dropout(dropout)

    def call(self, x, pair_prev, pair_next, training=False):
        # neighbor aggregation
        idx = tf.concat([pair_prev, pair_next], axis=0)

        src = tf.gather(x, idx[:, 0])
        dst = tf.gather(x, idx[:, 1])

        messages = self.msg_dense(src)
        messages = self.dropout(messages, training=training)

        # accumulate messages per node
        N = tf.shape(x)[0]
        agg = tf.math.unsorted_segment_sum(messages, idx[:, 1], N)

        # update
        out, _ = self.update_gru(agg, [x])
        return out


class DNAModel(tf.keras.Model):
    def __init__(self, hidden=128, mp_layers=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)

        self.embedding = layers.Dense(hidden, activation="relu")

        self.mp_layers = [
            MPNNLayer(hidden, dropout=dropout) for _ in range(mp_layers)
        ]

        self.final_dense = layers.Dense(1)

    def call(self, inputs, training=False):
        x, (pair_prev, pair_next), kmers = inputs

        x = self.embedding(x)

        for layer in self.mp_layers:
            h = layer(x, pair_prev, pair_next, training=training)
            x = x + h  # residual

        out = self.final_dense(x)

        return tf.squeeze(out, axis=-1)
