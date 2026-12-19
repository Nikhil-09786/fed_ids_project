"""Keras models. All take a 2-D input (batch, n_features).

* ``cnn_attention`` – the v1 architecture from the report (Conv1D x2 + 4-head self-attention +
  residual/LayerNorm + GAP + Dense). 100,353 parameters for the binary task.
* ``ft_attention``  – v2 lightweight model: each feature becomes a learned token (value x embedding +
  per-feature bias), followed by one small self-attention block. Unlike Conv1D it does not assume
  neighbouring columns are related, so the arbitrary order of tabular features does not matter.
* ``mlp``           – tiny dense baseline for the smallest edge footprint.
"""

from __future__ import annotations

import keras
from keras import layers


def _head(x, n_classes: int):
    if n_classes == 2:
        return layers.Dense(1, activation="sigmoid", name="out")(x)
    return layers.Dense(n_classes, activation="softmax", name="out")(x)


def cnn_attention(n_features: int, n_classes: int) -> keras.Model:
    inp = keras.Input((n_features,), name="features")
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    att = layers.MultiHeadAttention(num_heads=4, key_dim=32)(x, x)
    x = layers.LayerNormalization()(layers.Add()([x, att]))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    return keras.Model(inp, _head(x, n_classes), name="cnn_attention")


@keras.saving.register_keras_serializable(package="fedids")
class FeatureTokenizer(layers.Layer):
    """x[:, j] -> x[:, j] * W[j] + b[j]  (one d-dim token per feature)."""

    def __init__(self, d_token: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.d_token = d_token

    def build(self, input_shape):
        n = input_shape[-1]
        self.w = self.add_weight(shape=(n, self.d_token), initializer="glorot_uniform", name="w")
        self.b = self.add_weight(shape=(n, self.d_token), initializer="zeros", name="b")

    def call(self, x):
        return x[..., None] * self.w + self.b

    def get_config(self):
        return {**super().get_config(), "d_token": self.d_token}


def ft_attention(n_features: int, n_classes: int, d_token: int = 16, heads: int = 2) -> keras.Model:
    inp = keras.Input((n_features,), name="features")
    t = FeatureTokenizer(d_token)(inp)
    att = layers.MultiHeadAttention(num_heads=heads, key_dim=d_token // heads)(t, t)
    t = layers.LayerNormalization()(layers.Add()([t, att]))
    ff = layers.Dense(d_token, activation="relu")(t)
    t = layers.LayerNormalization()(layers.Add()([t, ff]))
    x = layers.GlobalAveragePooling1D()(t)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dropout(0.1)(x)
    return keras.Model(inp, _head(x, n_classes), name="ft_attention")


def mlp(n_features: int, n_classes: int) -> keras.Model:
    inp = keras.Input((n_features,), name="features")
    x = layers.Dense(64, activation="relu")(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    return keras.Model(inp, _head(x, n_classes), name="mlp")


BUILDERS = {"cnn_attention": cnn_attention, "ft_attention": ft_attention, "mlp": mlp}


def build(name: str, n_features: int, n_classes: int, lr: float = 1e-3) -> keras.Model:
    if name not in BUILDERS:
        raise ValueError(f"unknown model '{name}', choose from {list(BUILDERS)}")
    model = BUILDERS[name](n_features, n_classes)
    loss = "binary_crossentropy" if n_classes == 2 else "sparse_categorical_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=["accuracy"])
    return model


def predict_scores(model: keras.Model, X, batch_size: int = 4096):
    """Positive-class probability (binary) or class-probability matrix (multiclass)."""
    p = model.predict(X, batch_size=batch_size, verbose=0)
    return p[:, 0] if p.shape[1] == 1 else p
