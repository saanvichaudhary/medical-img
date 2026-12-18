"""
SimAM — parameter-free attention (Yang et al., ICML 2021), Keras port.

Contribution #2. Chosen over CBAM/SE precisely because it adds ZERO trainable
parameters: any accuracy change is attributable to the attention mechanism
itself, not to extra capacity. That makes the ablation row interpretable, and
it costs nothing on Colab free tier.

Energy function, per channel:

    e* = 4 * (var + lambda) / ((x - mean)^2 + 2*var + 2*lambda)

with mean/var computed over the spatial dimensions. Importance is 1/e*, and
the refined feature map is x * sigmoid(1/e*).

If this module does not improve results, report that. A clean negative result
on a parameter-free module is a legitimate finding and costs the paper nothing —
the contribution is the gating mechanism, not the attention block.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

try:                                            # Keras 3 (current Colab)
    _register = keras.saving.register_keras_serializable
except AttributeError:                          # Keras 2 fallback
    _register = keras.utils.register_keras_serializable


@_register(package="tb")
class SimAM(keras.layers.Layer):
    def __init__(self, lambda_: float = 1e-4, **kwargs):
        super().__init__(**kwargs)
        self.lambda_ = lambda_

    def call(self, x):
        # x: (B, H, W, C)
        shape = tf.shape(x)
        n = tf.cast(shape[1] * shape[2] - 1, x.dtype)          # H*W - 1
        mu = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
        d = tf.square(x - mu)                                   # (x - mu)^2
        v = tf.reduce_sum(d, axis=[1, 2], keepdims=True) / tf.maximum(n, 1.0)
        e_inv = d / (4.0 * (v + self.lambda_)) + 0.5             # 1 / e*
        return x * tf.sigmoid(e_inv)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"lambda_": self.lambda_})
        return cfg
