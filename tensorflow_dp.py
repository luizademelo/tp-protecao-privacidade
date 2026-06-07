import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

class DPModelWrapper:
    def __init__(self, model, max_grad_norm=1.0, noise_multiplier=1.1, lr=0.01):
        self.model = model
        self.C = max_grad_norm
        self.noise = noise_multiplier
        self.lr = lr
        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction=tf.keras.losses.Reduction.NONE
        )

    @tf.function
    def train_step(self, x_batch, y_batch):
        batch_size = tf.shape(x_batch)[0]
        # Lista para armazenar gradientes por amostra
        accumulated_grads = [tf.zeros_like(var) for var in self.model.trainable_variables]

        # Loop sequencial sobre as amostras do lote (microbatch size = 1)
        for i in tf.range(batch_size):
            x_i = x_batch[i:i+1]
            y_i = y_batch[i:i+1]

            with tf.GradientTape() as tape:
                logits = self.model(x_i, training=True)
                per_sample_loss = self.loss_fn(y_i, logits)
                loss = tf.reduce_mean(per_sample_loss)

            grads = tape.gradient(loss, self.model.trainable_variables)
            # Recorta os gradientes no limiar C
            clipped_grads, _ = tf.clip_by_global_norm(grads, self.C)

            for j in range(len(accumulated_grads)):
                accumulated_grads[j] += clipped_grads[j]

        # Adicao de ruido gaussiano
        for j in range(len(accumulated_grads)):
            noise_std = self.noise * self.C
            random_noise = tf.random.normal(
                shape=tf.shape(accumulated_grads[j]), mean=0.0, stddev=noise_std
            )
            # Soma do gradiente clipado total com o ruido e divide pelo tamanho do lote
            total_grad = (accumulated_grads[j] + random_noise) / tf.cast(batch_size, tf.float32)
            # Atualizacao manual do SGD
            self.model.trainable_variables[j].assign_sub(self.lr * total_grad)

def build_cnn(in_channels=1, linear_input=512):
    model = models.Sequential([
        layers.InputLayer(input_shape=(28 if in_channels==1 else 32, 28 if in_channels==1 else 32, in_channels)),
        layers.Conv2D(16, (3, 3), padding='same', activation='tanh'),
        layers.MaxPooling2D((2, 2), strides=2),
        layers.Conv2D(32, (3, 3), padding='same', activation='tanh'),
        layers.MaxPooling2D((2, 2), strides=2),
        layers.Flatten(),
        layers.Dense(128, activation='tanh'),
        layers.Dense(10)
    ])
    return model
