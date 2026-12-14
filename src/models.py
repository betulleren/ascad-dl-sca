from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_mlp_best(
    input_shape: Tuple[int, ...] = (700,),
    num_classes: int = 256,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Referans makaledeki (Benadjila et al., 2018) MLP_best mimarisi:
    6 adet 200 nöronlu ReLU gizli katman + Softmax çıkış katmanı.
    """
    inputs = layers.Input(shape=input_shape)
    x = inputs

    for _ in range(6):
        x = layers.Dense(200, activation="relu")(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="MLP_best")
    optimizer = optimizers.RMSprop(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model