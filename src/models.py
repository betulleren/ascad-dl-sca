from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_mlp_best(
    input_shape: Tuple[int, ...] = (700,),
    num_classes: int = 256,
    learning_rate: float = 1e-5,
    activation: str = "relu",
) -> tf.keras.Model:
    """
    Referans makaledeki (Benadjila et al., 2018) MLP_best mimarisi:
    6 adet 200 nöronlu gizli katman + Softmax çıkış katmanı.
    Varsayılan aktivasyon 'relu'dur; iyileştirme deneyleri için 'selu' vb. desteklenir.
    """
    act = activation.lower()
    initializer = "lecun_normal" if act == "selu" else "glorot_uniform"

    inputs = layers.Input(shape=input_shape)
    x = inputs

    for _ in range(6):
        x = layers.Dense(200, activation=act, kernel_initializer=initializer)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model_name = "MLP_best" if act == "relu" else f"MLP_best_{act}"
    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    optimizer = optimizers.RMSprop(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn_best(
    input_shape: Tuple[int, int] = (700, 1),
    num_classes: int = 256,
    learning_rate: float = 1e-5,
    dense_units: int = 4096,
    dropout_rate: float = 0.0,
    use_batchnorm: bool = False,
) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)
    x = inputs

    for filters in [64, 128, 256, 512, 512]:
        x = layers.Conv1D(filters=filters, kernel_size=11, padding="same", activation="relu")(x)
        if use_batchnorm:
            x = layers.BatchNormalization()(x)
        x = layers.AveragePooling1D(pool_size=2, strides=2, padding="valid")(x)

    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CNN_best")
    model.compile(
        optimizer=optimizers.RMSprop(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model