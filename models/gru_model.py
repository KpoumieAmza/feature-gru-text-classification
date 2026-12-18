"""Architecture GRU de référence, volontairement petite (corpus réduit)."""
from tensorflow import keras
from tensorflow.keras import layers


def build_gru(vocab_size: int, max_len: int) -> keras.Model:
    inputs = keras.Input(shape=(max_len,), dtype="int32", name="texte")
    x = layers.Embedding(vocab_size, 64, mask_zero=True)(inputs)  # 0 = padding ignoré
    x = layers.GRU(32)(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(16, activation="relu", name="representation_texte")(x)  # pour la fusion
    outputs = layers.Dense(1, activation="sigmoid", name="proba_memoire")(x)
    model = keras.Model(inputs, outputs, name="gru_reference")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.Precision(name="precision"),
                 keras.metrics.Recall(name="recall")])
    return model
