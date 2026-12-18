"""Exporte les vecteurs textuels (16 valeurs) pour la fusion multimodale."""
from pathlib import Path

import numpy as np
from tensorflow import keras

OUTPUT = Path(__file__).resolve().parents[1] / "output"


def main() -> None:
    model = keras.models.load_model(OUTPUT / "gru_reference.keras")
    encoder = keras.Model(model.inputs, model.get_layer("representation_texte").output)
    encoder.save(OUTPUT / "gru_encodeur.keras")

    data = np.load(OUTPUT / "sequences.npz")
    arrays = {}
    for split in ("train", "val", "test"):
        arrays[f"id_{split}"] = data[f"id_{split}"]
        arrays[f"y_{split}"] = data[f"y_{split}"]
        arrays[f"v_{split}"] = encoder.predict(data[f"x_{split}"], verbose=0)
        print(f"{split:5} : {arrays[f'v_{split}'].shape}")
    np.savez(OUTPUT / "representations_texte.npz", **arrays)


if __name__ == "__main__":
    main()
