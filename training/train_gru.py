"""Entraîne le GRU sur train, le surveille sur val. Le jeu de test n'est pas utilisé."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.gru_model import build_gru  # noqa: E402

OUTPUT, SEED = ROOT / "output", 42


def report(name: str, y: np.ndarray, pred: np.ndarray) -> None:
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    print(f"{name} (val) : VP={tp} FP={fp} FN={fn} VN={tn}")


def main() -> None:
    keras.utils.set_random_seed(SEED)
    data = np.load(OUTPUT / "sequences.npz")
    config = json.loads((OUTPUT / "tokenizer.json").read_text(encoding="utf-8"))
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]

    # Poids inverses de la fréquence, calculés sur train
    counts = np.bincount(y_train, minlength=2)
    weights = len(y_train) / (2 * counts)

    model = build_gru(len(config["vocab"]) + 2, config["max_len"])
    history = model.fit(
        x_train, y_train, sample_weight=weights[y_train],
        validation_data=(x_val, y_val, weights[y_val]),
        epochs=50, batch_size=8, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True)])
    model.save(OUTPUT / "gru_reference.keras")

    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.xlabel("époque")
    plt.ylabel("loss pondérée")
    plt.legend()
    plt.savefig(OUTPUT / "courbes_loss.png", dpi=150)

    report("GRU", y_val, model.predict(x_val, verbose=0).ravel() >= 0.5)

    # Référence sans apprentissage : la page contient-elle « moire » ?
    with (OUTPUT / "textes_nettoyes.csv").open(encoding="utf-8-sig", newline="") as f:
        texts = {r["id"]: r["texte"] for r in csv.DictReader(f, delimiter=";")}
    rule = np.array(["moire" in texts[i] for i in data["id_val"]])
    report("Règle « moire »", y_val, rule)


if __name__ == "__main__":
    main()
