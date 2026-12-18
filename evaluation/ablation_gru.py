"""Sur val uniquement : que devient la prédiction si l'on retire les mots indices ?"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.build_sequences import encode, read_csv, tokenize  # noqa: E402
from models.gru_model import build_gru  # noqa: E402

OUTPUT = ROOT / "output"
SCENARIOS = {"texte complet": (), "sans « moire »": ("moire",),
             "sans « moire » ni « encadr »": ("moire", "encadr")}


def main() -> None:
    model = keras.models.load_model(OUTPUT / "gru_reference.keras")
    config = json.loads((OUTPUT / "tokenizer.json").read_text(encoding="utf-8"))
    vocab, max_len = config["vocab"], config["max_len"]
    texts = {r["id"]: r["texte"] for r in read_csv("textes_nettoyes.csv")}
    val = [r for r in read_csv("splits.csv") if r["split"] == "val"]
    y = np.array([int(r["label"]) for r in val])

    for name, clues in SCENARIOS.items():
        kept = [" ".join(t for t in tokenize(texts[r["id"]]) if not any(c in t for c in clues))
                for r in val]
        x = np.array([encode(t, vocab, max_len) for t in kept])
        p = model.predict(x, verbose=0).ravel()
        pred = p >= 0.5
        print(f"{name} : VP={(pred & (y == 1)).sum()} FP={(pred & (y == 0)).sum()} "
              f"FN={(~pred & (y == 1)).sum()} VN={(~pred & (y == 0)).sum()} | "
              f"score moyen des mémoires : {p[y == 1].mean():.2f}")

    # Contrôle du masque : ajouter du padding ne doit pas changer la prédiction
    flexible = build_gru(len(vocab) + 2, None)   # même réseau, longueur libre
    flexible.set_weights(model.get_weights())
    ids = encode(texts[val[0]["id"]], vocab, max_len)
    short = [i for i in ids if i != 0][:50]
    a, b = (flexible(np.array([short + [0] * n]), training=False).numpy().item() for n in (0, 100))
    print(f"Écart dû au padding : {abs(a - b):.6f}")


if __name__ == "__main__":
    main()
