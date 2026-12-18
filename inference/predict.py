"""Classe un nouveau document : python inference/predict.py "chemin/du/fichier.pdf" """
import json
import sys
from pathlib import Path

import numpy as np
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.build_sequences import encode  # noqa: E402
from extraction.extract_first_page import extract  # noqa: E402
from preprocessing.clean_text import normalize  # noqa: E402

OUTPUT = ROOT / "output"


def predict(path: Path) -> dict:
    text, _, status = extract(path)
    if status != "ok":
        return {"classe": "à vérifier", "score": None, "raison": status}
    config = json.loads((OUTPUT / "tokenizer.json").read_text(encoding="utf-8"))
    threshold = json.loads((OUTPUT / "seuil.json").read_text(encoding="utf-8"))["seuil"]
    model = keras.models.load_model(OUTPUT / "gru_reference.keras")
    x = np.array([encode(normalize(text), config["vocab"], config["max_len"])])
    score = float(model.predict(x, verbose=0)[0, 0])
    label = "mémoire" if score >= threshold else "autre document"
    return {"classe": label, "score": round(score, 4), "seuil": round(threshold, 4)}


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_file():
        raise SystemExit('Usage : python inference/predict.py "chemin/du/fichier.pdf"')
    print(predict(Path(sys.argv[1])))
