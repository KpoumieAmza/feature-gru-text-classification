"""Choisit le seuil sur val, puis évalue UNE SEULE FOIS sur test."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta
from sklearn.metrics import average_precision_score, fbeta_score, precision_recall_curve
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.build_sequences import read_csv  # noqa: E402

OUTPUT = ROOT / "output"


def choose_threshold(y, p) -> float:
    """Meilleur F2 (priorité au rappel) ; à égalité, le seuil le plus éloigné des scores."""
    s = np.unique(np.concatenate(([0.0], p, [1.0])))
    candidates = [((a + b) / 2, b - a) for a, b in zip(s[:-1], s[1:])]
    return float(max(candidates, key=lambda c: (fbeta_score(y, p >= c[0], beta=2), c[1]))[0])


def interval(k: int, n: int) -> str:
    """Proportion et intervalle de confiance à 95 % (Clopper-Pearson)."""
    if n == 0:
        return "non calculable"
    low = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    high = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return f"{k / n:.3f} ({k}/{n}) [IC95 {low:.2f} - {high:.2f}]"


def metrics(name, y, pred) -> list[str]:
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return [f"[{name}] VP={tp} FP={fp} FN={fn} VN={tn}",
            f"  accuracy    : {interval(tp + tn, len(y))}",
            f"  précision   : {interval(tp, tp + fp)}",
            f"  rappel      : {interval(tp, tp + fn)}",
            f"  spécificité : {interval(tn, tn + fp)}",
            f"  F1          : {f1:.3f}"]


def main() -> None:
    target = OUTPUT / "evaluation_test.txt"
    if target.exists():
        raise SystemExit(f"Test déjà évalué. Résultats dans output/{target.name}")
    model = keras.models.load_model(OUTPUT / "gru_reference.keras")
    data = np.load(OUTPUT / "sequences.npz")

    y_val, y_test = data["y_val"], data["y_test"]
    threshold = choose_threshold(y_val, model.predict(data["x_val"], verbose=0).ravel())
    (OUTPUT / "seuil.json").write_text(json.dumps({"seuil": threshold}), encoding="utf-8")

    p = model.predict(data["x_test"], verbose=0).ravel()
    texts = {r["id"]: r["texte"] for r in read_csv("textes_nettoyes.csv")}
    rule = np.array(["moire" in texts[i] for i in data["id_test"]])
    lines = [f"Seuil choisi sur val : {threshold:.4f}",
             *metrics("GRU", y_test, p >= threshold),
             f"  précision moyenne (AP) : {average_precision_score(y_test, p):.3f}",
             *metrics("Règle « moire »", y_test, rule)]
    target.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    precision, recall, _ = precision_recall_curve(y_test, p)
    plt.step(recall, precision, where="post")
    plt.xlabel("rappel")
    plt.ylabel("précision")
    plt.ylim(0, 1.05)
    plt.savefig(OUTPUT / "courbe_precision_rappel.png", dpi=150)


if __name__ == "__main__":
    main()
