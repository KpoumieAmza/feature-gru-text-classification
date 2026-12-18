"""Cherche des raccourcis possibles, sur train et val uniquement."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.build_sequences import read_csv, tokenize  # noqa: E402


def main() -> None:
    texts = {r["id"]: r for r in read_csv("textes_nettoyes.csv")}
    splits = read_csv("splits.csv")
    rows = {s: [texts[r["id"]] for r in splits if r["split"] == s] for s in ("train", "val")}

    for label in ("1", "0"):
        part = [r for r in rows["train"] + rows["val"] if r["label"] == label]
        print(f"classe {label} : {len(part)} documents | mots (médiane) : "
              f"{np.median([len(tokenize(r['texte'])) for r in part]):.0f} | "
              f"méthodes : {dict(Counter(r['methode'] for r in part))}")

    def clean(r):
        return " ".join(t for t in tokenize(r["texte"]) if "moire" not in t and "encadr" not in t)

    vectorizer = TfidfVectorizer(min_df=2)
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(vectorizer.fit_transform(map(clean, rows["train"])), [r["label"] for r in rows["train"]])
    pred = model.predict(vectorizer.transform(map(clean, rows["val"])))
    y = np.array([r["label"] for r in rows["val"]])
    print(f"TF-IDF + régression logistique (val) : VP={((pred == '1') & (y == '1')).sum()} "
          f"FP={((pred == '1') & (y == '0')).sum()} FN={((pred == '0') & (y == '1')).sum()} "
          f"VN={((pred == '0') & (y == '0')).sum()}")
    order = np.argsort(model.coef_[0])[::-1][:20]
    print("\nÀ lire localement (peut contenir des noms) - indices de la classe mémoire :")
    print(", ".join(vectorizer.get_feature_names_out()[order]))


if __name__ == "__main__":
    main()
