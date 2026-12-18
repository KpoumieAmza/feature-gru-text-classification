"""Construit le vocabulaire (sur train uniquement) et les séquences numériques."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "output"
PAD, UNK = 0, 1
MAX_VOCAB, MIN_FREQ, PERCENTILE = 10_000, 2, 95


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def encode(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    """Tronque la fin (le titre est en haut de page) et complète avec des zéros."""
    ids = [vocab.get(t, UNK) for t in tokenize(text)][:max_len]
    return ids + [PAD] * (max_len - len(ids))


def read_csv(name: str) -> list[dict]:
    with (OUTPUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def main() -> None:
    texts = {r["id"]: r["texte"] for r in read_csv("textes_nettoyes.csv")}
    splits = read_csv("splits.csv")
    if set(texts) != {r["id"] for r in splits}:
        raise SystemExit("Textes et découpage différents : relancer prepare_dataset.py --refaire")

    train = [texts[r["id"]] for r in splits if r["split"] == "train"]
    counts = Counter(t for text in train for t in tokenize(text))
    words = [w for w, n in counts.most_common(MAX_VOCAB - 2) if n >= MIN_FREQ]
    vocab = {w: i for i, w in enumerate(words, start=2)}
    max_len = int(np.percentile([len(tokenize(t)) for t in train], PERCENTILE))

    arrays = {}
    for split in ("train", "val", "test"):
        part = [r for r in splits if r["split"] == split]
        arrays[f"x_{split}"] = np.array(
            [encode(texts[r["id"]], vocab, max_len) for r in part], dtype=np.int32)
        arrays[f"y_{split}"] = np.array([int(r["label"]) for r in part], dtype=np.int32)
        arrays[f"id_{split}"] = np.array([r["id"] for r in part])
    np.savez(OUTPUT / "sequences.npz", **arrays)

    config = {"vocab": vocab, "max_len": max_len}   # CONFIDENTIEL : contient des mots
    (OUTPUT / "tokenizer.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    print(f"Vocabulaire : {len(vocab) + 2} | longueur maximale : {max_len}")
    for split in ("train", "val"):
        x = arrays[f"x_{split}"]
        print(f"{split:5} : {x.shape} | mots inconnus : {(x == UNK).sum() / (x != PAD).sum():.1%}")


if __name__ == "__main__":
    main()
