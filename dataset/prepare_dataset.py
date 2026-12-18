"""Découpe les documents en train / val / test (70 / 15 / 15), sans séparer les quasi-doublons."""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output" / "textes_nettoyes.csv"
TARGET = ROOT / "output" / "splits.csv"
SEED, THRESHOLD, MIN_PER_CLASS = 42, 0.9, 10


def group_near_duplicates(texts: list[str]) -> list[int]:
    """Réunit les textes très similaires (versions d'un même document)."""
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(texts)
    similarity = cosine_similarity(matrix)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if similarity[i, j] >= THRESHOLD:
                parent[find(j)] = find(i)
    return [find(i) for i in range(len(texts))]


def main() -> None:
    if TARGET.exists() and "--refaire" not in sys.argv:
        raise SystemExit("Découpage déjà fait. Ajouter --refaire seulement avant tout entraînement.")
    if not SOURCE.is_file():
        raise SystemExit("Lancer d'abord preprocessing/clean_text.py")
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))

    counts = Counter(r["label"] for r in rows)
    print(f"Documents par classe : {dict(counts)}")
    if len(counts) != 2 or min(counts.values()) < MIN_PER_CLASS:
        raise SystemExit(f"Découpage impossible : au moins {MIN_PER_CLASS} documents par classe.")

    groups = defaultdict(list)
    for row, group in zip(rows, group_near_duplicates([r["texte"] for r in rows])):
        groups[group].append(row)

    rng = random.Random(SEED)
    split_of = {}
    for label in sorted(counts):
        # un groupe mixte est rattaché à sa classe majoritaire
        own = [g for g, m in groups.items()
               if Counter(r["label"] for r in m).most_common(1)[0][0] == label]
        rng.shuffle(own)
        quota = round(0.15 * counts[label])
        filled = Counter()
        for g in own:
            size = len(groups[g])
            split = next((s for s in ("test", "val") if filled[s] + size <= quota), "train")
            filled[split] += size
            split_of[g] = split

    out = [{"id": r["id"], "label": r["label"], "split": split_of[g], "groupe": g}
           for g, members in groups.items() for r in members]
    with TARGET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(out)

    for split in ("train", "val", "test"):
        print(f"{split:5} : {dict(Counter(r['label'] for r in out if r['split'] == split))}")
    print(f"Groupes : {len(groups)} | plus grand : {max(map(len, groups.values()))}")


if __name__ == "__main__":
    main()
