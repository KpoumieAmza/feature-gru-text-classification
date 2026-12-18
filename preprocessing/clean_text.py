"""Normalise le texte extrait. La même fonction servira à l'inférence."""
import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output" / "premieres_pages.csv"
TARGET = ROOT / "output" / "textes_nettoyes.csv"


def normalize(text: str) -> str:
    """Conserve accents et chiffres ; retire seulement le bruit évident."""
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # mots coupés en fin de ligne
    text = re.sub(r"[^\w\s'°.,:;/()-]|_", " ", text)
    text = re.sub(r"([.,:;/()'-])\1+", r"\1", text)  # ponctuation répétée
    return " ".join(text.split())


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit("Lancer d'abord extraction/extract_first_page.py")
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter=";"))

    labels = {}
    for r in rows:
        labels.setdefault(r["id"], set()).add(r["label"])

    kept, seen, excluded = [], set(), Counter()
    for r in rows:
        if r["statut"] != "ok":
            excluded["texte inexploitable"] += 1
        elif len(labels[r["id"]]) > 1:
            excluded["classes contradictoires"] += 1
        elif r["id"] in seen:
            excluded["copie exacte"] += 1
        else:
            seen.add(r["id"])
            kept.append({"id": r["id"], "label": r["label"], "methode": r["methode"],
                         "texte": normalize(r["texte"])})
    if not kept:
        raise SystemExit("Aucun document exploitable.")

    with TARGET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kept[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(kept)

    words = sorted(len(r["texte"].split()) for r in kept)
    print(f"Documents conservés : {len(kept)} {dict(Counter(r['label'] for r in kept))}")
    print(f"Exclus : {dict(excluded)}")
    print(f"Mots (min / médiane / max) : {words[0]} / {words[len(words) // 2]} / {words[-1]}")


if __name__ == "__main__":
    main()
