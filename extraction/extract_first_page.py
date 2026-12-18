"""Extrait le texte de la première page de chaque PDF (traitement 100 % local)."""
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DATA, OUTPUT, TESSDATA = ROOT / "data", ROOT / "output", ROOT / "tessdata"
CLASSES = {"memoires": 1, "autres_documents": 0}
MIN_CHARS = 30          # en dessous : texte natif jugé absent
SCAN_MAX_CHARS = 200    # page surtout occupée par une image et peu de texte : OCR
SCAN_COVERAGE = 0.8
OCR_DPI = 300

pymupdf.TOOLS.mupdf_display_errors(False)  # pas de détails de documents à l'écran


def count_alnum(text: str) -> int:
    return sum(c.isalnum() for c in text)


def image_coverage(page: pymupdf.Page) -> float:
    """Part de la page couverte par sa plus grande image."""
    areas = [abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info()]
    return max(areas, default=0) / abs(page.rect)


WATERMARK = re.compile(r"(scanned (with|by)|scann[ée]e? (avec|par))?\s*cam\s?scanner", re.I)
WORD = re.compile(r"[^\W\d_]{3,}")


def clean_ocr(text: str) -> str:
    """Retire le filigrane du scanner, les espaces en trop et les lignes de bruit."""
    lines = (" ".join(l.split()) for l in WATERMARK.sub("", text).splitlines())
    return "\n".join(l for l in lines if WORD.search(l) or re.search(r"\d{2}", l))


def score(text: str) -> float:
    """Heuristique : favorise les mots plausibles, pénalise les symboles isolés."""
    good = sum(len(w) for w in WORD.findall(text) if re.search(r"[aeiouyàâéèêëîïôùû]", w, re.I))
    return good - 0.3 * (len("".join(text.split())) - good)


def flatten(gray: np.ndarray) -> np.ndarray:
    """Supprime les ombres et le fond inégal d'une photo ou d'un scan."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    background = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 21)
    background = cv2.resize(background, (gray.shape[1], gray.shape[0]))
    return cv2.divide(gray, background, scale=255)


def ocr_image(image: np.ndarray) -> str:
    height, width = image.shape
    with pymupdf.open() as doc:
        page = doc.new_page(width=width * 72 / OCR_DPI, height=height * 72 / OCR_DPI)
        page.insert_image(page.rect, stream=cv2.imencode(".png", image)[1].tobytes())
        textpage = page.get_textpage_ocr(
            language="fra+eng", dpi=OCR_DPI, full=True, tessdata=str(TESSDATA))
        return clean_ocr(page.get_text(textpage=textpage))


def ocr_page(page: pymupdf.Page) -> tuple[str, str]:
    """Essaie plusieurs préparations de l'image et garde la plus lisible."""
    pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, :pix.width]
    flat = flatten(gray)
    dy, dx = int(pix.height * 0.07), int(pix.width * 0.07)
    results = {"brut": ocr_image(gray), "aplati": ocr_image(flat),
               "recadre": ocr_image(flat[dy:-dy, dx:-dx])}  # sans le cadre décoratif
    if max(map(score, results.values())) < 100:  # page peut-être pivotée
        for k, angle in ((1, 90), (2, 180), (3, 270)):
            results[f"rotation{angle}"] = ocr_image(np.ascontiguousarray(np.rot90(flat, k)))
    best = max(results, key=lambda name: score(results[name]))
    return results[best], f"ocr_{best}"


IMAGES = {".png", ".jpg", ".jpeg"}


def open_document(path: Path) -> pymupdf.Document:
    """Ouvre un PDF, ou place une image sur une page A4 (même résolution pour l'OCR)."""
    if path.suffix.lower() not in IMAGES:
        return pymupdf.open(path)
    pix = pymupdf.Pixmap(str(path))
    width, height = (842, 595) if pix.width > pix.height else (595, 842)
    doc = pymupdf.open()
    doc.new_page(width=width, height=height).insert_image(
        pymupdf.Rect(0, 0, width, height), filename=str(path))
    return doc


def extract(path: Path) -> tuple[str, str, str]:
    """Retourne (texte, méthode, statut)."""
    method = "aucune"
    try:
        with open_document(path) as doc:
            if doc.needs_pass:
                return "", method, "protege"
            if doc.page_count == 0:
                return "", method, "vide"
            page = doc[0]
            text, method = page.get_text(sort=True), "natif"
            n = count_alnum(text)
            if n < MIN_CHARS or (n < SCAN_MAX_CHARS and image_coverage(page) >= SCAN_COVERAGE):
                method = "ocr"
                text, method = ocr_page(page)
    except Exception as exc:  # un fichier défaillant ne doit pas arrêter le traitement
        return "", method, f"erreur_{type(exc).__name__}"
    return text.strip(), method, "ok" if count_alnum(text) >= MIN_CHARS else "texte_insuffisant"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def build_report(rows: list[dict]) -> str:
    lines = [f"PyMuPDF {pymupdf.VersionBind} | OCR {OCR_DPI} dpi | "
             f"seuils {MIN_CHARS}/{SCAN_MAX_CHARS}/{SCAN_COVERAGE}"]
    for name in CLASSES:
        subset = [r for r in rows if r["classe"] == name]
        sizes = [r["nb_caracteres"] for r in subset if r["statut"] == "ok"]
        lines += ["", f"[{name}] {len(subset)} fichiers",
                  f"  méthodes : {dict(Counter(r['methode'] for r in subset))}",
                  f"  statuts  : {dict(Counter(r['statut'] for r in subset))}"]
        if sizes:
            lines.append(f"  caractères (min / médiane / max) : "
                         f"{min(sizes)} / {median(sizes):.0f} / {max(sizes)}")
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r["classe"])
    lines += ["", f"Copies exactes en trop : {len(rows) - len(by_id)}",
              f"Fichiers présents dans les deux classes : "
              f"{sum(len(set(c)) > 1 for c in by_id.values())}"]
    return "\n".join(lines)


def main() -> None:
    missing = [l for l in ("fra", "eng") if not (TESSDATA / f"{l}.traineddata").is_file()]
    if missing:
        raise SystemExit("Données OCR absentes : lancer setup_ocr.py")
    files = [(name, p) for name in CLASSES for p in sorted((DATA / name).rglob("*"))
             if p.is_file() and p.suffix.lower() in IMAGES | {".pdf"}]
    if not files:
        raise SystemExit("Aucun PDF ni image dans data/memoires ou data/autres_documents.")

    rows, mapping = [], []
    for index, (name, path) in enumerate(files, 1):
        try:
            with path.open("rb") as f:
                doc_id = hashlib.file_digest(f, "sha256").hexdigest()[:16]
        except OSError:
            print(f"\nFichier n°{index} inaccessible, ignoré.")
            continue
        text, method, status = extract(path)
        rows.append({"id": doc_id, "classe": name, "label": CLASSES[name], "methode": method,
                     "statut": status, "nb_caracteres": count_alnum(text), "texte": text})
        mapping.append({"id": doc_id, "fichier": path.relative_to(DATA).as_posix()})
        print(f"\rTraitement : {index}/{len(files)}", end="", flush=True)

    if not rows:
        raise SystemExit("Aucun fichier accessible.")
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "premieres_pages.csv", rows)      # CONFIDENTIEL
    write_csv(OUTPUT / "correspondance.csv", mapping)    # CONFIDENTIEL
    report = build_report(rows)                          # anonyme, partageable
    (OUTPUT / "rapport_extraction.txt").write_text(report, encoding="utf-8")
    print(f"\n\n{report}")


if __name__ == "__main__":
    main()
