"""Télécharge les langues OCR dans ./tessdata et teste l'OCR sur une page fictive."""
from pathlib import Path
from urllib.request import urlretrieve

import pymupdf

ROOT = Path(__file__).resolve().parent
TESSDATA = ROOT / "tessdata"
URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/{}.traineddata"

TESSDATA.mkdir(exist_ok=True)
for lang in ("fra", "eng"):
    target = TESSDATA / f"{lang}.traineddata"
    if not target.exists():
        partial = target.with_suffix(".part")
        urlretrieve(URL.format(lang), partial)
        partial.replace(target)
    print(f"[OK] langue {lang}")

# Page fictive transformée en image : aucun document réel n'est utilisé
source = pymupdf.open()
source.new_page().insert_text((72, 100), "MEMOIRE DE MASTER", fontsize=28)
pixmap = source[0].get_pixmap(dpi=200)
scan = pymupdf.open()
page = scan.new_page()
page.insert_image(page.rect, pixmap=pixmap)

textpage = page.get_textpage_ocr(language="fra+eng", dpi=300, full=True, tessdata=str(TESSDATA))
text = page.get_text(textpage=textpage).upper()
if "MASTER" not in text:
    raise SystemExit("[ERREUR] L'OCR n'a pas reconnu le texte de test.")
print("[OK] OCR fonctionnel")
