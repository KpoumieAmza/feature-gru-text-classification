"""Audit local de l'environnement. N'affiche ni noms de fichiers ni contenu."""
import platform
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = {
    "tensorflow": "tensorflow", "pymupdf": "pymupdf", "PIL": "pillow", "numpy": "numpy", "pandas": "pandas",
    "sklearn": "scikit-learn", "matplotlib": "matplotlib",
}


def check_modules() -> bool:
    ok = True
    for module, package in MODULES.items():
        try:
            version = getattr(import_module(module), "__version__", "inconnue")
            print(f"[OK]     {package} {version}")
        except Exception as exc:  # une DLL défaillante ne lève pas toujours ImportError
            print(f"[ERREUR] {package} : {type(exc).__name__}: {exc}")
            ok = False
    return ok


def check_ocr() -> bool:
    missing = [lang for lang in ("fra", "eng")
               if not (ROOT / "tessdata" / f"{lang}.traineddata").is_file()]
    if missing:
        print(f"[ERREUR] Langues OCR manquantes : {', '.join(missing)} (lancer setup_ocr.py)")
    else:
        print("[OK]     Données OCR fra et eng")
    return not missing


def count_pdfs() -> None:
    for name in ("memoires", "autres_documents"):
        folder = ROOT / "data" / name
        n = sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
        print(f"[INFO]   data/{name} : {n} PDF")


if __name__ == "__main__":
    print(f"Système : {platform.system()} {platform.release()}")
    print(f"Python  : {platform.python_version()}\n")
    modules_ok = check_modules()
    ocr_ok = check_ocr()
    count_pdfs()
    success = modules_ok and ocr_ok
    print("\nEnvironnement prêt." if success else "\nEnvironnement à corriger.")
    sys.exit(0 if success else 1)
