# Classification de documents : branche textuelle (GRU)

Objectif : reconnaître les **mémoires** (classe 1) parmi d’autres documents (classe 0), à partir de la **première page** seulement. Tout le traitement des documents est local.

Cette branche doit ensuite être fusionnée avec une branche visuelle (MobileNetV3).

## Installation (Windows, venv, terminal VS Code)

```bash
python -m pip install -r requirements.txt
python setup_ocr.py          # télécharge les langues fra et eng dans tessdata/
python check_environment.py
```

`requirements.txt` doit contenir : tensorflow, pymupdf, opencv-python-headless, pillow, numpy, pandas, scikit-learn, matplotlib. Pour figer les versions utilisées : `python -m pip freeze > requirements-lock.txt`.

## Données

- `data/memoires/` et `data/autres_documents/`
- Formats : PDF, PNG, JPG, JPEG. Une image doit être la première page d’un document distinct.

## Exécution, dans cet ordre

| Commande | Rôle |
|---|---|
| `python extraction/extract_first_page.py` | Texte natif ou OCR de la première page |
| `python preprocessing/clean_text.py` | Normalisation, retrait des copies exactes |
| `python dataset/prepare_dataset.py` | Découpage 70/15/15 (`--refaire` pour recommencer) |
| `python dataset/build_sequences.py` | Vocabulaire et séquences |
| `python training/train_gru.py` | Entraînement |
| `python evaluation/ablation_gru.py` | Effet du retrait des mots indices |
| `python evaluation/audit_biais.py` | Recherche de raccourcis et modèle simple |

## Méthode

- **Extraction :** texte natif si disponible, sinon OCR (300 dpi) avec plusieurs préparations d’image ; la plus lisible est choisie par une heuristique. La mention « CamScanner » est retirée.
- **Découpage :** stratifié, graine 42, textes très similaires (cosinus ≥ 0,9) gardés ensemble.
- **Vocabulaire et longueur maximale :** appris sur `train` uniquement (fréquence ≥ 2, 95e centile).
- **Modèle :** Embedding (64), GRU (32), Dropout (0,5), Dense (16, `representation_texte`), sortie sigmoïde.
- **Entraînement :** Adam (0,001), lots de 8, poids de classe, arrêt anticipé (patience 8) sur la loss de validation.

## Résultats provisoires (validation seulement)

`train` : 85 documents. `val` : 19 documents (5 mémoires, 14 autres). Vocabulaire : 504. Longueur maximale : 300. Seuil : 0,5.

| Approche | VP | FP | FN | VN |
|---|---|---|---|---|
| GRU | 5 | 0 | 0 | 14 |
| Règle « la page contient *moire* » | 5 | 0 | 0 | 14 |
| GRU, mots *moire* et *encadr* retirés de `val` | 5 | 0 | 0 | 14 |
| TF-IDF + régression logistique, sans ces mots | 5 | 0 | 0 | 14 |

**Le jeu de test n’a pas été évalué.**

## Limites

- Très peu de mémoires en validation : pour un rappel de 5/5, l’intervalle de confiance à 95 % va d’environ 48 % à 100 %.
- Aucun gain mesuré du GRU par rapport aux méthodes simples.
- Sur `train` + `val`, 25 des 78 autres documents sont en texte natif, contre aucun des 26 mémoires : biais possible lié à la qualité du texte.
- Des termes de filière et de lieu figurent parmi les indices du modèle simple : la généralisation à d’autres établissements n’est pas démontrée.
- L’OCR peut mal lire les polices décoratives, le manuscrit et les logos.
- L’usage de la seule première page reste une hypothèse à valider sur un corpus plus varié.

## Reste à faire

- [ ] Diversifier le corpus
- [ ] Choisir le seuil sur `val`, puis évaluer une seule fois sur `test`
- [ ] Inférence sur un nouveau document (`inference/predict.py`)
- [ ] Exporter les vecteurs `representation_texte` pour la fusion
- [ ] Comparer les stratégies de fusion avec la branche visuelle

## Confidentialité

Ne jamais publier `data/` ni `output/` (textes, noms de fichiers, vocabulaire, modèle entraîné). Vérifier avec `git status` avant chaque envoi.
