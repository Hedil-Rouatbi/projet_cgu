# Perspectives : le corpus tunisien

Ce dossier contient le travail préparé pour évaluer le système sur les contrats tunisiens, qui n'a pas été
mené jusqu'au bout dans ce projet : les 13 contrats (1 126 phrases) ont été collectés, nettoyés et découpés
(notebooks 01 à 05), mais pas annotés.

| Fichier | Contenu |
|---|---|
| `Guide_annotation_CGU.docx` | Guide d'annotation, version 1.1 (catégories, exemples, cas difficiles) |
| `07_ablation_tunisie.ipynb` | Expérience prête : découpage par entreprise, ablation A (CLAUDETTE seul), B (Tunisie seule), C (les deux), pour B1 et XLM-R. Il s'arrête automatiquement tant que l'annotation n'est pas faite. |

Pour le reprendre : annoter le fichier `donnees/annotations/annotation_cgu_tunisie.xlsx` avec le guide
(au moins 6 entreprises), puis exécuter le notebook 07 après le notebook 08.
