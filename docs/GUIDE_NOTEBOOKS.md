# Guide des notebooks

Chaque notebook commence par son objectif et son lien avec le cahier des charges. Chaque partie se termine par une note « Pour le rapport ». Ce guide résume ce que fait chaque notebook, ce qu'il produit, et les questions probables de la soutenance.

## 06_baselines_claudette : les références

**Ce qu'il fait :**
1. Il charge CLAUDETTE et l'explore : 89 % de phrases normales, catégories rares.
2. Il cherche les doublons et quasi-doublons entre les ensembles, et les retire du train.
3. Il définit une fonction d'évaluation commune : macro-F1, micro-F1, F1 binaire, F1 par catégorie.
4. Il calcule trois baselines :
   - **B0**, toujours « normale » ;
   - **B1-bis**, des règles de mots-clés en anglais et en français ;
   - **B1**, TF-IDF de mots (1-2) et de caractères (2-5) + une régression logistique par catégorie. B1 est réglé sur la validation : grille de C et de `class_weight`, et un seuil par catégorie.

**Ce qu'il produit :** `doublons_claudette.json`, `resultats_claudette.csv`, `par_categorie_*.csv`, `b1_mots_importants_claudette.json`, `predictions/B1_claudette_test_42.csv`.

**Questions probables à la soutenance :**
- Pourquoi le macro-F1 et pas l'exactitude ?
- Pourquoi ne pas supprimer les mots vides ? Parce qu'ils portent la négation.
- Pourquoi régler sur la validation ?
- Pourquoi B1 a-t-il un écart-type de 0 ? Parce que le solveur liblinear est déterministe.

## 08_transformer_claudette : le système proposé

**Ce qu'il fait :**
1. Il mesure la longueur des phrases en tokens et choisit 128 : seulement 2,4 % des phrases sont coupées.
2. Il entraîne XLM-RoBERTa base avec une boucle écrite à la main :
   - une sigmoïde par catégorie ;
   - une perte BCE avec `pos_weight` pour les catégories rares ;
   - AdamW avec un taux d'apprentissage de 2e-5, un warmup de 10 % et 10 époques ;
   - la meilleure époque est choisie sur la validation.
3. Il répète l'entraînement avec 3 graines, compare aux baselines et analyse par catégorie.

**Ce qu'il produit :** `resultats_xlmr_claudette.csv`, `historique_xlmr_claudette.csv`, `comparaison_claudette_test.csv`, `figures/courbes_xlmr_claudette.png`, `predictions/XLMR_claudette_test_42.csv`, et le modèle `modeles/xlmr_claudette/`.

**Questions probables à la soutenance :**
- Pourquoi une sigmoïde et pas un softmax ?
- Pourquoi un petit taux d'apprentissage ?
- Pourquoi 10 époques ? Avec 5, la meilleure époque était toujours la dernière.
- Pourquoi XLM-R ne bat-il pas B1 sur CLAUDETTE ?

## 09_analyse_erreurs : où et pourquoi

**Ce qu'il fait :**
- Il liste les erreurs de deux types : FN (clause ratée) et FP (fausse alerte).
- Il les résume par catégorie, montre les catégories confondues entre elles et le taux d'erreur selon la longueur des phrases.
- Il diagnostique la règle d'arbitrage : précision de 0,045.
- Il compare B1 et XLM-R phrase par phrase.
- Il crée un fichier Excel de 40 erreurs à **classer à la main**. Une cellule fait ensuite le bilan des types d'erreur.

**Ce qu'il produit :** les fichiers de `resultats/erreurs/`, dont `erreurs_a_classer.xlsx` et `bilan_types_erreurs.csv`.

## 10_demonstration : l'outil

**Ce qu'il fait :**
1. Il prépare les images : redressement des photos, niveaux de gris, agrandissement.
2. Il lit le texte avec Tesseract (français + anglais) et retire la barre d'état et les boutons. Il fusionne les captures qui se chevauchent. Pour un PDF qui contient du texte, il extrait ce texte directement.
3. Il nettoie et découpe le texte en phrases, avec le même code qu'en phase 1.
4. Il contrôle les entrées hors périmètre.
5. Il passe les phrases au modèle `xlmr_claudette` et surligne les clauses sur les images.
6. Il montre un aperçu qualitatif sur les 13 contrats tunisiens, **sans score**.
7. Il ouvre l'interface Gradio, avec un lien public `gradio.live`.
8. Il mesure le CER de l'OCR.

**Ce qu'il produit :** `apercu_contrats_tunisiens.csv`, `ocr_cer.csv`, et la capture d'exemple surlignée.

## Ce qui reste à faire à la main

1. Classer les 40 erreurs (notebook 09, partie 6).
2. Préparer 5 à 10 captures avec leur texte exact dans `demo/captures_test/` pour le CER (notebook 10, partie 9).
3. Juger quelques exemples de l'aperçu tunisien, en le présentant comme une illustration (notebook 10, partie 7).
4. Rédiger le rapport, en expliquant le choix « CLAUDETTE seul » et sa limite.
