# Lecteur intelligent de CGU

Détection automatique des clauses défavorables dans les conditions générales d'utilisation (CGU) des applications et services en ligne.

**Auteure :** Hedil Rouatbi — 5DS, groupe G3
**Cadre :** projet semestriel de traitement automatique du langage naturel (NLP), 2026-2027
**Encadrant :** Dr Nizar Omheni

---

## Sommaire

1. [Contexte et problème](#1-contexte-et-problème)
2. [Objectif et tâche](#2-objectif-et-tâche)
3. [Données](#3-données)
4. [Méthodologie](#4-méthodologie)
5. [Protocole d'évaluation](#5-protocole-dévaluation)
6. [Résultats](#6-résultats)
7. [Analyse d'erreurs](#7-analyse-derreurs)
8. [Application de démonstration](#8-application-de-démonstration)
9. [Installation et exécution](#9-installation-et-exécution)
10. [Organisation du dépôt](#10-organisation-du-dépôt)
11. [Limites et perspectives](#11-limites-et-perspectives)
12. [Reproductibilité](#12-reproductibilité)
13. [Références](#13-références)

---

## 1. Contexte et problème

Presque personne ne lit les conditions générales d'utilisation avant de les accepter : elles sont longues, rédigées dans un langage juridique et souvent affichées sur un petit écran. Elles contiennent pourtant des clauses qui jouent contre l'utilisateur, par exemple :
- le fournisseur peut fermer le compte sans préavis ;
- il peut modifier le contrat à tout moment ;
- les litiges sont réglés devant un tribunal étranger ou par un arbitre.

Ce projet propose un outil qui lit ces textes à la place de l'utilisateur et lui montre, phrase par phrase, les clauses à lire avant d'accepter, avec une explication simple.

## 2. Objectif et tâche

**Tâche NLP :** classification multi-étiquette de phrases. Chaque phrase d'un contrat est soit normale, soit rattachée à une ou plusieurs des 8 catégories de clauses potentiellement abusives définies par le corpus CLAUDETTE.

| Catégorie | Ce qu'elle signifie pour l'utilisateur |
|---|---|
| Limitation de responsabilité | Le fournisseur se dégage de sa responsabilité en cas de problème. |
| Résiliation unilatérale | Le fournisseur peut suspendre ou fermer le compte seul. |
| Modification unilatérale | Le fournisseur peut changer le contrat, le service ou les prix seul. |
| Suppression de contenu | Le fournisseur peut supprimer ce que l'utilisateur publie. |
| Contrat par simple utilisation | Le simple fait d'utiliser le service vaut acceptation du contrat. |
| Loi applicable | Le contrat impose une loi qui n'est peut-être pas celle du pays de l'utilisateur. |
| Juridiction | Le contrat impose un tribunal précis en cas de litige. |
| Arbitrage | Les litiges sont réglés par un arbitre et non par un tribunal. |

**Entrées acceptées par la démonstration :** captures d'écran (une ou plusieurs, du même contrat), PDF texte ou scanné, photo d'un contrat papier, ou texte collé.

## 3. Données

| Corpus | Usage dans le projet | Source et licence |
|---|---|---|
| CLAUDETTE (LexGLUE, sous-tâche `unfair_tos`) : 9 414 phrases en anglais issues de 50 contrats de services en ligne | Entraînement, validation et test, avec le découpage officiel : 5 532 / 2 275 / 1 607 phrases | Lippi et al. (2019) ; Chalkidis et al. (2022) ; licence CC BY 4.0 ; téléchargé automatiquement depuis le Hugging Face Hub |
| 13 contrats tunisiens (12 entreprises, 1 126 phrases en français) | Collectés, nettoyés et découpés en phrases pendant la phase 1, mais non annotés ; utilisés uniquement comme illustration qualitative dans la démonstration, sans score | Textes publics, usage académique, non redistribués dans ce dépôt |

**Nettoyage de CLAUDETTE.** 63 phrases du train étaient des doublons ou des quasi-doublons de phrases de la validation ou du test. Elles ont été retirées du train pour éviter une fuite d'information. Le train compte donc 5 469 phrases.

**Déséquilibre.** Environ 89 % des phrases ne contiennent aucune clause défavorable. Certaines catégories sont rares : l'arbitrage n'a que 28 exemples d'entraînement.

**Choix de périmètre.** L'entraînement et l'évaluation chiffrée portent sur CLAUDETTE seul. Annoter les contrats tunisiens demandait un travail d'annotation manuelle qui n'a pas pu être mené dans les délais. Cette limite est assumée et discutée dans le rapport. Le dossier `perspectives/` contient le guide d'annotation et l'expérience prête à exécuter pour reprendre ce travail.

## 4. Méthodologie

### 4.1 Prétraitement

Le module `app/pretraitement.py` reprend le code de la phase 1 :
- normalisation du texte et suppression des lignes parasites (date d'impression, liens, menus, barre d'état des captures) ;
- pour les PDF de plusieurs pages, suppression des en-têtes et pieds de page répétés ;
- découpage en phrases, en gardant l'article auquel chaque phrase appartient et en ignorant les titres et les fragments trop courts ;
- contrôle d'entrée : un texte qui ne ressemble pas à des conditions d'utilisation (par exemple une recette de cuisine) est refusé avec un message clair, au lieu de produire des prédictions sans sens.

### 4.2 Systèmes de référence (notebook 06)

| Système | Description |
|---|---|
| B0 | Classe majoritaire : ne prédit jamais de clause. Sert à montrer pourquoi l'exactitude est trompeuse. |
| B1-bis | Règles de mots-clés écrites à la main, une liste par catégorie. |
| B1 | TF-IDF (n-grammes de mots et de caractères) et régression logistique, une par catégorie (One-vs-Rest), avec C et `class_weight` (compensation du déséquilibre) choisis sur la validation (C = 30). |

### 4.3 Modèle principal (notebook 08)

- Modèle de base : `xlm-roberta-base` (multilingue, pour pouvoir traiter aussi des textes en français).
- Tête de classification à 8 sorties sigmoïdes (multi-étiquette).
- Fonction de perte : entropie croisée binaire avec `pos_weight` par catégorie, pour compenser le déséquilibre.
- Optimiseur AdamW, taux d'apprentissage 2e-5, 10 époques, longueur maximale 128 jetons.
- Boucle d'entraînement écrite à la main (PyTorch), meilleure époque choisie sur le macro-F1 de validation.
- 3 graines aléatoires (13, 42, 2026) ; les résultats sont donnés en moyenne ± écart-type.
- Seuils de décision réglés séparément pour chaque catégorie sur la validation.
- Le modèle de la graine 2026 est enregistré dans `modeles/xlmr_claudette` pour la démonstration.

### 4.4 Chaîne de la démonstration

```
captures / photo / PDF / texte
  -> OCR (Tesseract ou EasyOCR) ou extraction directe du texte du PDF
  -> redressement des photos de travers, fusion des captures qui se chevauchent
  -> nettoyage, découpage en phrases, contrôle hors périmètre
  -> XLM-RoBERTa fine-tuné + seuils par catégorie
  -> clauses regroupées par catégorie + encadrement des clauses sur les images
```

## 5. Protocole d'évaluation

- **Métrique principale : macro-F1** sur les 8 catégories. Elle donne le même poids à chaque catégorie, y compris les plus rares.
- Métriques secondaires : micro-F1 et F1 binaire (la phrase contient-elle au moins une clause défavorable ?).
- Tous les réglages (C, seuils, meilleure époque) sont choisis sur la validation. Le test officiel n'est utilisé qu'une fois, pour le résultat final.
- Écart-type calculé avec `ddof=1` (écart-type d'échantillon) sur les 3 graines : il mesure le hasard de l'entraînement.
- Intervalles de confiance à 95 % par bootstrap apparié (1 000 tirages des phrases du test) : ils mesurent le hasard de l'échantillon de test et permettent de dire si l'écart entre deux systèmes est significatif (notebook 11).
- Ablation : on retire un composant (seuils réglés, n-grammes de caractères) et on mesure ce que le système perd (notebook 11).
- OCR : taux d'erreur par caractère (CER) mesuré sur une capture dont le texte exact est connu.

## 6. Résultats

Test officiel de CLAUDETTE, 1 607 phrases.

| Système | macro-F1 | micro-F1 | F1 binaire |
|---|---|---|---|
| B0 classe majoritaire | 0,000 | 0,000 | 0,000 |
| B1-bis règles de mots-clés | 0,503 | 0,411 | 0,444 |
| B1 TF-IDF + régression logistique (C = 30) | **0,788** | 0,756 | 0,825 |
| XLM-RoBERTa base fine-tuné (10 époques, 3 graines) | 0,760 ± 0,024 | 0,754 | 0,819 |

**Lecture des résultats :**
- B0 atteint une exactitude de 0,893 sans détecter aucune clause : c'est pourquoi l'exactitude n'est pas utilisée comme métrique.
- L'écart entre XLM-R et B1 (−0,028) est proche d'un écart-type, et le bootstrap confirme qu'il **n'est pas significatif** (tableau ci-dessous). On ne peut pas conclure qu'un système est meilleur que l'autre sur ce test.
- Par catégorie (graine 42), XLM-R fait mieux en juridiction (0,970 contre 0,848), où B1 s'appuie sur des expressions propres à un seul contrat. Il fait moins bien en arbitrage (0,632 contre 0,923), la catégorie la plus rare.
- XLM-R reste le modèle retenu pour la démonstration : il est multilingue et peut donc s'appliquer à des contrats en français, ce que B1, entraîné sur un vocabulaire anglais, ne permet pas. Ce choix repose sur ce critère, pas sur un meilleur score.

### 6.1 Intervalles de confiance (bootstrap, notebook 11)

1 000 tirages avec remise des 1 607 phrases du test ; B1 (graine 42) et le modèle XLM-R enregistré (graine 2026, meilleure validation).

| Mesure | Valeur | IC à 95 % |
|---|---|---|
| macro-F1 B1 | 0,788 | [0,727 ; 0,830] |
| macro-F1 XLM-R (graine 2026) | 0,769 | [0,699 ; 0,817] |
| Différence XLM-R − B1 | −0,019 | [−0,070 ; 0,032] |

L'intervalle de la différence contient 0, et XLM-R ne fait mieux que B1 que dans 22 % des tirages : l'écart n'est pas significatif. Par catégorie, l'intervalle le plus large est celui de l'arbitrage pour XLM-R, [0,23 ; 0,83], avec seulement 7 exemples au test.

### 6.2 Ablation (notebook 11)

| Composant retiré | Système | Avec | Sans | Écart |
|---|---|---|---|---|
| Seuils réglés par catégorie (remplacés par 0,5) | B1 | 0,788 | 0,770 | −0,018 |
| Seuils réglés par catégorie (remplacés par 0,5) | XLM-R | 0,769 | 0,645 | −0,124 |
| n-grammes de caractères | B1 | 0,788 | 0,768 | −0,020 |

- Pour XLM-R, régler les seuils est indispensable. Les seuils retenus sont hauts (0,60 à 0,95) : le `pos_weight` pousse le modèle vers des probabilités élevées, que le réglage compense. Trois seuils étaient au bord de la grille (0,95) : avec une grille élargie jusqu'à 0,99 (même règle, choix sur la validation), ils passent à 0,96, 0,98 et 0,98 ; le macro-F1 de validation monte de 0,764 à 0,772, mais celui du test reste stable (0,769 contre 0,767). Le bord de la grille n'avait donc pas d'effet réel, et les résultats principaux sont conservés.
- Pour B1, le gain des seuils réglés vient surtout de l'arbitrage (7 exemples au test).
- Les n-grammes de caractères apportent un gain modeste (+0,020) pour une représentation 2,2 fois plus grande (43 816 dimensions contre 20 273).

### 6.3 Généralisation au français (test traduit, notebook 12)

Les 1 607 phrases du test ont été traduites automatiquement en français (`Helsinki-NLP/opus-mt-en-fr`), avec les mêmes étiquettes. B1 et XLM-R sont appliqués tels quels : aucun réentraînement, seuils réglés sur la validation anglaise.

| Système | macro-F1 anglais | macro-F1 français | Écart |
|---|---|---|---|
| B1 TF-IDF + régression logistique | 0,788 | 0,000 | −0,788 |
| XLM-R fine-tuné (graine 2026) | 0,769 | 0,574 | −0,195 |

| Écart (bootstrap, 1 000 tirages) | Valeur | IC à 95 % | Significatif |
|---|---|---|---|
| XLM-R − B1, en français | 0,573 | [0,493 ; 0,637] | oui |
| XLM-R français − XLM-R anglais | −0,195 | [−0,269 ; −0,128] | oui |

- **B1 ne détecte plus aucune clause en français** : son vocabulaire appris est anglais.
- **XLM-R garde une partie de ses capacités** et devient significativement meilleur que B1. C'est la justification chiffrée de son choix pour la démonstration.
- Sa perte est réelle et significative. Les catégories exprimées par des verbes courants résistent bien (limitation, suppression, contrat par utilisation, modification : baisse de 0,02 à 0,06). Celles qui reposent sur un terme juridique précis chutent : juridiction (0,938 → 0,222, « jurisdiction » est traduit par « compétence ») et arbitrage (0,588 → 0,308).
- La traduction automatique fait elle-même des erreurs (« free trials » traduit par « procès libres », noms de services traduits), qui expliquent une partie de la baisse.

## 7. Analyse d'erreurs

Le notebook 09 analyse les erreurs du modèle XLM-R sur le test :
- **89 erreurs** au total : 41 faux négatifs (clause manquée) et 48 faux positifs (fausse alerte).
- La confusion la plus fréquente oppose **résiliation unilatérale** et **modification unilatérale**, deux catégories dont le vocabulaire est proche (« le fournisseur peut, à tout moment… »).
- **Le taux d'erreur augmente avec la longueur de la phrase :** 1,3 % pour les phrases de moins de 15 mots, contre 10,9 % pour les phrases de 60 mots ou plus. Les phrases longues mélangent souvent plusieurs idées et sont tronquées à 128 jetons.
- **Règles de mots-clés (B1-bis), catégorie arbitrage :** la règle signale 132 phrases, dont 126 fausses alertes. Toutes viennent de phrases qui décrivent la procédure d'arbitrage (« arbitrat… ») sans être elles-mêmes la clause qui impose l'arbitrage. Le diagnostic du notebook confirme cette cause.
- Un échantillon de 40 erreurs (20 clauses manquées, 20 fausses alertes, tirées avec une graine fixe) a été classé en 8 types, avec une cause plausible pour chacune :

| Type d'erreur | Erreurs | Clauses manquées | Fausses alertes | % |
|---|---|---|---|---|
| Mention sans clause | 8 | 0 | 8 | 20 |
| Annotation discutable | 6 | 2 | 4 | 15 |
| Phrase longue ou coupée | 6 | 4 | 2 | 15 |
| Catégories proches | 6 | 5 | 1 | 15 |
| Clause implicite | 5 | 5 | 0 | 12 |
| Formulation inhabituelle | 4 | 4 | 0 | 10 |
| Autre (limitation jugée équitable, indice lexical trompeur) | 3 | 0 | 3 | 8 |
| Négation ou exception | 2 | 0 | 2 | 5 |

- Les **fausses alertes** viennent surtout de phrases qui emploient le vocabulaire d'une catégorie sans imposer la règle (même mécanisme que la règle d'arbitrage, en plus subtil).
- Les **clauses manquées** viennent surtout de clauses qui ne sont pas dites avec les mots habituels : implicites, formulées de façon inhabituelle, dans des phrases longues ou proches d'une autre catégorie.
- 15 % des erreurs viennent de l'**annotation** elle-même : deux phrases de sens presque identique peuvent être étiquetées différemment dans CLAUDETTE.
- Les 40 lignes correspondent à 38 phrases différentes : une même phrase peut produire une clause manquée dans une catégorie et une fausse alerte dans une autre.

## 8. Application de démonstration

L'application web (`app/app_streamlit.py`) est pensée pour un utilisateur qui s'apprête à accepter des conditions d'utilisation.

**Fonctionnalités :**
- trois façons de donner le contrat : captures d'écran (plusieurs à la fois, dans l'ordre), document (PDF ou photo), ou texte collé ;
- prise de photo directe avec la caméra ;
- les lignes répétées d'une capture à l'autre ne sont lues qu'une fois ;
- verdict clair en haut du résultat (par exemple « 4 clauses à lire avant d'accepter ») et catégories trouvées ;
- pour chaque catégorie : une explication simple, les phrases concernées et une jauge de confiance du modèle ;
- les clauses repérées sont encadrées directement sur les captures ;
- tableau de toutes les phrases et texte lu par l'OCR, pour vérifier ;
- bouton « Nouvelle analyse » qui vide les fichiers et le résultat ;
- refus clair des documents hors sujet ;
- mention rappelant que l'outil ne remplace pas un avis juridique.

**Identité visuelle :** palette prune (#6D2C5F), mauve (#C57AA9) et rose poudré (#F8D7E3), titres en Cormorant Garamond.

Le notebook 10 contient la même chaîne avec une interface Gradio pour Colab, un aperçu qualitatif sur les contrats tunisiens et la mesure du CER de l'OCR.

## 9. Installation et exécution

### 9.1 Notebooks (Google Colab)

1. Copier le dossier dans `MyDrive/projet_cgu/`.
2. Ouvrir chaque notebook dans Google Colab et choisir **Exécution -> Modifier le type d'exécution -> GPU T4**.
3. Exécuter les notebooks dans l'ordre, avec **Exécution -> Tout exécuter**.

| Ordre | Notebook | Étape | Durée (GPU T4) |
|---|---|---|---|
| 1 | `notebooks/06_baselines_claudette.ipynb` | Exploration, doublons, B0, B1-bis, B1 | 10 à 15 min |
| 2 | `notebooks/08_transformer_claudette.ipynb` | XLM-RoBERTa fine-tuné, 3 graines, comparaison | 45 à 60 min |
| 3 | `notebooks/11_ablation_bootstrap.ipynb` | Ablation (seuils, n-grammes de caractères), intervalles de confiance par bootstrap, vérification de la grille des seuils | environ 5 min |
| 4 | `notebooks/12_test_traduit_francais.ipynb` | Test CLAUDETTE traduit en français, généralisation de B1 et XLM-R, bootstrap | environ 10 min |
| 5 | `notebooks/09_analyse_erreurs.ipynb` | Analyse d'erreurs, diagnostic des règles, bilan du classement des erreurs | environ 2 min |
| 6 | `notebooks/10_demonstration.ipynb` | Démonstration, OCR, Gradio, CER | environ 5 min |

Les résultats sont enregistrés dans `resultats/` et les modèles dans `modeles/` sur Google Drive. Ces dossiers ne sont pas dans le dépôt, car les modèles pèsent environ 1,1 Go chacun.

**Obtenir le modèle :** le modèle `modeles/xlmr_claudette` n'est pas fourni. Il est produit par le notebook 08 (45 à 60 min sur GPU T4), qui l'enregistre avec ses seuils dans `seuils.json`. Les notebooks 09, 10, 11 et 12 et l'application en ont besoin.

**Analyse d'erreurs :** la partie 6 du notebook 09 crée `resultats/erreurs/erreurs_a_classer.xlsx` (40 erreurs). Les colonnes `type_erreur` et `cause_plausible` se remplissent à la main, puis la partie 7 produit le bilan `bilan_types_erreurs.csv`. Si le fichier existe déjà, il n'est pas écrasé.

### 9.2 Application sur un ordinateur (Windows, VS Code)

Prérequis : Python 3.11 ou plus récent, et le dossier du modèle `modeles/xlmr_claudette` (produit par le notebook 08) copié depuis Google Drive dans `projet_cgu/modeles/`.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r app/requirements_app.txt
streamlit run app/app_streamlit.py
```

Le navigateur s'ouvre sur `http://localhost:8501`. L'OCR utilise Tesseract s'il est installé, sinon EasyOCR, installé avec pip. Les étapes détaillées sont dans `app/LISEZMOI.md`. Des fichiers de test sont fournis dans `app/exemples/`.

## 10. Organisation du dépôt

```
projet_cgu/
├── README.md                  ce document
├── requirements.txt           versions utilisées dans Colab
├── .streamlit/config.toml     thème de l'application
├── notebooks/
│   ├── 06_baselines_claudette.ipynb
│   ├── 08_transformer_claudette.ipynb
│   ├── 09_analyse_erreurs.ipynb
│   ├── 10_demonstration.ipynb
│   ├── 11_ablation_bootstrap.ipynb
│   └── 12_test_traduit_francais.ipynb
├── app/
│   ├── app_streamlit.py       interface web
│   ├── analyseur.py           chargement du modèle et prédiction
│   ├── ocr.py                 OCR, lecture des PDF, encadrement des clauses
│   ├── pretraitement.py       nettoyage, découpage en phrases, contrôle hors périmètre
│   ├── requirements_app.txt   dépendances pour l'ordinateur
│   ├── lancer_app.bat         lancement en double-clic sous Windows
│   ├── LISEZMOI.md            installation pas à pas
│   └── exemples/              fichiers de test (captures, photo, PDF, document hors sujet)
├── perspectives/
│   ├── 07_ablation_tunisie.ipynb   expérience prévue avec les contrats tunisiens annotés
│   ├── Guide_annotation_CGU.docx   guide d'annotation v1.1
│   └── LISEZMOI.md
└── docs/GUIDE_NOTEBOOKS.md    rôle de chaque notebook et fichiers produits
```

## 11. Limites et perspectives

**Limites :**
- Le passage au français n'est mesuré que sur une **traduction automatique** du test anglais : ce n'est pas un vrai contrat tunisien (vocabulaire, droit applicable et tournures différents), et la traduction fait elle-même des erreurs. Sur ce test, XLM-R perd 0,195 de macro-F1.
- En français, les seuils restent ceux réglés sur la validation anglaise : une partie de la baisse peut venir de seuils inadaptés.
- Les catégories rares, en particulier l'arbitrage, restent difficiles pour le modèle, et leurs scores sont très incertains (7 exemples d'arbitrage au test).
- Une partie des erreurs vient d'incohérences de l'annotation de CLAUDETTE : les scores sont donc légèrement pessimistes.
- Les seuils sont réglés sur une validation où certaines catégories ont peu d'exemples : un petit gain sur la validation (grille élargie : +0,008) ne se retrouve pas forcément sur le test (−0,002).
- Le modèle ne distingue pas toujours une limitation de responsabilité jugée équitable (faute de l'utilisateur) d'une limitation abusive.
- Les phrases longues sont tronquées à 128 jetons et produisent plus d'erreurs.
- La qualité dépend de l'OCR : une photo floue ou mal éclairée dégrade le texte lu.
- L'outil signale des clauses potentiellement défavorables. Il ne remplace pas un avis juridique.

**Perspectives :**
- Annoter les contrats tunisiens avec le guide fourni, puis exécuter l'expérience A/B/C du notebook 07 (CLAUDETTE seul, contrats tunisiens seuls, les deux).
- Traduire aussi l'entraînement et la validation en français, pour entraîner XLM-R sur les deux langues et régler des seuils adaptés au français.
- Augmenter la longueur maximale ou découper les phrases longues.
- Ajouter des exemples pour les catégories rares, ou combiner XLM-R et B1.
- Étendre l'outil à l'arabe.

## 12. Reproductibilité

- Graines : 13, 42 et 2026 pour l'entraînement ; 2026 pour le bootstrap (1 000 tirages) ; 42 pour l'échantillon des 40 erreurs.
- Versions des bibliothèques : `requirements.txt` (Colab, 24/12/2026, GPU T4).
- Modèle de base : `xlm-roberta-base`.
- Découpage officiel de LexGLUE, doublons retirés du train uniquement.
- Tous les réglages sont choisis sur la validation, jamais sur le test.

## 13. Références

- Lippi, M., Pałka, P., Contissa, G., Lagioia, F., Micklitz, H.-W., Sartor, G., Torroni, P. (2019). CLAUDETTE: an automated detector of potentially unfair clauses in online terms of service. *Artificial Intelligence and Law*, 27, 117-139.
- Chalkidis, I., Jana, A., Hartung, D., Bommarito, M., Androutsopoulos, I., Katz, D. M., Aletras, N. (2022). LexGLUE: A Benchmark Dataset for Legal Language Understanding in English. *ACL 2022*.
- Conneau, A., et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa). *ACL 2020*.
- Tiedemann, J., Thottingal, S. (2020). OPUS-MT — Building open translation services for the World. *EAMT 2020*.
- Dror, R., Baumer, G., Shlomov, S., Reichart, R. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. *ACL 2018*.