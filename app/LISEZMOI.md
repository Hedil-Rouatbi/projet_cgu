# Application Streamlit : lancer l'interface sur votre ordinateur (VS Code)

L'application reprend la démonstration du notebook 10 dans une interface web locale. Elle a trois onglets : **Captures d'écran**, **Document (PDF ou photo)** et **Texte**. Elle utilise le modèle XLM-R entraîné dans le notebook 08. Un GPU n'est pas nécessaire : le processeur suffit.

## 1. Ce qu'il faut installer une seule fois

| Logiciel | Où le trouver | Remarque |
|---|---|---|
| Python 3.10 à 3.12 | python.org | Sous Windows, cochez **« Add Python to PATH »** pendant l'installation |
| VS Code + extension **Python** | code.visualstudio.com | |
| OCR (lecture des images) | **Rien à installer à part** : EasyOCR s'installe avec les autres bibliothèques (`requirements_app.txt`). | Facultatif : si Tesseract est installé (installateur Windows depuis github.com/UB-Mannheim/tesseract, avec **French**), l'application l'utilise à la place, car il est plus rapide. **N'installez jamais Tesseract depuis un autre site.** |

Avec EasyOCR, la **première** lecture d'une image télécharge ses modèles (environ 100 Mo), puis chaque capture prend environ 10 secondes sur processeur.

## 2. Récupérer le modèle depuis Google Drive

Le modèle pèse environ 1,1 Go : il n'est pas dans l'archive.
1. Dans Google Drive, ouvrez `MyDrive/projet_cgu/modeles/`.
2. Faites un clic droit sur le dossier **`xlmr_claudette`**, puis **Télécharger**. Drive crée un fichier zip.
3. Décompressez-le dans `projet_cgu/modeles/`. Vous devez obtenir :

```
projet_cgu/
└── modeles/
    └── xlmr_claudette/
        ├── config.json
        ├── model.safetensors
        ├── seuils.json
        ├── tokenizer.json
        └── (autres fichiers du tokeniseur)
```

**Attention au double dossier :** Drive crée souvent `xlmr_claudette/xlmr_claudette/`. Les fichiers doivent être **directement** dans `modeles/xlmr_claudette/`.

## 3. Installer les bibliothèques (dans VS Code)

1. **Fichier → Ouvrir le dossier**, puis choisissez le dossier `projet_cgu`.
2. **Terminal → Nouveau terminal**, puis tapez :

```bash
python -m venv .venv
```

3. Activez l'environnement.
   - Windows (PowerShell) : `.venv\Scripts\Activate.ps1`. En cas d'erreur de droits, tapez d'abord `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
   - Windows (cmd) : `.venv\Scripts\activate.bat`
   - Mac / Linux : `source .venv/bin/activate`
4. Installez les bibliothèques :

```bash
pip install -r app/requirements_app.txt
```

Comptez 5 à 10 minutes : PyTorch est volumineux. Si VS Code propose d'utiliser l'environnement `.venv`, acceptez.

## 4. Lancer l'application

Toujours dans le terminal, depuis le dossier `projet_cgu`, avec l'environnement activé :

```bash
streamlit run app/app_streamlit.py
```

Le navigateur s'ouvre sur **http://localhost:8501**. Le premier chargement du modèle prend environ 30 secondes.

Sous Windows, vous pouvez aussi double-cliquer sur `app/lancer_app.bat`.

Pour arrêter l'application, appuyez sur **Ctrl + C** dans le terminal.

## 5. En cas de problème

| Message | Solution |
|---|---|
| `Modèle introuvable dans …` | Vérifiez l'emplacement du dossier (étape 2), ou collez le bon chemin dans le champ « Dossier du modèle » de la barre latérale |
| `streamlit n'est pas reconnu…` | L'environnement n'est pas activé (étape 3.3), ou l'installation n'est pas terminée |
| « Aucun OCR installé » dans la barre latérale | Tapez `pip install easyocr` dans le terminal (environnement activé), puis relancez |
| `Failed loading language 'fra'` | Tesseract est installé sans le français : réinstallez-le en cochant **French**, ou désinstallez-le pour utiliser EasyOCR |
| L'analyse est lente | C'est normal sur processeur : quelques secondes par capture |

## 6. Fichiers de l'application

| Fichier | Rôle |
|---|---|
| `app_streamlit.py` | L'interface : onglets, affichage des clauses, images surlignées |
| `analyseur.py` | Chargement du modèle et des seuils, analyse d'un texte, de captures ou d'un PDF |
| `ocr.py` | Lecture des images (Tesseract ou EasyOCR), redressement des photos, retrait de la barre d'état et des boutons, PDF, surlignage, CER |
| `pretraitement.py` | Nettoyage, découpage en phrases (même code qu'en phase 1), contrôle hors périmètre |
