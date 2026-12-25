"""
ocr.py — Lecture des captures d'écran (consigne de l'enseignant du 11/11 : la démo lit des captures).

Chaîne : capture(s) → préparation de l'image → OCR Tesseract (français + anglais)
         → retrait de la barre d'état et des boutons → fusion des captures (le texte
         qui se répète quand on fait défiler l'écran est retiré) → texte.

Pourquoi Tesseract ? Libre, hors ligne, modèle français disponible (tesseract-ocr-fra),
renvoie la position de chaque ligne : on peut donc surligner les clauses SUR l'image.
Limite à documenter : la qualité dépend de la résolution ; mesurée par le CER
(taux d'erreur par caractère) avec evaluer_ocr().
"""
import re
import unicodedata

import numpy as np

BOUTONS = {"accepter", "j'accepte", "refuser", "continuer", "retour", "suivant", "valider", "fermer",
           "accept", "decline", "continue", "back", "next", "ok", "annuler", "cancel", "menu", "accueil"}


def angle_inclinaison(image, max_angle=6.0, pas=0.5):
    """Redressement d'une photo : on cherche l'angle pour lequel les lignes de texte sont
    les plus horizontales (profil de projection horizontal le plus « contrasté »).
    Une capture d'écran est déjà droite : l'angle trouvé vaut 0 et rien ne change."""
    from PIL import Image
    petit = image.convert("L")
    petit = petit.resize((600, max(1, int(600 * petit.height / petit.width))))
    encre = Image.eval(petit, lambda v: 255 if v < 128 else 0)       # texte sombre → blanc

    def nettete(a):
        profil = np.asarray(encre.rotate(a, resample=Image.BILINEAR)).sum(1).astype(float)
        return np.square(np.diff(profil)).sum()
    angles = np.arange(-max_angle, max_angle + pas / 2, pas)
    scores = [nettete(a) for a in angles]
    meilleur = float(angles[int(np.argmax(scores))])
    return meilleur if abs(meilleur) >= pas and max(scores) > 1.05 * nettete(0) else 0.0


def _preparer(image):
    """Niveaux de gris + agrandissement : Tesseract lit mieux un texte d'au moins ~20 px de haut."""
    from PIL import Image, ImageOps
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image).convert("RGB")
    angle = angle_inclinaison(image)
    if angle:                         # photo d'un papier prise un peu de travers
        image = image.rotate(angle, expand=True, fillcolor="white", resample=Image.BICUBIC)
    gris = ImageOps.autocontrast(image.convert("L"))
    facteur = 2 if gris.width < 1200 else 1
    if facteur > 1:
        gris = gris.resize((gris.width * facteur, gris.height * facteur), Image.LANCZOS)
    return image, gris, facteur


# Moteur d'OCR : "tesseract" (logiciel à installer) ou "easyocr" (bibliothèque Python, installée avec pip).
MOTEUR = "tesseract"
_LECTEUR_EASYOCR = None


def choisir_moteur(moteur):
    global MOTEUR
    MOTEUR = moteur


def precharger_easyocr():
    """Charge EasyOCR une fois au démarrage (et télécharge ses modèles la toute première fois),
    pour que la première analyse ne soit pas ralentie."""
    global _LECTEUR_EASYOCR
    if _LECTEUR_EASYOCR is None:
        import easyocr
        _LECTEUR_EASYOCR = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)


def _lire_easyocr(originale, gris, f):
    """EasyOCR renvoie des morceaux de texte avec leur boîte ; on regroupe ceux d'une même ligne."""
    global _LECTEUR_EASYOCR
    if _LECTEUR_EASYOCR is None:
        import easyocr
        _LECTEUR_EASYOCR = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
    # EasyOCR n'a pas besoin de l'agrandissement fait pour Tesseract : on repart de l'image d'origine
    # et on la réduit si elle est grande (au plus 1100 pixels de large), ce qui divise le temps de calcul.
    from PIL import Image, ImageOps
    petite = ImageOps.autocontrast(originale.convert("L"))
    f = min(1.0, 1100 / petite.width)
    if f < 1:
        petite = petite.resize((int(petite.width * f), int(petite.height * f)), Image.LANCZOS)
    morceaux = []
    for boite, texte, confiance in _LECTEUR_EASYOCR.readtext(np.asarray(petite), detail=1, paragraph=False,
                                                             canvas_size=1600, batch_size=8):
        xs, ys = [p[0] / f for p in boite], [p[1] / f for p in boite]
        morceaux.append({"texte": texte, "boite": [min(xs), min(ys), max(xs), max(ys)], "conf": float(confiance) * 100})
    morceaux.sort(key=lambda m: ((m["boite"][1] + m["boite"][3]) / 2, m["boite"][0]))
    lignes = []
    for m in morceaux:
        centre = (m["boite"][1] + m["boite"][3]) / 2
        if lignes and abs(centre - lignes[-1]["centre"]) < 0.5 * (m["boite"][3] - m["boite"][1]):
            L = lignes[-1]
            L["mots"].append(m)
        else:
            lignes.append({"centre": centre, "mots": [m]})
    sortie = []
    H = originale.height
    for L in lignes:
        mots = sorted(L["mots"], key=lambda m: m["boite"][0])
        texte = " ".join(m["texte"] for m in mots)
        boite = [min(m["boite"][0] for m in mots), min(m["boite"][1] for m in mots),
                 max(m["boite"][2] for m in mots), max(m["boite"][3] for m in mots)]
        sortie.append({"texte": texte, "boite": boite, "confiance": float(np.mean([m["conf"] for m in mots])),
                       "ecran": _element_ecran(texte, boite, H)})
    return originale, sortie


def lire_lignes(image, langues="fra+eng"):
    """OCR d'une capture → liste de lignes {texte, boite(x0,y0,x1,y1), confiance}."""
    originale, gris, f = _preparer(image)
    if MOTEUR == "easyocr":
        return _lire_easyocr(originale, gris, f)
    import pytesseract
    d = pytesseract.image_to_data(gris, lang=langues, config="--psm 4", output_type=pytesseract.Output.DICT)
    lignes = {}
    for i, mot in enumerate(d["text"]):
        if not mot.strip() or float(d["conf"][i]) < 0:
            continue
        k = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        x, y, w, h = (d[c][i] / f for c in ("left", "top", "width", "height"))
        L = lignes.setdefault(k, {"mots": [], "boite": [x, y, x + w, y + h], "conf": []})
        L["mots"].append(mot)
        L["conf"].append(float(d["conf"][i]))
        b = L["boite"]
        L["boite"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
    H = originale.height
    sortie = []
    for L in sorted(lignes.values(), key=lambda L: (L["boite"][1], L["boite"][0])):
        texte = " ".join(L["mots"])
        sortie.append({"texte": texte, "boite": L["boite"], "confiance": float(np.mean(L["conf"])),
                       "ecran": _element_ecran(texte, L["boite"], H)})
    return originale, sortie


def _element_ecran(texte, boite, hauteur):
    """Vrai pour la barre d'état (heure, batterie, réseau) et les boutons de l'application."""
    t = texte.strip().lower()
    haut = boite[3] < 0.06 * hauteur
    bas = boite[1] > 0.92 * hauteur
    if haut and (re.search(r"\b\d{1,2}[:h.]\d{2}\b", t) or "%" in t or re.search(r"\b(4g|5g|lte|wifi)\b", t)):
        return True
    if t.strip(" .!>«»") in BOUTONS:
        return True
    return (haut or bas) and len(t.split()) <= 3


def captures_vers_texte(images):
    """Plusieurs captures d'un même contrat (on fait défiler l'écran) → un seul texte.
    Une ligne déjà lue sur la capture précédente (recouvrement du défilement) n'est pas répétée."""
    vues, morceaux, toutes, redressees = set(), [], [], []
    for n, img in enumerate(images):
        originale, lignes = lire_lignes(img)
        redressees.append(originale)
        for L in lignes:
            # clé sans accents ni ponctuation : l'OCR lit parfois « à » sur une capture et « a » sur la suivante
            cle = re.sub(r"\W+", "", unicodedata.normalize("NFKD", L["texte"].lower()).encode("ascii", "ignore").decode())
            L["capture"] = n
            toutes.append(L)
            if L["ecran"] or not cle or cle in vues:
                L["garde"] = False
                continue
            L["garde"] = True
            vues.add(cle)
            morceaux.append(L["texte"])
    return "\n".join(morceaux), toutes, redressees


def lire_pdf(chemin, max_pages=30, resolution=110):
    """PDF → (pages de texte, images des pages, lignes avec positions).

    * PDF « texte » (exporté depuis un site ou Word) : le texte est extrait directement
      (pdfplumber, x_tolerance=1 comme à la phase 1) — plus fiable que l'OCR.
    * PDF scanné (une photo par page, aucun texte sélectionnable) : la page est transformée
      en image puis lue par l'OCR, comme une capture d'écran.
    Les positions des lignes servent à surligner les clauses sur l'image de chaque page."""
    import pdfplumber
    pages, images, lignes = [], [], []
    with pdfplumber.open(chemin) as pdf:
        for n, p in enumerate(pdf.pages[:max_pages]):
            texte = p.extract_text(x_tolerance=1) or ""
            if len(texte.strip()) >= 20:
                image = p.to_image(resolution=resolution).original.convert("RGB")
                f = resolution / 72
                par_ligne = {}
                for m in p.extract_words(x_tolerance=1):
                    par_ligne.setdefault(round(m["top"] / 3), []).append(m)
                for mots in par_ligne.values():
                    lignes.append({"texte": " ".join(m["text"] for m in mots), "capture": n, "ecran": False,
                                   "boite": [min(m["x0"] for m in mots) * f, min(m["top"] for m in mots) * f,
                                             max(m["x1"] for m in mots) * f, max(m["bottom"] for m in mots) * f]})
            else:                                   # page scannée : OCR
                redressee, lignes_ocr = lire_lignes(p.to_image(resolution=300).original)
                k = resolution / 300
                image = redressee.resize((int(redressee.width * k), int(redressee.height * k)))
                for L in lignes_ocr:
                    L["boite"] = [v * k for v in L["boite"]]
                    L["capture"] = n
                    lignes.append(L)
                texte = "\n".join(L["texte"] for L in lignes_ocr)
            pages.append(texte)
            images.append(image)
    return pages, images, lignes


def surligner(image, lignes, phrases_signalees, couleur=(197, 122, 169, 85)):
    """Dessine un cadre semi-transparent sur les lignes qui appartiennent à une phrase signalée."""
    from PIL import Image, ImageDraw
    image = image.convert("RGBA")
    calque = Image.new("RGBA", image.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(calque)
    from difflib import SequenceMatcher
    cibles = [re.sub(r"\W+", "", p.lower()) for p in phrases_signalees]

    def appartient(cle):
        # une ligne d'écran peut contenir la fin d'une phrase et le début de la suivante :
        # on surligne si un long morceau de la ligne se trouve dans une phrase signalée
        for c in cibles:
            if cle in c:
                return True
            m = SequenceMatcher(None, cle, c, autojunk=False).find_longest_match(0, len(cle), 0, len(c))
            if m.size >= max(20, 0.4 * len(cle)):
                return True
        return False
    for L in lignes:
        cle = re.sub(r"\W+", "", L["texte"].lower())
        if len(cle) >= 8 and appartient(cle):
            x0, y0, x1, y1 = L["boite"]
            d.rectangle([x0 - 3, y0 - 2, x1 + 3, y1 + 2], fill=couleur, outline=(109, 44, 95, 255), width=2)
    return Image.alpha_composite(image, calque).convert("RGB")


# ---------------------------------------------------------------------------
# Évaluation de l'OCR : CER (Character Error Rate)
# ---------------------------------------------------------------------------
def distance_edition(a: str, b: str) -> int:
    """Nombre minimal d'insertions, suppressions et substitutions pour passer de a à b."""
    prec = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cour = [i]
        for j, cb in enumerate(b, 1):
            cour.append(min(prec[j] + 1, cour[j - 1] + 1, prec[j - 1] + (ca != cb)))
        prec = cour
    return prec[-1]


def cer(reference: str, lu: str) -> float:
    norm = lambda s: re.sub(r"\s+", " ", s).strip()
    ref, hyp = norm(reference), norm(lu)
    return distance_edition(ref, hyp) / max(len(ref), 1)
