"""
analyseur.py — Le cœur de l'application, sans interface.

    capture(s) / photo / PDF / texte
      -> OCR ou extraction du texte (ocr.py)
      -> nettoyage et découpage en phrases, contrôle hors périmètre (pretraitement.py)
      -> modèle XLM-R fine-tuné sur CLAUDETTE (notebook 08) + seuils réglés sur la validation
      -> clauses par catégorie + surlignage sur les images

Même chaîne que le notebook 10, réorganisée en fichiers pour l'application Streamlit.
"""
import json
import os
import re
import shutil
import unicodedata
from pathlib import Path

import numpy as np

from ocr import captures_vers_texte, lire_pdf, surligner
from pretraitement import decouper_phrases, nettoyer_pages, nettoyer_texte, verifier_entree

CATEGORIES = ["limitation_responsabilite", "resiliation_unilaterale", "modification_unilaterale",
              "suppression_contenu", "contrat_par_utilisation", "loi_applicable",
              "juridiction", "arbitrage"]
NOMS_AFFICHES = {
    "limitation_responsabilite": "Limitation de responsabilité",
    "resiliation_unilaterale": "Résiliation unilatérale",
    "modification_unilaterale": "Modification unilatérale",
    "suppression_contenu": "Suppression de contenu",
    "contrat_par_utilisation": "Contrat par simple utilisation",
    "loi_applicable": "Loi applicable",
    "juridiction": "Juridiction",
    "arbitrage": "Arbitrage",
}
EXPLICATIONS = {
    "limitation_responsabilite": "Le fournisseur se dégage de sa responsabilité en cas de problème.",
    "resiliation_unilaterale": "Le fournisseur peut suspendre ou fermer votre compte seul.",
    "modification_unilaterale": "Le fournisseur peut changer le contrat, le service ou les prix seul.",
    "suppression_contenu": "Le fournisseur peut supprimer ce que vous publiez.",
    "contrat_par_utilisation": "Le simple fait d'utiliser le service vaut acceptation du contrat.",
    "loi_applicable": "Le contrat impose une loi qui n'est peut-être pas celle de votre pays.",
    "juridiction": "Le contrat impose un tribunal précis en cas de litige.",
    "arbitrage": "Les litiges sont réglés par un arbitre et non par un tribunal.",
}

# Dossier du modèle : variable d'environnement MODELE_CGU, sinon projet_cgu/modeles/xlmr_claudette
RACINE_PROJET = Path(__file__).resolve().parents[1]
DOSSIER_MODELE_DEFAUT = Path(os.environ.get("MODELE_CGU", RACINE_PROJET / "modeles" / "xlmr_claudette"))


def normaliser(texte):
    texte = unicodedata.normalize("NFC", str(texte)).replace("\u00a0", " ").replace("\u2019", "'")
    return re.sub(r"\s+", " ", texte).strip()


def configurer_ocr():
    """Choisit le moteur d'OCR : Tesseract s'il est installé, sinon EasyOCR s'il est installé
    (pip install easyocr). Renvoie "tesseract", "easyocr" ou None."""
    import ocr
    try:
        if configurer_tesseract():
            ocr.choisir_moteur("tesseract")
            return "tesseract"
    except ImportError:
        pass
    try:
        import easyocr  # noqa: F401
        ocr.choisir_moteur("easyocr")
        return "easyocr"
    except ImportError:
        return None


def configurer_tesseract():
    """Trouve le programme Tesseract (OCR). Sous Windows, il n'est souvent pas dans le PATH :
    on essaie alors son emplacement d'installation habituel. Renvoie True s'il est disponible."""
    import pytesseract
    if shutil.which("tesseract"):
        return True
    candidats = [os.environ.get("TESSERACT_CMD", ""),                       # chemin donné à la main
                 r"C:\Program Files\Tesseract-OCR\tesseract.exe",           # installation « pour tous »
                 r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),  # « pour moi seul »
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Tesseract-OCR", "tesseract.exe"),
                 "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"]
    for chemin in candidats:
        if chemin and os.path.exists(chemin):
            pytesseract.pytesseract.tesseract_cmd = chemin
            return True
    return False


class Analyseur:
    """Charge le modèle une fois, puis analyse des textes, des captures ou des PDF."""

    def __init__(self, dossier_modele=DOSSIER_MODELE_DEFAUT):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dossier_modele = Path(dossier_modele)
        if not (dossier_modele / "seuils.json").exists():
            raise FileNotFoundError(
                f"Modèle introuvable dans {dossier_modele}. Téléchargez le dossier modeles/xlmr_claudette "
                "depuis Google Drive et placez-le dans projet_cgu/modeles/.")
        self.torch = torch
        self.appareil = "cuda" if torch.cuda.is_available() else "cpu"
        infos = json.loads((dossier_modele / "seuils.json").read_text(encoding="utf-8"))
        self.seuils = np.array(infos["seuils"])
        self.minuscules = bool(infos.get("minuscules_tunisie", False))
        self.longueur_max = int(infos.get("longueur_max", 128))
        self.tokeniseur = AutoTokenizer.from_pretrained(dossier_modele)
        self.modele = AutoModelForSequenceClassification.from_pretrained(dossier_modele).to(self.appareil).eval()
        self.nom = f"XLM-R fine-tuné sur CLAUDETTE (modèle de base {infos.get('modele_de_base', '?')})"
        self.infos = infos

    def probabilites(self, phrases, taille_lot=16):
        entree = [p.lower() for p in phrases] if self.minuscules else list(phrases)
        sorties = []
        with self.torch.no_grad():
            for i in range(0, len(entree), taille_lot):
                lot = self.tokeniseur(entree[i:i + taille_lot], truncation=True, max_length=self.longueur_max,
                                      padding=True, return_tensors="pt").to(self.appareil)
                sorties.append(self.torch.sigmoid(self.modele(**lot).logits).float().cpu().numpy())
        return np.vstack(sorties) if sorties else np.zeros((0, 8))

    def analyser_texte(self, texte, deja_nettoye=False):
        texte = texte if deja_nettoye else nettoyer_texte(texte or "")
        ok, message = verifier_entree(texte)
        if not ok:
            return {"ok": False, "message": message, "phrases": [], "texte_lu": texte, "images": []}
        phrases = [normaliser(p) for _, p in decouper_phrases(texte)]
        if not phrases:
            return {"ok": False, "message": "Aucune phrase complète n'a été trouvée.", "phrases": [],
                    "texte_lu": texte, "images": []}
        P = self.probabilites(phrases)
        resultat = []
        for phrase, p in zip(phrases, P):
            categories = sorted([(CATEGORIES[j], float(p[j])) for j in np.flatnonzero(p >= self.seuils)],
                                key=lambda x: -x[1])
            resultat.append({"phrase": phrase, "categories": categories})
        return {"ok": True, "message": message, "phrases": resultat, "texte_lu": texte, "images": []}

    def analyser_images(self, images):
        """Une ou plusieurs captures (ou photos) d'un même contrat, dans l'ordre de lecture."""
        texte, lignes, images_redressees = captures_vers_texte(images)
        r = self.analyser_texte(texte)
        signalees = [x["phrase"] for x in r["phrases"] if x["categories"]]
        r["texte_lu"] = texte
        r["images"] = [surligner(img, [L for L in lignes if L["capture"] == k], signalees)
                       for k, img in enumerate(images_redressees)]
        return r

    def analyser_pdf(self, chemin):
        pages, images, lignes = lire_pdf(chemin)
        texte = nettoyer_pages(pages)
        r = self.analyser_texte(texte, deja_nettoye=True)
        signalees = [x["phrase"] for x in r["phrases"] if x["categories"]]
        r["images"] = [surligner(img, [L for L in lignes if L["capture"] == k], signalees)
                       for k, img in enumerate(images)]
        return r
