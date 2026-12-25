"""
pretraitement.py — Nettoyage et découpage en phrases (repris de la phase 1, notebook 02/03).

Utilisé par la démo : le texte lu par l'OCR doit être découpé EXACTEMENT comme les
contrats du corpus, sinon le modèle verrait des « phrases » d'une autre forme qu'à
l'entraînement.

Choix (fiche de lancement, rubrique C) :
  appliqués     : normalisation NFC, suppression du bruit (lignes de navigateur, menus,
                  numéros de page), découpage en phrases avec protection des abréviations
                  et des numéros d'articles ;
  non appliqués : mots vides, racinisation, suppression de la ponctuation, correction
                  du texte (on analyse le contrat tel qu'il est publié).
"""
import re
import unicodedata

PUCES = r"[\-•●▪*–]"
FIN_PHRASE = re.compile(r"[\.\!\?;:»\)]$")
TITRE_ARTICLE = re.compile(
    r"^((?i:article|art\.)\s*[\w\.\-]+|[IVXLC]+\s*[\.\-–]\s|\d+(\.\d+)*\s*[\.\-–)]?\s+[A-ZÉÈÀÂÎÔÛ])")
ABREV = ["art.", "Art.", "p. ex.", "ex.", "etc.", "M.", "Mme.", "N°.", "n°.", "c.-à-d.", "cf.", "al.",
         "S.A.", "S.A.R.L.", "SARL.", "Tél.", "tél.", "min.", "max.", "e.g.", "i.e.", "Inc.", "Ltd."]


def ligne_parasite(s: str) -> bool:
    """Lignes ajoutées par le navigateur ou le site : date d'impression, lien, menus, formulaires."""
    if re.match(r"^\d{2}/\d{2}/\d{4},? \d{1,2}:\d{2}", s):
        return True
    if re.fullmatch(r"https?://\S+(\s+\d+/\d+)?", s) or "utm_source" in s:
        return True
    if re.fullmatch(r"(page\s*:?\s*)?\d+\s*(/|sur)\s*\d+", s, flags=re.I):
        return True
    if s.count("…") + s.count(".....") >= 3 or s.count("___") >= 2:
        return True
    if "©" in s or "™" in s or "(/)" in s:
        return True
    return bool(re.fullmatch(r"-\s*", s))


def nettoyer_texte(texte: str) -> str:
    texte = unicodedata.normalize("NFC", texte)
    texte = re.sub(r"\s*[\ue000-\uf8ff•●▪]\s*", "\n- ", texte)
    lignes = []
    for l in texte.split("\n"):
        s = l.strip()
        if not s or ligne_parasite(s) or re.fullmatch(r"(page\s*)?\d+(\s*/\s*\d+)?", s, flags=re.I):
            continue
        lignes.append(s)
    texte = "\n".join(lignes)
    texte = re.sub(r"(\w)-\n(\w)", r"\1\2", texte)          # mot coupé en fin de ligne
    texte = texte.replace("\u00a0", " ").replace("’", "'").replace("´", "'")
    return re.sub(r"[ \t]+", " ", texte)


def nettoyer_pages(pages):
    """Pour un document de plusieurs pages (PDF) : retire en plus les en-têtes et pieds de page
    répétés (ligne présente sur au moins la moitié des pages), comme pour le corpus (phase 1)."""
    lignes_par_page = [p.split("\n") for p in pages]
    if len(pages) >= 3:
        compte = {}
        for lp in lignes_par_page:
            for l in set(x.strip() for x in lp if x.strip()):
                compte[l] = compte.get(l, 0) + 1
        seuil = max(3, int(0.5 * len(pages)))
        repetees = {l for l, n in compte.items() if n >= seuil}
        lignes_par_page = [[l for l in lp if l.strip() not in repetees] for lp in lignes_par_page]
    return nettoyer_texte("\n".join("\n".join(lp) for lp in lignes_par_page))


def est_titre(ligne: str) -> bool:
    return bool(TITRE_ARTICLE.match(ligne)) and len(ligne.split()) <= 10 and not re.search(r"[\.;,]$", ligne)


def decouper_phrases(texte: str, min_mots=4):
    """Renvoie une liste de (article_courant, phrase)."""
    sortie, article, blocs, courant = [], "", [], []
    for ligne in texte.split("\n"):
        if est_titre(ligne):
            if courant:
                blocs.append((article, " ".join(courant)))
                courant = []
            article = ligne.strip()[:80]
            continue
        if re.match(rf"^({PUCES}|\d+(\.\d+)+\s*[\-–)]?)\s+", ligne) or (TITRE_ARTICLE.match(ligne) and not est_titre(ligne)):
            if courant:
                blocs.append((article, " ".join(courant)))
            courant = [re.sub(rf"^{PUCES}\s+", "", ligne)]
            continue
        courant.append(ligne)
    if courant:
        blocs.append((article, " ".join(courant)))
    for art, bloc in blocs:
        b = bloc
        for i, a in enumerate(ABREV):
            b = b.replace(a, a.replace(".", f"§{i}§"))
        b = re.sub(r"(\d)\.(\d)", r"\1§d§\2", b)
        for m in re.split(r"(?<=[\.\!\?;])\s+(?=[A-ZÉÈÀÂÎÔÛ«\"(])", b):
            m = m.replace("§d§", ".")
            for i, a in enumerate(ABREV):
                m = m.replace(a.replace(".", f"§{i}§"), a)
            m = m.strip()
            if len(m.split()) >= min_mots:
                sortie.append((art, m))
    return sortie


# ---------------------------------------------------------------------------
# Comportement hors périmètre (cahier des charges, exigence A)
# ---------------------------------------------------------------------------
MOTS_FR = {"le", "la", "les", "de", "des", "du", "et", "en", "un", "une", "à", "est", "pour", "par", "vous", "nous", "que", "qui", "dans", "sur", "ne", "pas"}
MOTS_EN = {"the", "of", "and", "to", "a", "in", "is", "you", "we", "for", "or", "by", "be", "this", "that", "not", "any", "with", "our", "your"}
MOTS_CONTRAT = {"conditions", "utilisation", "service", "services", "compte", "contrat", "client", "utilisateur",
                "responsabilité", "données", "abonnement", "société", "accepter", "accepte", "résiliation", "article",
                "terms", "agreement", "service", "account", "user", "liability", "use", "privacy", "agree", "policy"}


def verifier_entree(texte: str):
    """Renvoie (ok, message). Refuse proprement ce que le système n'est pas fait pour traiter."""
    mots = re.findall(r"[a-zàâäéèêëîïôöûùüç']+", (texte or "").lower())
    if len(mots) < 4:
        return False, "Aucun texte lisible (ou moins de 4 mots) : envoyez une capture plus nette des conditions d'utilisation."
    part_fr = sum(m in MOTS_FR for m in mots) / len(mots)
    part_en = sum(m in MOTS_EN for m in mots) / len(mots)
    if max(part_fr, part_en) < 0.08:
        return False, "La langue ne semble être ni le français ni l'anglais : l'outil ne traite que ces deux langues."
    if sum(m in MOTS_CONTRAT for m in mots) < 2:
        return False, "Ce texte ne ressemble pas à des conditions d'utilisation : aucune clause n'est analysée."
    return True, "langue : " + ("français" if part_fr >= part_en else "anglais")
