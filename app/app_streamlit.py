"""
app_streamlit.py — Interface web du Lecteur intelligent de CGU.

Lancement (dans le terminal de VS Code, depuis le dossier projet_cgu) :
    streamlit run app/app_streamlit.py
Le navigateur s'ouvre sur http://localhost:8501

Palette : prune #6D2C5F, mauve #C57AA9, rose poudré #F8D7E3 (encre #3A1832, papier #FFF8FA, filet or rose #C9A27E).
"""
import html
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from analyseur import (CATEGORIES, DOSSIER_MODELE_DEFAUT, EXPLICATIONS, NOMS_AFFICHES, Analyseur,
                       configurer_ocr)

PRUNE, MAUVE, ROSE, ENCRE, PAPIER, OR = "#6D2C5F", "#C57AA9", "#F8D7E3", "#3A1832", "#FFF8FA", "#C9A27E"

st.set_page_config(page_title="Lecteur intelligent de CGU", layout="wide")

# --- Style ----------------------------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&display=swap');
.stApp {{ background: {PAPIER}; color: {ENCRE}; }}
h1, h2, h3, .serif {{ font-family: 'Cormorant Garamond', Georgia, serif !important; color: {PRUNE}; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {ROSE} 0%, #FBEAF1 100%); }}
[data-testid="stSidebar"] h2 {{ font-size: 1.8rem !important; margin-bottom: 0; color: {PRUNE} !important; }}

.bandeau {{ background: linear-gradient(115deg, {PRUNE} 0%, #8E4479 45%, {MAUVE} 75%, {ROSE} 100%);
            border-radius: 28px; padding: 2.2rem 2.6rem 2rem; margin-bottom: 1.6rem;
            border: 1px solid {OR}; }}
.bandeau h1 {{ color: #FFFFFF !important; font-size: 3.4rem !important; letter-spacing: .01em; line-height: 1.05; margin: 0; font-weight: 600; }}
.bandeau p {{ color: #FBEAF1; font-size: 1.05rem; max-width: 46rem; margin: .7rem 0 0; }}

.verdict {{ font-family: 'Cormorant Garamond', Georgia, serif; font-size: 2rem; color: {PRUNE};
            line-height: 1.15; margin: .2rem 0 .3rem; }}
.sous-verdict {{ color: #7A5570; margin-bottom: 1rem; }}
.pastilles {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: .4rem 0 1.2rem; }}
.pastille {{ background: {ROSE}; color: {PRUNE}; border: 1px solid {MAUVE}; border-radius: 999px;
             padding: .15rem .7rem; font-size: .85rem; }}

.categorie {{ font-family: 'Cormorant Garamond', Georgia, serif; font-size: 1.45rem; color: {PRUNE};
              border-bottom: 1px solid {OR}; padding-bottom: .15rem; margin: 1.2rem 0 .2rem; }}
.explication {{ color: #7A5570; font-size: .92rem; margin-bottom: .5rem; }}
.extrait {{ border-left: 3px solid {MAUVE}; background: #FFFFFF; padding: .65rem 1rem; margin: .45rem 0;
            border-radius: 0 14px 14px 0; line-height: 1.55; }}
.jauge {{ height: 4px; background: {ROSE}; border-radius: 4px; margin-top: .45rem; }}
.jauge span {{ display: block; height: 4px; border-radius: 4px;
               background: linear-gradient(90deg, {MAUVE}, {PRUNE}); }}
.confiance {{ font-size: .8rem; color: #8E6A84; }}
.refus {{ background: #FFFFFF; border-left: 3px solid {PRUNE}; padding: 1rem 1.2rem; border-radius: 0 14px 14px 0; }}
.mention {{ font-size: .82rem; color: #8E6A84; margin-top: 1.4rem; }}

.stButton > button {{ border-radius: 999px; padding: .45rem 1.4rem; }}
.stButton > button[kind="primary"] {{ background: {PRUNE}; border-color: {PRUNE}; }}
.stButton > button[kind="primary"]:hover {{ background: #84396F; border-color: #84396F; }}
.stTabs [aria-selected="true"] {{ color: {PRUNE}; }}
</style>
""", unsafe_allow_html=True)

MESSAGE_OCR = ("Aucun OCR installé : impossible de lire le texte des images. Dans le terminal, tapez "
               "« pip install easyocr », puis relancez l'application. En attendant, l'onglet Texte fonctionne.")

# --- État de la session : résultat affiché et clé des zones de dépôt ------------------
if "resultat" not in st.session_state:
    st.session_state.resultat = None
if "cle" not in st.session_state:
    st.session_state.cle = 0


def nouvelle_analyse():
    """Efface le résultat et vide les zones de dépôt (une nouvelle clé recrée les widgets vides)."""
    st.session_state.resultat = None
    st.session_state.cle += 1


@st.cache_resource(show_spinner="Chargement du modèle (environ 30 secondes la première fois)...")
def charger_analyseur(dossier):
    return Analyseur(dossier)


@st.cache_resource(show_spinner="Préparation de l'OCR (la toute première fois : téléchargement d'environ 100 Mo)...")
def moteur_ocr():
    moteur = configurer_ocr()
    if moteur == "easyocr":
        import ocr
        ocr.precharger_easyocr()
    return moteur


# --- Chargement du modèle (au niveau du module, pour qu'il soit visible partout) -------
def obtenir_analyseur():
    """Renvoie le modèle (mis en cache) ; affiche l'erreur et arrête la page s'il est introuvable."""
    try:
        return charger_analyseur(st.session_state.get('dossier', str(DOSSIER_MODELE_DEFAUT)))
    except Exception as erreur:
        st.error(str(erreur))
        st.stop()



# --- Barre latérale ----------------------------------------------------------------
with st.sidebar:
    st.markdown("<h2>Lecteur de CGU</h2>", unsafe_allow_html=True)
    st.button("Nouvelle analyse", on_click=nouvelle_analyse, width="stretch", key="nouvelle_laterale")
    moteur = moteur_ocr()
    ocr_ok = moteur is not None
    obtenir_analyseur()  # charge le modèle dès l'ouverture (arrête la page s'il est introuvable)
    if not ocr_ok:
        st.warning(MESSAGE_OCR)
    st.markdown("<div class='categorie' style='font-size:1.25rem'>Ce que l'outil repère</div>", unsafe_allow_html=True)
    for c in CATEGORIES:
        st.markdown(f"**{NOMS_AFFICHES[c]}**  \n<span style='color:#7A5570;font-size:.88rem'>{EXPLICATIONS[c]}</span>",
                    unsafe_allow_html=True)


# --- Bandeau -------------------------------------------------------------------------
st.markdown("""
<div class="bandeau">
  <h1>Lecteur intelligent de CGU</h1>
  <p>Avant d'accepter les conditions d'utilisation d'une application, déposez-en des captures d'écran :
  l'outil vous montre les clauses qui jouent contre vous, et pourquoi.</p>
</div>
""", unsafe_allow_html=True)


# --- Affichage du résultat -----------------------------------------------------------
def afficher(resultat):
    if not resultat["ok"]:
        st.markdown(f"<div class='refus'>{html.escape(resultat['message'])}</div>", unsafe_allow_html=True)
        return
    phrases = resultat["phrases"]
    signalees = [x for x in phrases if x["categories"]]
    trouvees = [c for c in CATEGORIES if any(c == cat for x in signalees for cat, _ in x["categories"])]

    if signalees:
        pluriel = "s" if len(signalees) > 1 else ""
        st.markdown(f"<div class='verdict'>{len(signalees)} clause{pluriel} à lire avant d'accepter</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='sous-verdict'>sur {len(phrases)} phrases analysées · {resultat['message']}</div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='pastilles'>" + "".join(
            f"<span class='pastille'>{NOMS_AFFICHES[c]}</span>" for c in trouvees) + "</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='verdict'>Aucune clause défavorable repérée</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sous-verdict'>sur {len(phrases)} phrases analysées · {resultat['message']}</div>",
                    unsafe_allow_html=True)

    colonnes = st.columns([1.15, 1]) if resultat.get("images") else [st.container()]
    with colonnes[0]:
        for categorie in trouvees:
            liste = sorted([(s, x["phrase"]) for x in signalees for cat, s in x["categories"] if cat == categorie],
                           reverse=True)
            st.markdown(f"<div class='categorie'>{NOMS_AFFICHES[categorie]}</div>"
                        f"<div class='explication'>{EXPLICATIONS[categorie]}</div>", unsafe_allow_html=True)
            for score, phrase in liste:
                st.markdown(f"<div class='extrait'>{html.escape(phrase)}"
                            f"<div class='jauge'><span style='width:{score:.0%}'></span></div>"
                            f"<span class='confiance'>confiance du modèle : {score:.0%}</span></div>",
                            unsafe_allow_html=True)
    if resultat.get("images"):
        with colonnes[1]:
            st.markdown("<div class='categorie'>Sur vos captures</div>", unsafe_allow_html=True)
            for k, image in enumerate(resultat["images"]):
                st.image(image, caption=f"Image {k + 1} : les clauses repérées sont encadrées", width="stretch")

    with st.expander("Toutes les phrases"):
        st.dataframe(pd.DataFrame([{
            "Phrase": x["phrase"],
            "Catégories": ", ".join(f"{NOMS_AFFICHES[c]} ({s:.0%})" for c, s in x["categories"]) or "-"}
            for x in phrases]), width="stretch", hide_index=True)
    with st.expander("Texte lu"):
        st.text(resultat.get("texte_lu", ""))
    st.markdown("<div class='mention'>L'outil signale des clauses potentiellement défavorables. "
                "Ce n'est pas un avis juridique.</div>", unsafe_allow_html=True)


# --- Zone de dépôt -------------------------------------------------------------------
cle = st.session_state.cle
onglet_captures, onglet_document, onglet_texte = st.tabs(["Captures d'écran", "Document (PDF ou photo)", "Texte"])

with onglet_captures:
    fichiers = st.file_uploader("Captures d'écran", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                                key=f"captures_{cle}", label_visibility="collapsed")
    photo = st.camera_input("Photo") if st.toggle("Prendre une photo avec la caméra", key=f"camera_{cle}") else None
    if st.button("Analyser les captures", type="primary", key=f"b1_{cle}"):
        images = [Image.open(f) for f in (fichiers or [])] + ([Image.open(photo)] if photo else [])
        if not ocr_ok:
            st.error(MESSAGE_OCR)
        elif not images:
            st.warning("Ajoutez au moins une capture d'écran.")
        else:
            with st.spinner("Lecture des captures et analyse des clauses..."):
                st.session_state.resultat = obtenir_analyseur().analyser_images(images)

with onglet_document:
    st.write("Un PDF exporté d'un site (le texte est lu directement), un PDF scanné ou la photo d'un contrat papier.")
    document = st.file_uploader("PDF ou photo", type=["pdf", "png", "jpg", "jpeg"], key=f"document_{cle}",
                                label_visibility="collapsed")
    if st.button("Analyser le document", type="primary", key=f"b2_{cle}"):
        if document is None:
            st.warning("Ajoutez un document.")
        elif not ocr_ok and not document.name.lower().endswith(".pdf"):
            st.error(MESSAGE_OCR)
        else:
            with st.spinner("Lecture du document et analyse des clauses..."):
                if document.name.lower().endswith(".pdf"):
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                        f.write(document.getvalue())
                    st.session_state.resultat = obtenir_analyseur().analyser_pdf(f.name)
                    Path(f.name).unlink(missing_ok=True)
                else:
                    st.session_state.resultat = obtenir_analyseur().analyser_images([Image.open(document)])

with onglet_texte:
    texte = st.text_area("Extrait de CGU", height=200, key=f"texte_{cle}", label_visibility="collapsed",
                         placeholder="Collez ici quelques phrases des conditions d'utilisation...")
    if st.button("Analyser le texte", type="primary", key=f"b3_{cle}"):
        with st.spinner("Analyse des clauses..."):
            st.session_state.resultat = obtenir_analyseur().analyser_texte(texte)

# --- Résultat ------------------------------------------------------------------------
if st.session_state.resultat is not None:
    st.divider()
    haut_gauche, haut_droite = st.columns([3, 1])
    with haut_droite:
        st.button("Nouvelle analyse", on_click=nouvelle_analyse, width="stretch", key="nouvelle_resultat")
    afficher(st.session_state.resultat)