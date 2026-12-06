# Application Streamlit – TP Classification
# Binôme : Cherif Gorgui KITAL et Mouslimatou MBENGUE
#
# Idée : l'utilisateur décrit sa situation (ce qui compte le plus pour lui),
# et le programme choisit lui-même le modèle et le seuil les plus adaptés.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score)

st.set_page_config(page_title="Classification – choix automatique du modèle",
                   page_icon="🩺", layout="wide")

# Palette unique pour toute l'application
TEAL, TEAL_CLAIR, ROUGE, GRIS, ENCRE = "#0F766E", "#99D5CF", "#C2410C", "#94A3B8", "#0F172A"
plt.rcParams.update({
    "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "text.color": ENCRE,
    "xtick.color": ENCRE, "ytick.color": ENCRE, "axes.grid": True,
    "grid.color": "#E2E8F0", "grid.linewidth": 0.8, "font.size": 10,
    "figure.facecolor": "none", "axes.facecolor": "none",
})

st.markdown(f"""
<style>
  #MainMenu, footer {{visibility: hidden;}}
  .block-container {{padding-top: 1.6rem; max-width: 1200px;}}
  .hero {{background: linear-gradient(120deg, {TEAL} 0%, #115E59 100%); color: white;
          padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}}
  .hero h1 {{color: white; font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0;}}
  .hero p {{color: #D5F0EC; margin: 0; font-size: 1rem;}}
  [data-testid="stMetric"] {{background: white; border: 1px solid #E2E8F0; border-radius: 12px;
          padding: .9rem 1.1rem; box-shadow: 0 1px 2px rgba(15,23,42,.05);}}
  [data-testid="stMetricLabel"] {{color: #475569;}}
  [data-testid="stMetricValue"] {{color: {TEAL};}}
  .carte {{background: white; border: 1px solid #E2E8F0; border-left: 5px solid {TEAL};
          border-radius: 12px; padding: 1rem 1.2rem; margin: .4rem 0;}}
  .carte.alerte {{border-left-color: {ROUGE};}}
  .carte b {{color: {TEAL};}} .carte.alerte b {{color: {ROUGE};}}
  .stTabs [data-baseweb="tab-list"] {{gap: .4rem;}}
  .stTabs [data-baseweb="tab"] {{background: white; border-radius: 10px 10px 0 0; padding: .5rem 1rem;}}
  section[data-testid="stSidebar"] {{border-right: 1px solid #E2E8F0;}}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 1. Les situations possibles et la métrique qui correspond
# ------------------------------------------------------------------
SITUATIONS = {
    "Dépistage : ne rater aucun cas positif": {
        "metrique": "recall",
        "explication": "Rater un cas positif est l'erreur la plus grave (ex. un cancer non détecté). "
                       "On privilégie le **rappel** : retrouver le plus de cas positifs possible.",
    },
    "Éviter les fausses alertes": {
        "metrique": "precision",
        "explication": "Se tromper en annonçant une classe coûte cher (ex. une alerte inutile). "
                       "On privilégie la **précision** : quand le modèle annonce une classe, il doit avoir raison.",
    },
    "Équilibre entre les deux erreurs": {
        "metrique": "f1",
        "explication": "Toutes les erreurs ont à peu près le même coût. "
                       "On privilégie le **F1**, qui combine précision et rappel.",
    },
}

NOMS_METRIQUES = {"recall": "Rappel", "precision": "Précision", "f1": "F1"}


def creer_modeles(k):
    """Les 4 modèles du TP. k-NN et logistique ont besoin de standardisation."""
    return {
        f"k-NN (k={k})": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Arbre (prof. 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=100, random_state=0),
    }


# ------------------------------------------------------------------
# 2. Chargement des données
# ------------------------------------------------------------------
@st.cache_data
def charger(nom):
    if nom == "Cancer du sein (binaire)":
        bc = load_breast_cancer(as_frame=True)
        return bc.data, 1 - bc.target, ["bénigne", "maligne"]   # 1 = maligne
    wine = load_wine(as_frame=True)
    return wine.data, wine.target, list(wine.target_names)


st.sidebar.title("Paramètres")
source = st.sidebar.radio("Jeu de données",
                          ["Cancer du sein (binaire)", "Vins (3 classes)", "Mon fichier CSV"])

if source == "Mon fichier CSV":
    fichier = st.sidebar.file_uploader("Fichier CSV", type="csv")
    if fichier is None:
        st.info("Chargez un fichier CSV dans le menu de gauche pour commencer.")
        st.stop()
    brut = pd.read_csv(fichier)
    cible = st.sidebar.selectbox("Colonne à prédire", brut.columns, index=len(brut.columns) - 1)
    brut = brut.dropna()
    X = brut.drop(columns=cible).select_dtypes("number")   # on garde les colonnes numériques
    y_texte = brut[cible].astype(str)
    classes = sorted(y_texte.unique())
    y = y_texte.map({c: i for i, c in enumerate(classes)})
    if X.shape[1] == 0 or len(classes) < 2:
        st.error("Il faut au moins une colonne numérique et au moins deux classes.")
        st.stop()
else:
    X, y, classes = charger(source)

binaire = len(classes) == 2

situation = st.sidebar.selectbox("Quelle est votre situation ?", list(SITUATIONS))
mode = st.sidebar.radio("Choix du modèle", ["Automatique (recommandé)", "Manuel"])
choix_manuel = None
if mode == "Manuel":
    choix_manuel = st.sidebar.selectbox("Modèle", ["k-NN", "Régression logistique",
                                                   "Arbre (prof. 3)", "Forêt aléatoire"])
if binaire:
    classe_pos = st.sidebar.selectbox("Classe positive (celle à détecter)", classes,
                                      index=1)
    pos = classes.index(classe_pos)
    y = (y == pos).astype(int)
    classes_aff = [f"non {classe_pos}", classe_pos]
else:
    classes_aff = classes

st.sidebar.markdown("---")
st.sidebar.caption("TP Classification – Master 2 Génie logiciel, UASZ\n\n"
                   "Cherif Gorgui KITAL · Mouslimatou MBENGUE")

# ------------------------------------------------------------------
# 3. En-tête et onglets
# ------------------------------------------------------------------
st.markdown(f"""
<div class="hero"><h1>🩺 Classification : le programme choisit la méthode</h1>
<p>{SITUATIONS[situation]["explication"].replace("**", "")}</p></div>
""", unsafe_allow_html=True)

if not binaire:
    st.caption("Il y a plus de deux classes : la métrique est calculée pour chaque classe, "
               "puis on fait la moyenne (version « macro »). Le réglage du seuil ne s'applique pas.")

c1, c2, c3 = st.columns(3)
c1.metric("Individus", X.shape[0])
c2.metric("Variables", X.shape[1])
c3.metric("Classes", len(classes))

noms_onglets = ["📊 Données", "🏆 Modèle"] + (["🎚️ Seuil"] if binaire else []) + ["✅ Résultats", "🔍 Tester"]
onglets = st.tabs(noms_onglets)
t_don, t_mod = onglets[0], onglets[1]
t_seuil = onglets[2] if binaire else None
t_res, t_test = onglets[-2], onglets[-1]

with t_don:
    g1, g2 = st.columns([3, 2])
    g1.dataframe(X.head(20))
    rep = pd.Series(y).map(dict(enumerate(classes_aff))).value_counts()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(rep.index, rep.values, color=[TEAL, TEAL_CLAIR, GRIS, ROUGE][:len(rep)])
    ax.set_title("Répartition des classes", loc="left", fontweight="bold")
    ax.grid(axis="x", visible=False)
    g2.pyplot(fig); plt.close(fig)

# Découpage 70/30 stratifié, comme dans le TP
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Pour 3 classes ou plus, on utilise la version "macro" de la métrique
metrique = SITUATIONS[situation]["metrique"]
scoring = metrique if binaire else f"{metrique}_macro"
moyenne = "binary" if binaire else "macro"


# ------------------------------------------------------------------
# 4. Choix automatique : validation croisée sur l'entraînement
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def choisir(X_tr, y_tr, scoring):
    # a) on règle k pour k-NN
    scores_k = {}
    for k in [3, 5, 9, 15]:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        scores_k[k] = cross_val_score(m, X_tr, y_tr, cv=5, scoring=scoring).mean()
    meilleur_k = max(scores_k, key=scores_k.get)

    # b) on compare les 4 modèles avec la métrique de la situation
    scores = {}
    for nom, m in creer_modeles(meilleur_k).items():
        scores[nom] = cross_val_score(m, X_tr, y_tr, cv=5, scoring=scoring).mean()
    return meilleur_k, scores_k, scores


with st.spinner("Le programme compare les modèles..."):
    meilleur_k, scores_k, scores_cv = choisir(X_tr, y_tr, scoring)

modeles = creer_modeles(meilleur_k)
if mode == "Manuel":
    nom_choisi = next(n for n in modeles if n.startswith(choix_manuel))
else:
    nom_choisi = max(scores_cv, key=scores_cv.get)

with t_mod:
    tableau = pd.Series(scores_cv, name=f"{NOMS_METRIQUES[metrique]} – validation croisée").sort_values()
    col_a, col_b = st.columns([3, 2])
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.barh(tableau.index, tableau.values,
            color=[TEAL if n == nom_choisi else TEAL_CLAIR for n in tableau.index])
    for i_, v in enumerate(tableau.values):
        ax.text(v + 0.003, i_, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(max(0, tableau.min() - 0.1), min(1.0, tableau.max() + 0.06))
    ax.set_title(f"{NOMS_METRIQUES[metrique]} moyen (5 plis)", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    col_a.pyplot(fig); plt.close(fig)
    col_b.markdown(f"""<div class="carte">Modèle {'choisi' if mode == 'Manuel' else 'retenu'}<br>
<b style="font-size:1.4rem">{nom_choisi}</b></div>""", unsafe_allow_html=True)
    col_b.caption(f"Comparaison faite sur l'entraînement seulement (5 plis), avec la métrique "
                  f"« {NOMS_METRIQUES[metrique]} ». Pour k-NN, le meilleur k trouvé est {meilleur_k}.")

# ------------------------------------------------------------------
# 5. Seuil de décision (cas binaire seulement)
# ------------------------------------------------------------------
modele = modeles[nom_choisi]
modele.fit(X_tr, y_tr)
seuil = 0.5

if binaire:
  with t_seuil:
      # Probabilités "hors pli" sur l'entraînement : on règle le seuil sans toucher au test
      proba_cv = cross_val_predict(modeles[nom_choisi], X_tr, y_tr, cv=5,
                                   method="predict_proba")[:, 1]

      if metrique == "recall":
          prec_min = st.slider("Précision minimale acceptée", 0.5, 1.0, 0.90, 0.05,
                               help="On baisse le seuil tant que la précision reste au-dessus de cette valeur.")
          candidats = [s for s in np.arange(0.05, 0.51, 0.05)
                       if precision_score(y_tr, (proba_cv >= s).astype(int), zero_division=0) >= prec_min]
          seuil_auto = round(min(candidats), 2) if candidats else 0.5
      elif metrique == "precision":
          rap_min = st.slider("Rappel minimal accepté", 0.5, 1.0, 0.80, 0.05,
                              help="On monte le seuil tant que le rappel reste au-dessus de cette valeur.")
          candidats = [s for s in np.arange(0.5, 0.96, 0.05)
                       if recall_score(y_tr, (proba_cv >= s).astype(int)) >= rap_min]
          seuil_auto = round(max(candidats), 2) if candidats else 0.5
      else:
          f1s = {round(s, 2): f1_score(y_tr, (proba_cv >= s).astype(int))
                 for s in np.arange(0.1, 0.91, 0.05)}
          seuil_auto = max(f1s, key=f1s.get)

      seuil = st.slider("Seuil utilisé (proposé automatiquement, modifiable)",
                        0.05, 0.95, float(seuil_auto), 0.05)
      # courbes précision / rappel selon le seuil (entraînement, hors pli)
      grille = np.arange(0.05, 0.96, 0.025)
      fig, ax = plt.subplots(figsize=(6, 3))
      ax.plot(grille, [precision_score(y_tr, (proba_cv >= t).astype(int), zero_division=0) for t in grille],
              color=TEAL, lw=2, label="Précision")
      ax.plot(grille, [recall_score(y_tr, (proba_cv >= t).astype(int)) for t in grille],
              color=ROUGE, lw=2, label="Rappel")
      ax.axvline(seuil, color=ENCRE, ls="--", lw=1)
      ax.set_xlabel("Seuil"); ax.legend(frameon=False, loc="lower center", ncol=2)
      ax.set_title("Effet du seuil (entraînement, validation croisée)", loc="left", fontweight="bold")
      st.pyplot(fig); plt.close(fig)
      st.caption(f"Seuil proposé par le programme : **{seuil_auto}**. "
                 "On prédit la classe positive si la probabilité dépasse ce seuil.")

# ------------------------------------------------------------------
# 6. Évaluation finale sur le test
# ------------------------------------------------------------------
if binaire:
    proba_te = modele.predict_proba(X_te)[:, 1]
    p = (proba_te >= seuil).astype(int)
else:
    p = modele.predict(X_te)

with t_res:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Exactitude", f"{accuracy_score(y_te, p):.3f}")
    m2.metric("Précision", f"{precision_score(y_te, p, average=moyenne, zero_division=0):.3f}")
    m3.metric("Rappel", f"{recall_score(y_te, p, average=moyenne):.3f}")
    m4.metric("F1", f"{f1_score(y_te, p, average=moyenne):.3f}")

    col_g, col_d = st.columns(2)
    cm = confusion_matrix(y_te, p)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="BuGn")
    ax.set_xticks(range(len(classes_aff)), classes_aff); ax.set_yticks(range(len(classes_aff)), classes_aff)
    ax.grid(False)
    for (i_, j_), v in np.ndenumerate(cm):
        ax.text(j_, i_, v, ha="center", va="center", fontsize=14, fontweight="bold",
                color="white" if v > cm.max() / 2 else ENCRE)
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Vraie classe")
    ax.set_title("Matrice de confusion", loc="left", fontweight="bold")
    col_g.pyplot(fig); plt.close(fig)

    if binaire:
        fpr, tpr, _ = roc_curve(y_te, proba_te)
        vn, fp, fn, vp = cm.ravel()
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot(fpr, tpr, color=TEAL, lw=2, label=f"AUC = {roc_auc_score(y_te, proba_te):.3f}")
        ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
        ax.scatter([fp / (fp + vn)], [vp / (vp + fn)], color=ROUGE, zorder=3, label="Seuil utilisé")
        ax.set_xlabel("Taux de fausses alertes"); ax.set_ylabel("Rappel")
        ax.set_title("Courbe ROC (test)", loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="lower right")
        col_d.pyplot(fig); plt.close(fig)
        st.markdown(f"""<div class="carte">Sur <b>{len(y_te)}</b> individus de test, dont <b>{vp + fn}</b>
de la classe « {classes_aff[1]} » : bien détectés <b>{vp}</b>.</div>
<div class="carte alerte">Cas positifs ratés (faux négatifs) : <b>{fn}</b> · Fausses alertes (faux positifs) : <b>{fp}</b></div>""",
                    unsafe_allow_html=True)
    else:
        col_d.markdown(f"""<div class="carte"><b>{(p != y_te).sum()}</b> erreurs sur
<b>{len(y_te)}</b> individus de test.</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 7. Tester une prédiction
# ------------------------------------------------------------------
with t_test:
    i = st.number_input("Numéro d'un individu du jeu de test", 0, len(X_te) - 1, 0)
    individu = X_te.iloc[[i]]
    vraie = classes_aff[y_te.iloc[i]]
    if binaire:
        pr = modele.predict_proba(individu)[0, 1]
        predite = classes_aff[int(pr >= seuil)]
        st.progress(float(pr), text=f"Probabilité d'être « {classes_aff[1]} » : {pr:.1%} (seuil {seuil})")
    else:
        predite = classes_aff[modele.predict(individu)[0]]
    ok = predite == vraie
    st.markdown(f"""<div class="carte {'' if ok else 'alerte'}">Prédiction : <b>{predite}</b> · Vraie classe :
<b>{vraie}</b> {'✅' if ok else '❌'}</div>""", unsafe_allow_html=True)
    with st.expander("Voir les mesures de cet individu"):
        st.dataframe(individu.T.rename(columns={individu.index[0]: "valeur"}))
