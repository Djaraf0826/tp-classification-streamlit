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
                             confusion_matrix, ConfusionMatrixDisplay)

st.set_page_config(page_title="Classification – choix automatique du modèle", layout="wide")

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
# 3. Présentation des données
# ------------------------------------------------------------------
st.title("Classification : le programme choisit la méthode")
st.write(SITUATIONS[situation]["explication"])
if not binaire:
    st.caption("Il y a plus de deux classes : la métrique est calculée pour chaque classe, "
               "puis on fait la moyenne (version « macro »). Le réglage du seuil ne s'applique pas.")

c1, c2, c3 = st.columns(3)
c1.metric("Individus", X.shape[0])
c2.metric("Variables", X.shape[1])
c3.metric("Classes", len(classes))

with st.expander("Voir les données"):
    st.dataframe(X.head(20))
    st.write("Répartition des classes :")
    st.bar_chart(pd.Series(y).map(dict(enumerate(classes_aff))).value_counts())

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

st.header("1. Quel modèle pour cette situation ?")
tableau = (pd.Series(scores_cv, name=f"{NOMS_METRIQUES[metrique]} – moyenne en validation croisée")
           .sort_values(ascending=False).to_frame())
col_a, col_b = st.columns([3, 2])
col_a.dataframe(tableau.style.format("{:.3f}").highlight_max(color="#c8e6c9"))
col_b.success(f"**Modèle {'choisi' if mode == 'Manuel' else 'retenu'} : {nom_choisi}**")
col_b.caption(f"Comparaison faite sur l'entraînement seulement (5 plis), avec la métrique "
              f"« {NOMS_METRIQUES[metrique]} ». Pour k-NN, le meilleur k trouvé est {meilleur_k}.")

# ------------------------------------------------------------------
# 5. Seuil de décision (cas binaire seulement)
# ------------------------------------------------------------------
modele = modeles[nom_choisi]
modele.fit(X_tr, y_tr)
seuil = 0.5

if binaire:
    st.header("2. Seuil de décision")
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
    st.caption(f"Seuil proposé par le programme : **{seuil_auto}**. "
               "On prédit la classe positive si la probabilité dépasse ce seuil.")

# ------------------------------------------------------------------
# 6. Évaluation finale sur le test
# ------------------------------------------------------------------
st.header("3. Résultat sur le jeu de test" if binaire else "2. Résultat sur le jeu de test")
if binaire:
    p = (modele.predict_proba(X_te)[:, 1] >= seuil).astype(int)
else:
    p = modele.predict(X_te)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Exactitude", f"{accuracy_score(y_te, p):.3f}")
m2.metric("Précision", f"{precision_score(y_te, p, average=moyenne, zero_division=0):.3f}")
m3.metric("Rappel", f"{recall_score(y_te, p, average=moyenne):.3f}")
m4.metric("F1", f"{f1_score(y_te, p, average=moyenne):.3f}")

col_g, col_d = st.columns([2, 3])
fig, ax = plt.subplots(figsize=(4, 3.5))
ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=classes_aff).plot(
    ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("Classe prédite"); ax.set_ylabel("Vraie classe")
col_g.pyplot(fig)

if binaire:
    vn, fp, fn, vp = confusion_matrix(y_te, p).ravel()
    col_d.markdown(f"""
Sur **{len(y_te)}** individus de test, dont **{vp + fn}** de la classe « {classes_aff[1]} » :

- Cas positifs ratés (faux négatifs) : **{fn}**
- Fausses alertes (faux positifs) : **{fp}**
- Cas positifs bien détectés : **{vp}**
""")
else:
    col_d.markdown(f"**{(p != y_te).sum()}** erreurs sur **{len(y_te)}** individus de test.")

# ------------------------------------------------------------------
# 7. Tester une prédiction
# ------------------------------------------------------------------
st.header("4. Tester le modèle sur un individu" if binaire else "3. Tester le modèle sur un individu")
i = st.number_input("Numéro d'un individu du jeu de test", 0, len(X_te) - 1, 0)
individu = X_te.iloc[[i]]
vraie = classes_aff[y_te.iloc[i]]
if binaire:
    pr = modele.predict_proba(individu)[0, 1]
    predite = classes_aff[int(pr >= seuil)]
    st.write(f"Probabilité d'être « {classes_aff[1]} » : **{pr:.1%}** (seuil {seuil})")
else:
    predite = classes_aff[modele.predict(individu)[0]]
st.write(f"Prédiction : **{predite}** · Vraie classe : **{vraie}** "
         f"{'✅' if predite == vraie else '❌'}")
with st.expander("Voir les mesures de cet individu"):
    st.dataframe(individu.T.rename(columns={individu.index[0]: "valeur"}))
