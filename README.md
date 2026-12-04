# TP Classification – Application Streamlit

Binôme : Cherif Gorgui KITAL et Mouslimatou MBENGUE
Master 2 Génie logiciel – UASZ

## Principe

L'utilisateur choisit un jeu de données et décrit sa situation :

| Situation | Métrique utilisée | Réglage du seuil |
|---|---|---|
| Dépistage : ne rater aucun cas positif | Rappel | Seuil abaissé tant que la précision reste au-dessus d'un minimum |
| Éviter les fausses alertes | Précision | Seuil relevé tant que le rappel reste au-dessus d'un minimum |
| Équilibre entre les deux erreurs | F1 | Seuil qui maximise le F1 |

Le programme compare alors k-NN (k réglé automatiquement), régression logistique, arbre et forêt par validation croisée sur l'entraînement, avec la métrique de la situation. Il retient le meilleur modèle, propose un seuil (cas binaire), puis évalue le résultat sur le jeu de test. Un mode manuel permet aussi d'imposer un modèle.

Jeux disponibles : cancer du sein (binaire), vins (3 classes), ou un fichier CSV personnel.

## Lancer en local

```
pip install -r requirements.txt
streamlit run app.py
```

## Déployer sur Streamlit Community Cloud

1. Créer un dépôt GitHub public et y mettre `app.py`, `requirements.txt` et ce `README.md`.
2. Aller sur https://share.streamlit.io et se connecter avec le compte GitHub.
3. Cliquer sur **Create app**, choisir le dépôt, la branche `main` et le fichier `app.py`.
4. Cliquer sur **Deploy**. Après quelques minutes, l'application a une adresse publique en `.streamlit.app` à donner au professeur.
