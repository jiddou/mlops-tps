# TP 3 à 7 • MLOps — Université de Nouakchott

**Mohamed Abderrahim Jiddou** · Matricule **C22869**

Classification pédagogique Breast Cancer Wisconsin. Usage médical exclu.
Les 569 observations proviennent de load_breast_cancer dans scikit-learn 1.6.1.
Les 30 mesures suivent l'ordre de feature_names. La classe 0 désigne une tumeur maligne et 1 une tumeur bénigne.
Le découpage stratifié (graine 42) réserve 114 exemples au test. Le pipeline ajuste la standardisation sur les seules données d’apprentissage.

## Reproduire sous macOS ou Linux
Depuis la racine avec Python 3.11 et Docker Compose v2, exécuter dans cet ordre :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# TP 3
pytest -v test_model.py
# TP 4
PROMOTE=1 python train.py
mlflow ui --backend-store-uri sqlite:///registry.db --port 5000
```

Dans http://localhost:5000 consulter les métriques et les versions de BreastCancerClassifier. Arrêter avec Ctrl+C. Relancer python train.py sans PROMOTE pour créer un nouveau candidate en conservant le champion précédent. Les deux scores doivent atteindre 0,90. Le F1 utilise la classe bénigne comme positive. Pour revenir en arrière, réaffecter champion à une version validée dans MLflow, exporter cette version avec mlflow.sklearn.load_model et joblib.dump vers model.joblib puis reconstruire le service.

## TP 5 — Inférence
Dans le même environnement :
```bash
pytest -sv test_api.py
docker compose up -d --build
curl -f localhost:8000/health
python -c 'import json, sklearn.datasets as d; print(json.dumps(dict(features=d.load_breast_cancer().data[0].tolist())))' > exemple.json
curl -w '\nDurée HTTP : %{time_total} s\n' -H 'Content-Type: application/json' -d @exemple.json localhost:8000/predict
curl -i -H 'Content-Type: application/json' -d '{"features":[1]}' localhost:8000/predict
```
Réponses attendues dans l’ordre : 200, 200 avec classe, libellé et probabilité maximale, puis 422. Pour les captures, ouvrir http://localhost:8000/docs et conserver la sortie pytest avec sa latence.

## TP 6 — Surveillance
Exécuter python drift.py pour produire reference.csv, simulation.csv et rapport.md. La simulation ajoute 5 au rayon moyen du lot test. Le test KS compare les distributions au seuil de 5 %.
Dans http://localhost:9090 vérifier la cible classifier puis consulter :

| Indicateur | Requête PromQL |
|---|---|
| Disponibilité | up{job="classifier"} |
| Erreurs serveur par seconde | sum(rate(api_requests_total{status=~"5.."}[5m])) |
| Latence moyenne en secondes | rate(prediction_seconds_sum[5m])/rate(prediction_seconds_count[5m]) |
| Volume par classe | sum by (label) (predictions_total) |

Si p < 0,05, prévenir le responsable des données. Contrôler les unités, les valeurs manquantes, la taille et la représentativité des lots. Répéter sur une autre fenêtre. Comparer ensuite les prédictions aux étiquettes réelles, notamment les faux négatifs malins. Corriger une erreur de collecte à la source. Si la baisse persiste, entraîner un candidat et le comparer au champion sur un jeu indépendant avant promotion.

## TP 7 — Automatisation
Chaque push ou pull request lance le workflow GitHub Actions. La promotion concerne le registre temporaire du job. Télécharger resultats pour examiner les métriques, les données et le modèle. Pour vérifier le blocage, relever temporairement le seuil du test à 1,01 sur une branche puis rétablir 0,90. Les étapes Docker dépendent de la réussite des tests. Utiliser MLFLOW_TRACKING_URI pour un serveur externe et conserver les identifiants dans les secrets GitHub. Terminer la démonstration avec docker compose down.
