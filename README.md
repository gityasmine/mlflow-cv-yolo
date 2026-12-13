# TP4 – Experiment Tracking avec MLflow (CV YOLO Tiny)

**Yasmine JAOU** · FIA5 · MLOps · Année universitaire 2026-2027

Dépôt : https://github.com/gityasmine/mlflow-cv-yolo
(importé, avec son historique, du dépôt de départ `gitlab.com/tps_mlops/mlflow-cv-yolo`)

## Objectif

Tracer avec **MLflow** plusieurs entraînements de détection de personnes (**YOLOv8n**) sur un mini-dataset, les comparer, décider quel modèle promouvoir, puis l'enregistrer dans le **Model Registry**.

## Livrables

| Livrable | Emplacement |
|---|---|
| Captures MLflow : liste des runs | [`docs/captures/mlflow_liste_runs.png`](docs/captures/mlflow_liste_runs.png) |
| Captures MLflow : écran de comparaison | [`docs/captures/mlflow_comparaison_metriques.jpg`](docs/captures/mlflow_comparaison_metriques.jpg), [`mlflow_comparaison_parallel.jpg`](docs/captures/mlflow_comparaison_parallel.jpg) |
| Tableau de décision complété | [`reports/templates/decision_template.md`](reports/templates/decision_template.md) |
| Capture de la promotion dans le Model Registry | [`docs/captures/mlflow_registry_staging.png`](docs/captures/mlflow_registry_staging.png) |
| Export CSV de la comparaison | [`reports/runs_cv_yolo_tiny.csv`](reports/runs_cv_yolo_tiny.csv) |

## Architecture

```text
 src/train_cv.py ──(HTTP)──► MLflow server (Docker, :5000)
                               ├─ métadonnées : SQLite (runs, params, métriques, Registry)
                               └─ artefacts   : MinIO  s3://mlflow-artifacts  (plots, best.pt)
 data/tiny_coco ──(DVC)────► MinIO  s3://mlops-dvc
```

## Structure

```text
mlflow-cv-yolo/
├── docker-compose.yml          # MLflow + MinIO
├── docker/mlflow/Dockerfile    # image MLflow 2.22.4 + boto3
├── mlflow.env                  # endpoint / identifiants MinIO (pour le serveur)
├── data/tiny_coco.yaml         # config dataset YOLO
├── data/tiny_coco.dvc          # pointeur DVC du dataset
├── tools/make_tiny_person_from_coco128.py
├── src/train_cv.py             # entraînement + logging MLflow
├── scripts/run_grid.{sh,ps1,cmd}
├── reports/
│   ├── templates/decision_template.md   # décision complétée
│   └── runs_cv_yolo_tiny.csv            # export des runs
└── docs/captures/
```

## Procédure d'exécution

### 0. Environnement Python

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt torch torchvision "dvc[s3]"
```

### 1. Infrastructure de tracking

```bash
docker compose up -d --build
docker compose ps
```

- UI MLflow : http://localhost:5000
- Console MinIO : http://localhost:9001 (`minio` / `minio12345`)

> **macOS** : le port 5000 est occupé par le Récepteur AirPlay (processus `ControlCenter`). Le port hôte est donc configurable : créer un fichier `.env` contenant `MLFLOW_PORT=5001`, puis utiliser `http://localhost:5001`. C'est ce qui a été fait pour ce TP. On peut aussi désactiver le Récepteur AirPlay dans *Réglages Système → Général → AirDrop et Handoff*.

### 2. Dataset et DVC

```bash
python tools/make_tiny_person_from_coco128.py     # 40 train / 10 val / 10 test

dvc init
dvc add data/tiny_coco                            # tout le dossier (images + labels)
git add data/tiny_coco.dvc data/.gitignore .dvc/ .dvcignore
git commit -m "Track dataset tiny_coco with DVC"

# Remote : le MinIO du docker-compose (bucket mlops-dvc)
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio12345
dvc remote add -d storage s3://mlops-dvc
dvc remote modify storage endpointurl http://localhost:9000
dvc remote modify storage use_ssl false
dvc remote modify storage region us-east-1
dvc push                                          # 121 files pushed
```

> Le sujet indique `dvc add data/tiny_coco -R`, mais `-R` crée un `.dvc` **par fichier** (120 fichiers), alors que la commande suivante committe un seul `data/tiny_coco.dvc`. J'ai donc suivi le dossier entier (`dvc add data/tiny_coco`), ce qui produit bien ce fichier unique.
>
> Ultralytics crée des fichiers `labels/*.cache` dans le dataset pendant l'entraînement, et DVC voyait alors le dataset comme « modifié ». Ils sont exclus dans `.dvcignore`.

### 3. Baseline et grille

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000      # (5001 sur ce Mac)
python -m src.train_cv --epochs 3 --imgsz 320 --exp-name cv_yolo_tiny   # baseline
bash scripts/run_grid.sh                              # 8 runs : imgsz × lr0 × seed
```

### 4. Comparaison dans l'UI

*Experiments → cv_yolo_tiny*, sélectionner tous les runs puis **Compare**.

### 5. Promotion

Le modèle choisi est enregistré dans le Registry sous `yolo-tiny-person`, version 1, en stage **Staging** avec l'alias `@staging` (voir la section Résultats).

## Corrections apportées au dépôt de départ

En l'état, le dépôt ne produisait **ni métriques ni artefacts** dans MLflow, et la variation de `lr0` n'avait **aucun effet**. Toutes les corrections sont dans des commits séparés.

| Problème constaté | Cause | Correction |
|---|---|---|
| Aucune métrique ni aucun artefact dans les runs | Les versions récentes d'Ultralytics écrivent dans `runs/detect/runs/<nom>`, alors que le script cherchait `runs/detect/<nom>` | Le dossier réel est récupéré via `model.trainer.save_dir` (et loggé en paramètre `yolo_run_dir`) |
| `lr0` ignoré : la grille 0.005 / 0.01 ne testait rien | `optimizer=auto` (défaut Ultralytics) écarte `lr0` et choisit AdamW(lr=0.002). Message dans les logs : *« 'optimizer=auto' found, ignoring 'lr0' »* | Nouvel argument `--optimizer` (défaut `SGD`) ; les logs confirment `SGD(lr=0.005)` |
| Avertissement *« Changing param values is not allowed »*, run fermé trop tôt | Le callback MLflow intégré à Ultralytics réutilise le run actif, relogge les paramètres et appelle `end_run()` | Callback désactivé (`settings.update({"mlflow": False})`) ; le script gère tout le logging |
| Plot `PR_curve.png` absent | Renommé `BoxPR_curve.png` dans Ultralytics 8.4 | Liste d'artefacts mise à jour (+ F1, labels, prédictions de validation) |
| `docker compose up` échoue | L'image `minio/minio` n'est plus publiée sur Docker Hub | Remplacée par `pgsty/minio` |
| Serveur MLflow 3.x, client 2.x | `ghcr.io/mlflow/mlflow:latest` ≠ `mlflow<3.0` | Serveur fixé en **2.22.4** |
| Artefacts stockés dans le conteneur, pas dans MinIO | `--artifacts-destination /mlflow/artifacts` ; l'image MLflow n'a pas `boto3` | Image `docker/mlflow` avec boto3 ; artefacts dans `s3://mlflow-artifacts` (bucket créé au démarrage) |

J'ai aussi ajouté le log des courbes par epoch (`epoch/mAP50`, `epoch/mAP50-95`, pertes) pour l'onglet *Model metrics*.

## Résultats

### Liste des runs (baseline + 8 runs de grille)

![Liste des runs](docs/captures/mlflow_liste_runs.png)

### Comparaison

![Comparaison des métriques](docs/captures/mlflow_comparaison_metriques.jpg)

![Coordonnées parallèles](docs/captures/mlflow_comparaison_parallel.jpg)

| imgsz / lr0 | mAP50-95 moyen (2 seeds) |
|---|---|
| **416 / 0.005** | **0.603** |
| 416 / 0.01 | 0.573 |
| 320 / 0.005 | 0.525 |
| 320 / 0.01 | 0.464 |

**Ce qu'il faut retenir :**
- **La taille d'image est le facteur dominant** : 416 px bat nettement 320 px.
- **lr0 = 0.005 fait mieux que 0.01.**
- **Les résultats sont stables d'une seed à l'autre.**
- **Reproductibilité vérifiée** : le baseline relancé avec la même config et la même seed donne exactement les mêmes métriques.

### Artefacts inspectés (stockés dans MinIO)

![Artefacts](docs/captures/mlflow_artefacts_run.jpg)

Prédictions du modèle retenu sur le jeu de validation :

![Prédictions](docs/captures/predictions_val_candidat.jpg)

### Décision et promotion

Le run retenu est **`yolov8n_e3_sz416_lr0.005_s1`** :

| | mAP50 | mAP50-95 | précision | rappel |
|---|---|---|---|---|
| validation | 0.792 | 0.604 | 0.932 | 0.677 |
| test | 0.691 | 0.432 | 0.710 | 0.638 |

Sa latence CPU est de 29 ms en médiane, contre 19,5 ms à 320 px. Il est promu en **Staging**, et non en Production, à cause de l'écart entre validation et test et du sous-entraînement. Le détail est dans le [tableau de décision](reports/templates/decision_template.md).

![Model Registry](docs/captures/mlflow_registry_staging.png)

> Dans MLflow 2.9+, les *stages* sont dépréciés au profit des *aliases*. La version porte donc les deux : le stage `Staging` et l'alias `@staging`.

Les sorties texte des commandes sont dans [`docs/captures/`](docs/captures) : DVC, tableau comparatif, latence, Registry et liste des objets MinIO.
