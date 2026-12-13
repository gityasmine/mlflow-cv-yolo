# Décision de promotion — TP MLflow (CV YOLO Tiny)

**Yasmine JAOU** · FIA5 · MLOps · 2026-2027

Données : `data/tiny_coco` (COCO128 réduit à la classe `person` : 40 images train / 10 val / 10 test, versionnées avec DVC).
Modèle : YOLOv8n pré-entraîné, fine-tuné 3 epochs, optimiseur SGD.
Expérience MLflow : `cv_yolo_tiny` (1 baseline + grille de 8 runs). Export : [`reports/runs_cv_yolo_tiny.csv`](../runs_cv_yolo_tiny.csv).

## Objectifs et contraintes

- **Objectif principal** : maximiser le **mAP50-95** sur le jeu de validation. C'est la métrique la plus exigeante, car elle moyenne la qualité de localisation sur des seuils d'IoU de 0.50 à 0.95. Le mAP50 sert de métrique secondaire.
- **Garde-fous** : précision ≥ 0.85 pour limiter les fausses alertes, rappel ≥ 0.65 pour ne pas rater trop de personnes.
- **Contraintes** :
  - latence d'inférence CPU p95 < 50 ms par image, compatible avec un service temps réel sur CPU ;
  - coût d'entraînement faible (≈ 25 s par run sur Mac M1) ;
  - pas de contrainte d'équité spécifique (une seule classe).

## Résultats de la grille (validation)

Grille : imgsz ∈ {320, 416} × lr0 ∈ {0.005, 0.01} × seed ∈ {1, 42}, epochs = 3.

| Run | imgsz | lr0 | seed | mAP50 | **mAP50-95** | précision | rappel |
|---|---|---|---|---|---|---|---|
| **yolov8n_e3_sz416_lr0.005_s1** | 416 | 0.005 | 1 | **0.792** | **0.604** | 0.932 | 0.677 |
| yolov8n_e3_sz416_lr0.005_s42 | 416 | 0.005 | 42 | 0.779 | 0.602 | 0.917 | 0.709 |
| yolov8n_e3_sz416_lr0.01_s1 | 416 | 0.01 | 1 | 0.770 | 0.586 | 0.944 | 0.677 |
| yolov8n_e3_sz416_lr0.01_s42 | 416 | 0.01 | 42 | 0.762 | 0.560 | 0.903 | 0.645 |
| yolov8n_e3_sz320_lr0.005_s42 (baseline) | 320 | 0.005 | 42 | 0.711 | 0.527 | 0.868 | 0.677 |
| yolov8n_e3_sz320_lr0.005_s1 | 320 | 0.005 | 1 | 0.693 | 0.522 | 0.770 | 0.648 |
| yolov8n_e3_sz320_lr0.01_s42 | 320 | 0.01 | 42 | 0.665 | 0.470 | 0.751 | 0.677 |
| yolov8n_e3_sz320_lr0.01_s1 | 320 | 0.01 | 1 | 0.642 | 0.457 | 0.768 | 0.641 |

Moyenne sur les seeds :

| imgsz / lr0 | mAP50-95 moyen | écart-type |
|---|---|---|
| **416 / 0.005** | **0.603** | 0.001 |
| 416 / 0.01 | 0.573 | 0.018 |
| 320 / 0.005 | 0.525 | 0.003 |
| 320 / 0.01 | 0.464 | 0.010 |

## Candidat promu

- **Run name / ID** : `yolov8n_e3_sz416_lr0.005_s1` / `00ba7a6b44b74c8186d37eee34fa0460`
- **Paramètres clés** : modèle yolov8n, epochs = 3, imgsz = 416, lr0 = 0.005, optimiseur SGD, batch = 8, seed = 1
- **Métriques (validation)** : mAP@50 = 0.792 · mAP50-95 = 0.604 · précision = 0.932 · rappel = 0.677
- **Métriques (test, jamais utilisé pour le choix)** : mAP@50 = 0.691 · mAP50-95 = 0.432 · précision = 0.710 · rappel = 0.638
- **Latence CPU** (Mac M1, 10 images × 3) : médiane 29.2 ms, p95 33.4 ms
- **Registry** : `yolo-tiny-person` **version 1 → Staging** (alias `@staging`)

## Comparaison (résumé)

- **Alternative A : le baseline (320 px, lr 0.005).**
  - POUR : inférence 1,5× plus rapide (19.5 ms contre 29.2 ms en médiane).
  - CONTRE : −13 % de mAP50-95 (0.527 contre 0.604) et précision plus faible (0.868).
  - Le gain de latence n'est pas nécessaire, car la contrainte de 50 ms est déjà respectée à 416 px.
- **Alternative B : le même réglage avec seed = 42.**
  - POUR : meilleur rappel (0.709 contre 0.677) et mAP50-95 quasi identique (0.602).
  - CONTRE : mAP50 et précision légèrement inférieurs.
  - C'est un équivalent quasi parfait du candidat, qui confirme que le choix de configuration ne dépend pas d'une seed chanceuse.
- **Observations :**
  - **La taille d'image est le facteur dominant.** Passer de 320 à 416 px apporte environ +0.08 à +0.11 de mAP50-95 à learning rate égal : les personnes de COCO sont souvent petites, et une résolution plus haute aide la localisation.
  - **lr0 = 0.005 bat 0.01** dans les deux tailles. Avec seulement 3 epochs, qui sont en plus des epochs de warmup, un learning rate plus élevé déstabilise le fine-tuning.
  - **La variance entre seeds est faible** pour la configuration retenue (écart-type de 0.001), mais plus forte à lr 0.01 (0.018).
  - **Reproductibilité** : le baseline relancé dans la grille, avec la même config et la même seed, donne exactement les mêmes métriques.
  - **Artefacts inspectés** dans MLflow (`results.png`, `confusion_matrix.png`, `BoxPR_curve.png`, `val_batch0_pred.jpg`, `best.pt`) : les pertes baissent encore à l'epoch 3, ce qui confirme un sous-entraînement.

## Risques et mitigations

- **Jeu de validation minuscule (10 images, 31 personnes), d'où un choix potentiellement « sur-ajusté » à la validation.**
  - Constat : le mAP50-95 chute de 0.604 (val) à 0.432 (test).
  - Mitigation : évaluer systématiquement sur un test séparé, agrandir les jeux val/test (COCO complet filtré sur `person`), et faire une validation croisée.
- **Sous-entraînement (3 epochs seulement).** Les courbes de perte n'ont pas convergé.
  - Mitigation : lancer un run plus long (20 à 50 epochs) avec early stopping avant toute mise en production.
- **Petites personnes et occlusions.** Le rappel reste modeste (0.68 en val, 0.64 en test).
  - Mitigation : tester imgsz = 512/640, avec un budget de latence à revalider.
- **Dérive de données en production** (caméras, éclairage, angles différents de COCO).
  - Mitigation : monitorer la distribution des scores de confiance et ré-évaluer sur des données réelles étiquetées.
- **Écart entre environnements** : la latence a été mesurée sur un Mac M1, alors que le matériel cible peut différer.
  - Mitigation : faire un benchmark sur la machine de production avant passage en Production.

## Décision

- **Promouvoir : Oui, en Staging uniquement (pas en Production).**
  - C'est le meilleur mAP50-95 de la grille, il est stable d'une seed à l'autre, il respecte les garde-fous précision/rappel en validation, et sa latence est largement sous le budget de 50 ms.
  - L'écart val → test et le faible nombre d'epochs empêchent en revanche une promotion directe en Production.
- **Étapes suivantes :**
  1. Réentraîner la même configuration sur plus d'epochs, puis comparer à cette version 1 dans MLflow.
  2. Agrandir les jeux de validation et de test, puis réévaluer.
  3. Benchmarker la latence sur le matériel cible.
  4. Si les critères tiennent en test, passer en Production via le Registry, avec un déploiement canary (voir TP7) et un rollback possible vers la version précédente.
