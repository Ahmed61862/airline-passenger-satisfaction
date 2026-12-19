# Airline Passenger Satisfaction

Sujet 12 · Projet intégré 2026–2027

Estimer, après le vol, si un passager se déclare satisfait (1) ou neutre ou insatisfait (0). Les notes de service sont recueillies avec la réponse. On ne peut donc pas utiliser ce modèle tel quel avant le vol.

## Cloner et lancer sous Windows

Installer Git pour Windows et Python 3.14 avec le lanceur `py`. Dans PowerShell, ouvrir le dossier où placer le projet, puis exécuter les deux commandes suivantes.

```powershell
git clone https://github.com/Ahmed61862/airline-passenger-satisfaction.git
Set-Location airline-passenger-satisfaction
```

### Préparer les données et lancer les deux démonstrations

Télécharger [Airline Passenger Satisfaction de teejmahal20](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction), puis placer les originaux dans `data/train.csv` et `data/test.csv`. Ouvrir PowerShell dans le dossier contenant `app.py`. L’environnement court évite les problèmes de longueur des chemins OneDrive.

```powershell
$envDir = Join-Path $env:TEMP 'airline-satisfaction-venv'
py -3.14 -m venv $envDir
$airlinePython = Join-Path $envDir 'Scripts\python.exe'
& $airlinePython -m pip install -r requirements.txt

# Facultatif pour présenter ou régénérer uniquement les trois fichiers
& $airlinePython -m src.splits

# Régénère les fichiers, compare, réentraîne, évalue et sauvegarde
& $airlinePython main.py

# Inférence indépendante, sans entraînement
& $airlinePython test.py --model logistic_regression
& $airlinePython test.py --model decision_tree
& $airlinePython test.py --input .\data\splits\test.csv --rows 10

# Entraîner la démonstration Digits, indépendante des CSV
& $airlinePython -m src.train_digits

# Ouvrir l’URL locale affichée
& $airlinePython -m streamlit run app.py
```

Dans un nouveau terminal, redéfinir `$airlinePython = Join-Path $env:TEMP 'airline-satisfaction-venv\Scripts\python.exe'`. Sans `--model`, l’inférence charge `models/best_model.pkl`. Un autre CSV doit contenir les variables du pipeline sélectionné. La cible et l’identifiant sont inutiles.

## Trois jeux, trois rôles

`src/splits.py` divise uniquement le train d’origine par stratification sur `satisfaction` avec `random_state=42`. Les originaux restent en lecture seule. La copie du test est identique octet pour octet. La génération échoue si un identifiant manque ou apparaît dans plusieurs jeux. Les contrôles et les effectifs du test ne participent pas à la sélection.

| Fichier dans `data/splits/` | Lignes | Neutres ou insatisfaits | Satisfaits |
|---|---:|---:|---:|
| train.csv | 83 123 | 47 103 (56,67 %) | 36 020 (43,33 %) |
| validation.csv | 20 781 | 11 776 (56,67 %) | 9 005 (43,33 %) |
| test.csv | 25 976 | 14 573 (56,10 %) | 11 403 (43,90 %) |

## Comparaison sur validation fixe

`src/data.py` sélectionne explicitement les variables, sans l’index ni `id`. Pour chaque configuration, `src/preprocessing.py` apprend sur les 83 123 lignes d’entraînement les médianes numériques, la modalité la plus fréquente et l’encodage one-hot. Une catégorie inconnue est ignorée. Les notes restent ordinales et les zéros sont conservés. Le zéro Wi-Fi correspond à « non applicable » et mérite une analyse distincte.

Le retard à l’arrivée manque pour 249 passagers du train (0,30 %). On compare son imputation médiane, robuste aux retards extrêmes, à sa suppression. La standardisation rend les échelles comparables pour la pénalisation logistique. L’arbre utilise des seuils qui dépendent de l’ordre des valeurs et conserve les unités d’origine.

`config.py` définit les chemins et les grilles. `src/model.py` et `src/train.py` comparent 8 régressions (`C` de 0,01, 0,1, 1 ou 10) et 12 arbres (profondeur maximale 6, 12 ou 18 et minimum 5 ou 25 observations par feuille), plus un `DummyClassifier` majoritaire. Le macro-F1 est la moyenne des F1 des deux classes à poids égal. En cas d’égalité exacte, la première configuration examinée est conservée.

| Meilleure configuration par stratégie | Médiane | Suppression |
|---|---:|---:|
| Régression logistique | **0,87456** (C = 0,01) | 0,87413 (C = 0,01) |
| Arbre | 0,95180 (12, 5) | **0,95439** (18, 5) |

La référence atteint 0,36170. La médiane gagne seulement 0,00043 pour la régression. L’arbre gagne 0,00259 en supprimant le retard après optimisation de chaque stratégie. Ces écarts sur une seule validation ne prouvent pas un avantage systématique. L’arbre sans retard est choisi par défaut sur validation. Chaque gagnant et la référence sont réajustés sur 103 904 lignes avant le test commun.

## Résultats vérifiés sur le test

| Modèle | Accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|
| Majorité | 56,10 % | 0,3594 | 0,5000 |
| Régression logistique | 87,14 % | 0,8688 | 0,9256 |
| Arbre de décision | 95,35 % | 0,9526 | 0,9818 |

La régression produit 1 431 faux positifs et 1 909 faux négatifs, contre 472 et 737 pour l’arbre. L’arbre fait donc 2 131 erreurs de moins. Sa première règle sépare les notes d’embarquement en ligne de 0 à 3 et de 4 à 5. Les taux de satisfaction dans ces branches après réajustement sont de 14,9 % et 72,3 %. Les seuils et interactions constituent une explication plausible de son avantage. Une autre enquête permettrait d’évaluer la stabilité de ces règles et la calibration des probabilités.

## Application et fichiers produits

- **Model Overview** présente le gagnant de validation. Ouvrir **Model details** pour les 21 scores et les métriques par classe.
- **Model Comparison** montre les trois jeux, les paramètres, les scores de test, les matrices (réel en ligne, prédiction en colonne) et la racine avec ses deux enfants.
- **Satisfaction Insights** affiche la baisse moyenne de macro-F1 après cinq permutations par variable sur 5 000 lignes de test fixes pour le gagnant. Le type de voyage (0,1994) et le Wi-Fi (0,1939) arrivent en tête. Les taux observés et effectifs proviennent uniquement du train. Pour Online boarding, 87,2 % des 16 549 réponses à 5 sont satisfaites contre 13,7 % des 17 452 à 3. Ces associations ne démontrent aucune causalité.
- **Passenger Simulator** charge les modèles sauvegardés. Changer les étoiles ou le modèle, puis cliquer sur **Predict satisfaction**. La probabilité affichée concerne toujours la satisfaction. Une feuille pure peut afficher 100 % sans garantir la réponse individuelle. **Reset example** restaure le premier passager du test.

`models/` contient `logistic_regression.pkl`, `decision_tree.pkl`, `majority_baseline.pkl` et la copie `best_model.pkl`. Charger uniquement des artefacts locaux de confiance. `src/explore.py` produit les statistiques descriptives. `src/evaluate.py` calcule les métriques et l’importance. Dans `outputs/`, consulter `split_summary.csv`, `validation_results.csv`, `test_metrics.json`, `satisfaction_rates.csv`, `feature_importance.csv` et `coefficients.csv` (régression uniquement). Les graphiques PNG concernent le modèle par défaut. Un éventuel ancien `cv_results.csv` est obsolète et ignoré par l’application.

## Démonstration complémentaire sur Digits

Depuis la racine du projet, après installation des dépendances, lancer dans PowerShell les commandes suivantes.

```powershell
$airlinePython = Join-Path $env:TEMP 'airline-satisfaction-venv\Scripts\python.exe'
& $airlinePython -m src.train_digits
& $airlinePython -m streamlit run app.py
```

Ouvrir **Classification multiclasse — Digits**. Le module charge `sklearn.datasets.load_digits()` en local. Chaque image de 8 × 8 pixels fournit 64 intensités pour reconnaître un chiffre de 0 à 9. Deux découpages stratifiés avec la graine 42 isolent 20 % des images pour le test puis 25 % du reste pour la validation. Après arrondi, les trois jeux contiennent 1 077, 360 et 360 images.

Le pipeline logistique apprend la standardisation sur le train et teste C dans {0,01, 0,1, 1, 10}. L’arbre utilise les intensités brutes, avec des profondeurs de 6, 12 ou sans limite et 1, 3 ou 5 observations minimum par feuille. Pour chaque famille, le macro-F1 de validation détermine les réglages. Le pipeline retenu est réajusté sur 1 437 images avant l’évaluation commune.

| Modèle Digits | Réglages | Macro-F1 validation | Accuracy test | Macro-F1 test |
|---|---|---:|---:|---:|
| Régression logistique | C = 1 | 0,9724 | 97,22 % | 0,9719 |
| Arbre | profondeur 12, minimum 3 | 0,8391 | 80,56 % | 0,8044 |

Sur Digits, la régression reconnaît 350 images sur 360, contre 290 pour l’arbre. Sur Airline, l’arbre obtient le meilleur macro-F1. Chaque comparaison porte sur le test de la tâche correspondante. La page lit uniquement `outputs/digits/metrics.json`, qui contient les essais, les effectifs et les matrices. Les pipelines sont enregistrés dans `models/digits/`. Les fichiers Airline restent indépendants.

## Soutenance et partage

Voir [le plan de rapport et de soutenance](SOUTENANCE.md). Les données, modèles et sorties restent locaux. Pour relancer les pages après la première installation, exécuter uniquement la commande Streamlit avec le même interpréteur. Appuyer sur Ctrl+C dans PowerShell pour arrêter le serveur.
