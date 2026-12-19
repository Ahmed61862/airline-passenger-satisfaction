# Préparation de la soutenance

## Rapport de 5 à 6 pages

| Page | Question à traiter | Éléments à intégrer |
|---|---|---|
| 1 | Que prédit-on et à quel moment ? | Présenter l’enquête Kaggle, les deux classes, les 129 880 réponses, les notes post-vol et la limite liée au regroupement des neutres avec les insatisfaits. |
| 2 | Comment protéger l’évaluation ? | Reprendre le tableau des trois jeux, justifier la stratification et la graine 42, expliquer le contrôle des identifiants. Décrire les 249 retards manquants du train. |
| 3 | Comment représenter les données ? | Schématiser médiane ou retrait, encodage one-hot, standardisation réservée à la régression et traitement des zéros. Expliquer pourquoi les transformations sont apprises sur train. |
| 4 | Comment choisir les modèles ? | Décrire la référence, la régularisation par C, la profondeur et la taille des feuilles. Présenter les grilles, le macro-F1 et les quatre meilleurs scores par stratégie. |
| 5 | Que montrent les résultats ? | Expliquer le réajustement, présenter le graphique de test et les matrices. Comparer les erreurs et commenter la racine de l’arbre. |
| 6 | Quelles conclusions peut-on défendre ? | Relier importance par permutation et taux par note avec effectifs. Discuter la validation unique, la calibration, les biais d’enquête et une future validation externe. Citer les sources et le dépôt public. |

Pour cinq pages, réunir les pages 2 et 3. Vérifier avec les supports du cours que les modèles retenus ont bien été étudiés avec le professeur Moukafih.

## Huit slides en 15 minutes

| Temps | Slide | Message et support |
|---|---|---|
| 0–1 min | 1. Satisfaction après le vol | Introduire la cible et les informations disponibles au moment de la prédiction. |
| 1–3 min | 2. Trois jeux disjoints | Montrer le tableau de Model Comparison et expliquer les proportions. |
| 3–5 min | 3. Prétraitement | Montrer le parcours d’un retard manquant, puis expliquer l’encodage et la différence de standardisation. |
| 5–7 min | 4. Sélection sur validation | Comparer les deux stratégies pour chaque famille. Expliquer pourquoi le choix par défaut est déjà arrêté. |
| 7–9 min | 5. Test final | Lire le graphique et une cellule de chaque matrice. L’arbre manque 737 satisfaits contre 1 909 pour la régression. |
| 9–11 min | 6. Comprendre une décision | Suivre la branche de gauche pour une note d’embarquement de 3. La question suivante concerne le Wi-Fi. Préciser que l’extrait ne donne pas encore la décision finale. |
| 11–14 min | 7. Démonstration Streamlit | Dans Insights, choisir Online boarding et comparer 3 et 5 avec leurs effectifs. Dans Simulator, conserver le même passager, lancer les deux modèles, modifier une note et relancer. |
| 14–15 min | 8. Limites et suite | Distinguer association et causalité. Proposer une autre enquête et une vérification de la calibration. Afficher le lien GitHub une fois publié. |

## Explication orale des trois jeux

« On a gardé le test fourni à part. Sur les données restantes, on a utilisé 80 % des lignes pour apprendre les transformations et les modèles. Les 20 % de validation nous ont permis de comparer les réglages sur les mêmes passagers, avec une proportion similaire de satisfaits. Une fois les choix arrêtés, on a réentraîné les modèles sur les deux groupes réunis. Le test nous donne alors une estimation des performances sur 25 976 autres passagers. Aucun identifiant ne se retrouve dans deux jeux. »

## Avant de passer

Lancer Streamlit à l’avance, ouvrir les quatre pages et conserver les matrices et scores sur les slides en cas de problème de démonstration. Sur le premier passager, les deux modèles prédisent « satisfait ». La régression estime 92,60 % et l’arbre 100 %. Expliquer que ce dernier chiffre correspond à la proportion dans la feuille atteinte.
