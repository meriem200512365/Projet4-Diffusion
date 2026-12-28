# État du projet

Date: 2026-12-12

## Réalisé

- Préparation Fashion-MNIST sur les classes T-shirt/top (0), Trouser (1) et Sneaker (7), avec normalisation [-1,1] et splits d'entraînement/validation/test séparés.
- U-Net conditionnel entraîné dans Colab avec un calendrier de 1 000 timesteps. Le meilleur checkpoint observé a été sauvegardé à l'époque 38, avec une MSE de validation de 0.0305149.
- Samplers DDPM et DDIM exécutés; interface Gradio testée. Les images 28×28 sont reconnaissables, avec un flou dû notamment à leur faible résolution.
- Benchmark du checkpoint final sur Tesla T4, lot 8, guidance 1.5 et cinq répétitions: résultats enregistrés dans `results/metrics_1000_timesteps.csv`.
- Tableau et notebook de graphiques disponibles dans `notebooks/07_report_results.ipynb`.
- Corrections d'architecture et tests unitaires locaux: 3 tests réussis sur CPU.
- Correction du chemin d'inférence local: réutilisation du suréchantillonnage appris du U-Net; l'ancien chemin local produisait des images presque toutes blanches.
- Vérification locale après correction: génération Gradio DDIM 20 pas réussie sur CPU (lot 2) et grille sneaker sauvegardée dans `results/generated_images/local_ddim20_sneaker.png`.
- Grille comparative finale produite: DDPM 1000 pas et DDIM 100/50/20/10 pas, quatre sneakers, même checkpoint et même graine; artefact `results/generated_images/comparison_grid_T1000_sneaker.png`.
- Notebook reproductible pour générer la grille sur Colab: `notebooks/08_visual_comparison.ipynb`.
- Support vidéo interactif en français, avec explication débutant, résultats réels, graphiques et grille de génération: `presentation/video_explicatif.html`.
- Dépôt publié sur GitHub, branche `main`.

## Résumé des mesures finales

| Méthode | Pas | Temps médian / lot de 8 | Temps / image |
|---|---:|---:|---:|
| DDPM | 1 000 | 8.101245 s | 1.012656 s |
| DDIM | 100 | 0.757002 s | 0.094625 s |
| DDIM | 50 | 0.387402 s | 0.048425 s |
| DDIM | 20 | 0.189655 s | 0.023707 s |
| DDIM | 10 | 0.097156 s | 0.012145 s |

DDIM à 10 pas est environ 83.4 fois plus rapide que DDPM à 1 000 pas dans ce benchmark. Les temps dépendent du matériel et les images produites à chaque nombre de pas doivent être discutées séparément pour le compromis qualité/vitesse.

## Restant avant livraison universitaire finale

- Ajouter une capture de l'interface Gradio dans les résultats.
- Produire le rapport PDF illustré et le diaporama à partir des résultats mesurés.
- Si la grille qualité DDIM 10/20/50/100 n'est pas déjà conservée, la générer avec le checkpoint final et l'ajouter au rapport.

## Limites et précautions

- Le benchmark T=100 antérieur est distinct; il ne doit pas être mélangé aux mesures T=1000.
- Fashion-MNIST a une résolution native de 28×28. Les images générées restent petites et parfois floues.
- La grille incluse a été générée localement sur CPU pour la comparaison visuelle; les durées incluses à côté sont CPU et distinctes du benchmark Tesla T4.
- Le benchmark GPU a été mesuré dans Colab (Tesla T4); l'environnement VS Code local est CPU et donnera d'autres durées.
- Aucun FID n'est rapporté: une métrique adaptée à Fashion-MNIST 28×28 n'a pas été implémentée.
- Les checkpoints et le dataset restent exclus de GitHub.
