# Projet 4 — Comprendre et accélérer la diffusion

Implémentation pédagogique d'un DDPM compact sur trois classes Fashion-MNIST (T-shirt/top, pantalon, sneaker), avec conditionnement de classe, sampler DDIM, évaluation et interface Gradio. Le projet est prévu pour Google Colab avec GPU; il n'emploie aucun modèle préentraîné.

## Démarrage rapide dans Colab

1. Ouvrir `notebooks/01_dataset_preparation.ipynb` dans Colab et sélectionner **Runtime → Change runtime type → T4 GPU** si disponible. Ce notebook est désormais le parcours intégré de bout en bout.
2. Exécuter ses cellules dans l'ordre. Il clone le dépôt si nécessaire et monte Drive dans Colab.
3. Le checkpoint entraîné est chargé par défaut. Pour entraîner à nouveau, activer explicitement `RUN_TRAINING = True` dans la cellule correspondante.
4. Pour lancer l'application séparément, utiliser `demo/app.py` avec le chemin du checkpoint final `checkpoints_1000/best.pt`.

Installation : `pip install -r requirements.txt`. Pour un GPU local, installer la variante PyTorch adaptée à l'environnement depuis le sélecteur officiel PyTorch.

## Structure

- `src/`: données, U-Net, diffusion, échantillonnage et évaluation.
- `notebooks/`: parcours pédagogique et expérimental Colab.
- `demo/`: application Gradio.
- `tests/`: tests unitaires de forme et de cohérence (CPU possible).
- `configs/config.yaml`: paramètres reproductibles.
- `docs/`: architecture, expériences et notes de cours.
- `results/`: mesures mesurées, tableaux et graphiques exportés.

Pour reproduire la grille comparative de génération sur Colab, exécuter `notebooks/08_visual_comparison.ipynb` avec le checkpoint dans Google Drive.

Le support vidéo interactif en français se trouve dans `presentation/video_explicatif.html`. Ouvre ce fichier dans un navigateur pour lancer les scènes et la narration.

## Expérience recommandée

Le jeu filtré comprend jusqu'à 20 000 images d'entraînement équilibrées sur les classes 0, 1 et 7, avec un test distinct. Le réseau prédit le bruit et reçoit un embedding du timestep et de la classe. Classifier-free guidance est activée par abandon de condition pendant l'entraînement. Le benchmark final mesuré sur Tesla T4 compare DDPM à 1 000 pas et DDIM à 100, 50, 20 et 10 pas. Les résultats se trouvent dans `results/metrics_1000_timesteps.csv`; tableaux et figures sont dans `results/`.

L'entraînement et le benchmark final ont été exécutés dans Colab; le checkpoint volumineux reste dans Google Drive et n'est pas commité. Voir [PROJECT_STATUS.md](PROJECT_STATUS.md), [docs/experiments.md](docs/experiments.md) et le notebook [07_report_results.ipynb](notebooks/07_report_results.ipynb).

## Licences et références

Fashion-MNIST: Xiao et al., *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017. DDPM: Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020. DDIM: Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021. Les références sont aussi dans `docs/experiments.md`.
