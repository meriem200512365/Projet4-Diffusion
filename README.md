# Projet 4 — Comprendre et accélérer la diffusion

Implémentation pédagogique d'un DDPM compact sur trois classes Fashion-MNIST (T-shirt/top, pantalon, sneaker), avec conditionnement de classe, sampler DDIM, évaluation et interface Gradio. Le projet est prévu pour Google Colab avec GPU; il n'emploie aucun modèle préentraîné.

## Démarrage rapide dans Colab

1. Ouvrir `notebooks/03_unet_training.ipynb` dans Colab, sélectionner **Runtime → Change runtime type → T4 GPU** si disponible.
2. Cloner ce dépôt ou téléverser le projet, puis exécuter les cellules dans l'ordre indiqué par les notebooks.
3. Monter Google Drive quand demandé. Les checkpoints et résultats y seront sauvegardés.
4. Après entraînement, lancer `demo/app.py` avec `python demo/app.py --checkpoint /content/drive/MyDrive/Projet4-Diffusion/checkpoints/best.pt`.

Installation : `pip install -r requirements.txt`. Pour un GPU local, installer la variante PyTorch adaptée à l'environnement depuis le sélecteur officiel PyTorch.

## Structure

- `src/`: données, U-Net, diffusion, échantillonnage et évaluation.
- `notebooks/`: parcours pédagogique et expérimental Colab.
- `demo/`: application Gradio.
- `tests/`: tests unitaires de forme et de cohérence (CPU possible).
- `configs/config.yaml`: paramètres reproductibles.
- `docs/`: architecture, expériences et notes de cours.
- `results/`: répertoire réservé aux résultats mesurés (aucun résultat fictif inclus).

## Expérience recommandée

Le jeu filtré comprend jusqu'à 20 000 images d'entraînement équilibrées sur les classes 0, 1 et 7, avec un test distinct. Le réseau prédit le bruit et reçoit un embedding du timestep et de la classe. Classifier-free guidance est activée par abandon de condition pendant l'entraînement. Comparer le DDPM ancestral à 100 pas et DDIM à 100, 50, 20 et 10 pas. Les temps doivent être mesurés après échauffement, sur le même appareil et le même lot.

L'expérience complète et l'entraînement ne sont pas inclus dans ce dépôt initial: exécuter les notebooks sur Colab pour produire des résultats. Voir [PROJECT_STATUS.md](PROJECT_STATUS.md) et [docs/experiments.md](docs/experiments.md).

## Licences et références

Fashion-MNIST: Xiao et al., *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017. DDPM: Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020. DDIM: Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021. Les références sont aussi dans `docs/experiments.md`.
