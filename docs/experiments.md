# Protocole expérimental

Les résultats doivent venir de `notebooks/06_evaluation.ipynb`. Ce notebook charge explicitement le checkpoint final `checkpoints_1000/best.pt` et vérifie que son calendrier a 1 000 timesteps. Fixer modèle/checkpoint, lot, labels, guidance et appareil. Charger les poids avant les échauffements. Chaque méthode a deux échauffements et cinq répétitions; on rapporte médiane par lot et par image, nombre de pas et pic mémoire GPU. Enregistrer aussi loss par époque, version PyTorch, type de GPU et seed. Les nouveaux temps sont sauvegardés séparément dans `metrics_1000_timesteps.csv`.

Le CSV de mesure sera sauvegardé sur Drive et copié dans `results/metrics.csv` après exécution. Aucun résultat chiffré n'est fourni avant exécution. Pour une comparaison visuelle, réutiliser un lot de labels et enregistrer les images DDPM / DDIM. Une mesure FID sur Fashion-MNIST doit utiliser un encodeur de domaine documenté; la variante Inception ImageNet n'est pas une référence fiable pour des images 28×28 grayscale. La diversité peut être illustrée par plusieurs seeds, mais cela ne remplace pas une mesure perceptuelle robuste.

## Sauvegarde Drive

Le notebook monte `/content/drive`. `src/train.py` écrit `latest.pt` à chaque époque et `best.pt` uniquement si la perte validation diminue. L'écriture se fait dans un fichier temporaire puis `os.replace`, afin d'éviter un checkpoint partiel. Les données et poids ne doivent pas être commités.
