# Protocole expérimental

Les résultats doivent venir de `notebooks/06_evaluation.ipynb`. Ce notebook charge explicitement le checkpoint final `checkpoints_1000/best.pt` et vérifie que son calendrier a 1 000 timesteps. Fixer modèle/checkpoint, lot, labels, guidance et appareil. Charger les poids avant les échauffements. Chaque méthode a deux échauffements et cinq répétitions; on rapporte médiane par lot et par image, nombre de pas et pic mémoire GPU. Enregistrer aussi loss par époque, version PyTorch, type de GPU et seed. Les nouveaux temps sont sauvegardés séparément dans `metrics_1000_timesteps.csv`.

Le benchmark final a été exécuté dans Colab sur Tesla T4: checkpoint T=1000, batch 8, guidance 1.5, deux échauffements et cinq répétitions. DDPM 1000 pas: 8.101245 s/lot (1.012656 s/image). DDIM: 100 pas 0.757002 s/lot; 50 pas 0.387402 s; 20 pas 0.189655 s; 10 pas 0.097156 s. Les données exactes sont dans `results/metrics_1000_timesteps.csv` et le tableau avec facteur d'accélération dans `results/comparison_table_1000_timesteps.csv`. DDIM 10 pas est environ 83.4× plus rapide que DDPM 1000 pas sur ce matériel. Cette accélération seule ne prouve pas une qualité visuelle équivalente: les grilles doivent être comparées séparément. Les figures générées sont dans `results/graphs/`.

Pour une comparaison visuelle, réutiliser un lot de labels et enregistrer les images DDPM / DDIM. Une mesure FID sur Fashion-MNIST doit utiliser un encodeur de domaine documenté; la variante Inception ImageNet n'est pas une référence fiable pour des images 28×28 grayscale. La diversité peut être illustrée par plusieurs seeds, mais cela ne remplace pas une mesure perceptuelle robuste.

La grille `results/generated_images/comparison_grid_T1000_sneaker.png` compare quatre sneakers par méthode à graine initiale commune: DDPM 1000 pas, puis DDIM 100, 50, 20 et 10 pas. Cette grille a été générée localement sur CPU avec le checkpoint final. Ses temps sont dans `results/generated_images/comparison_generation_times_cpu.csv` et ne sont pas comparables aux durées T4. Le notebook `notebooks/08_visual_comparison.ipynb` reproduit la génération sur Colab avec le checkpoint Drive.

## Sauvegarde Drive

Le notebook monte `/content/drive`. `src/train.py` écrit `latest.pt` à chaque époque et `best.pt` uniquement si la perte validation diminue. L'écriture se fait dans un fichier temporaire puis `os.replace`, afin d'éviter un checkpoint partiel. Les données et poids ne doivent pas être commités.
