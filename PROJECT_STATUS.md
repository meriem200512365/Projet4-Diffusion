# État du projet

Date: 2026-12-12

## Terminé

- Inspection du dossier local: il était vide et n'était pas un dépôt Git.
- Lecture du cahier des charges fourni.
- Première implémentation des modules, configuration, application, tests et parcours Colab.
- U-Net conditionnel, DDPM/DDIM, entraînement Colab et interface Gradio réalisés.
- Entraînement Colab observé jusqu'à l'époque 38, validation MSE 0.0305149; checkpoint sauvegardé sur Drive.
- Benchmarks DDPM/DDIM réalisés sur Colab (GPU T4, batch 8, cinq répétitions): DDPM 100 pas 0.744 s/lot; DDIM 100/50/20/10 pas: 0.759/0.482/0.147/0.072 s/lot.
- Interface testée avec génération conditionnelle; images Fashion-MNIST 28×28 reconnaissables mais encore floues.
- Correction locale de l'architecture U-Net pour compatibilité avec le checkpoint; chargement et génération DDIM testés sur CPU.
- Tests unitaires locaux: 3 réussis sur CPU.

## En cours / à faire

- Exécuter dans Colab le benchmark autonome du checkpoint final T=1000 (`notebooks/06_evaluation.ipynb`) et récupérer son CSV.
- Ajouter les captures/grilles générées et le CSV T=1000 aux résultats documentés.
- Vérifier DDPM localement sur GPU ou mesurer ses temps dans Colab.
- Générer le rapport final illustré et les diapositives après obtention des résultats.
- Publier/committer le contenu sur GitHub.

## Vérifications et blocages

- `git ls-remote` vers GitHub impossible: résolution de `github.com` indisponible dans cet environnement.
- Exécution locale avec PyTorch CPU; le benchmark GPU et l'entraînement ont été réalisés par l'utilisatrice dans Colab.
- GitHub n'est pas encore synchronisé; la publication nécessite un push authentifié.

## Intervention requise

Publier le commit vers GitHub depuis un terminal authentifié. Les fichiers `.pt`, l'environnement `.venv` et le dataset sont exclus du dépôt.
