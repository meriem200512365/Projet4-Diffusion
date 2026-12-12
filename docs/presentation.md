# Soutenance — plan de 10 minutes

1. (1 min) Problème: réduire le temps de génération sans trop perdre en qualité/diversité.
2. (1 min) Fashion-MNIST, trois classes, choix du sous-ensemble et split sans fuite.
3. (1.5 min) Diffusion directe et équation de `x_t`.
4. (2 min) U-Net: dimensions, timestep, embeddings de classe, bruit prédit.
5. (1.5 min) Entraînement MSE et guidance sans classifieur.
6. (1.5 min) DDPM contre DDIM et démonstration Gradio.
7. (1 min) Résultats mesurés, limites et suites.

Ne renseigner les diapositives de résultats qu'après exécution et conserver dans la présentation GPU, seed, checkpoint et CSV correspondant.

## Questions possibles

- **Pourquoi Fashion-MNIST ?** Images petites et accessibles, adaptées à un modèle compact et à un budget étudiant.
- **Pourquoi prédire le bruit ?** La cible epsilon est connue exactement lors de la corruption; sa régression MSE fournit un objectif simple pour apprendre le débruitage.
- **Pourquoi DDIM est plus rapide ?** Il peut sélectionner une trajectoire à moins de timesteps et donc appeler moins souvent le réseau.
- **La meilleure vitesse veut-elle dire meilleure méthode ?** Non: il faut confronter vitesse, qualité visuelle et diversité sous les mêmes conditions.
- **Quelle limite principale ?** Petit dataset et résolution faible; l'expérience ne généralise pas à des images naturelles haute résolution.
