# Architecture

Les images sont des tenseurs `(B, 1, 28, 28)`. Le réseau garde les dimensions spatiales dans ses convolutions 3×3, puis descend à `(B,64,14,14)` et `(B,128,7,7)`. Le bottleneck conserve 7×7. Les blocs résiduels ajoutent une projection de l'embedding temporel et de l'embedding de classe aux activations par canal. Le décodeur concatène les cartes de l'encodeur (skip connections), restaure 14×14 puis 28×28 et prédit un tenseur de bruit de même forme que l'entrée.

Les ids de Fashion-MNIST 0, 1 et 7 sont remappés en 0, 1 et 2. L'id 3 signifie condition nulle. Pendant l'entraînement, 10% des conditions sont remplacées par 3; à l'inférence la guidance combine epsilon non conditionnel et conditionnel.

Pour l'image réelle x0, le processus direct est `x_t = sqrt(alpha_bar_t)x0 + sqrt(1-alpha_bar_t)epsilon`. Le réseau apprend à approximer epsilon avec une MSE. Le sampler DDPM utilise les 100 étapes et un terme stochastique; DDIM emploie des indices espacés et `eta=0` par défaut.
