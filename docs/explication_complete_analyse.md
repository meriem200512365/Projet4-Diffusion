# Cours complet — Projet 4 : comprendre et accélérer la diffusion

Ce document explique le projet comme un cours et sert de support pour le rapport et la soutenance. Les résultats chiffrés ci-dessous proviennent des fichiers du projet et des mesures exécutées dans Colab sur un Tesla T4.

## 1. Résumé du projet

Le projet entraîne un modèle de diffusion compact pour créer des images de vêtements Fashion-MNIST. Le modèle apprend à retirer le bruit d'une image étape par étape. À la génération, on compare deux stratégies utilisant le même U-Net :

- **DDPM**, qui suit les 1 000 étapes du processus inverse;
- **DDIM**, qui peut suivre un sous-ensemble de ces étapes et réduire le nombre d'appels au réseau.

Le compromis étudié relie le temps de génération au nombre d'étapes et à la qualité visuelle des échantillons. Une application Gradio permet de choisir la classe, le sampler, le nombre d'images, le nombre de pas DDIM et la guidance.

## 2. Les données

Fashion-MNIST regroupe des images en niveaux de gris de 28 × 28 pixels. L'expérience sélectionne trois classes :

| Étiquette Fashion-MNIST | Classe | Étiquette interne du modèle |
|---:|---|---:|
| 0 | T-shirt/top | 0 |
| 1 | Trouser (pantalon) | 1 |
| 7 | Sneaker (sneaker) | 2 |

Le remappage est nécessaire parce que le réseau possède trois embeddings de classe, indexés de 0 à 2. Une quatrième entrée d'embedding représente la condition nulle utilisée pour le classifier-free guidance.

Chaque classe compte 6 000 images dans le split officiel d'entraînement. Le code demande au plus 20 000 images réparties équitablement, mais le nombre disponible limite l'échantillon à 18 000 : 6 000 par classe. Dix pour cent de ces exemples, soit environ 1 800 images, servent à la validation. Le jeu d'entraînement contient donc environ 16 200 images. Le split officiel de test apporte 1 000 images par classe sélectionnée, soit 3 000 images. Ces ensembles restent distincts.

Une image est convertie en tenseur puis normalisée de [0,1] vers [-1,1] par `Normalize((0.5,), (0.5,))`. Une entrée de lot a la forme `(B, 1, 28, 28)` : `B` images, un canal, 28 pixels de hauteur et 28 de largeur.

**Pourquoi trois classes et un sous-ensemble ?** Ces choix limitent la durée et la mémoire nécessaires tout en permettant d'étudier la génération conditionnelle. Les images 28 × 28 rendent l'expérience accessible sur un T4, mais bornent la finesse visuelle des résultats.

## 3. Diffusion directe : ajouter du bruit

On note (x_0) l'image réelle. Le processus direct ajoute progressivement du bruit gaussien selon un calendrier de variance β.

Pour chaque timestep (t) :

\[
\alpha_t = 1 - \beta_t,
\qquad
\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s.
\]

`beta_t` règle la quantité de bruit ajoutée à une étape. `alpha_bar_t` donne la proportion cumulative du signal d'origine conservée après les étapes précédentes. Le calendrier utilisé contient 1 000 valeurs de β qui augmentent linéairement de 0,0001 à 0,02.

La distribution marginale permet de construire directement une version bruitée à un timestep choisi :

\[
q(x_t \mid x_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_t}x_0,
(1-\bar{\alpha}_t)I\right),
\]

ce qui équivaut à échantillonner :

\[
x_t = \sqrt{\bar{\alpha}_t}x_0 +
\sqrt{1-\bar{\alpha}_t}\,\epsilon,
\qquad \epsilon \sim \mathcal{N}(0,I).
\]

Quand (t) augmente, la contribution de (x_0) diminue et le bruit prend le dessus. Cette expression fermée évite de simuler les étapes intermédiaires pour produire (x_t).

Dans le code, `Diffusion.q_sample(x0, t)` calcule (x_t) et retourne également le bruit ε réellement utilisé. Ce bruit connu devient la cible d'apprentissage.

## 4. Le U-Net et l'apprentissage

### 4.1 Architecture et dimensions

Le U-Net reçoit une image bruitée, un timestep et une étiquette de classe. Il prédit une image de bruit de même forme que l'entrée.

| Étape | Taille spatiale | Canaux |
|---|---:|---:|
| Entrée / premier bloc | 28 × 28 | 32 |
| Après le premier downsampling | 14 × 14 | 64 |
| Bottleneck | 7 × 7 | 128 |
| Décodeur après le premier bloc montant | 14 × 14 | 64 |
| Sortie du décodeur | 28 × 28 | 32 |
| Prédiction du bruit | 28 × 28 | 1 |

Les convolutions descendantes réduisent la résolution et augmentent le nombre de canaux. Le bottleneck traite une représentation compacte. Le décodeur remonte à la résolution initiale. Les skip connections concatènent les caractéristiques de l'encodeur et du décodeur à la même résolution afin de transmettre les contours et les détails spatiaux.

Un embedding sinusoidal transforme le timestep en vecteur, puis un MLP l'adapte aux blocs. L'étiquette de vêtement est convertie en embedding de classe. Les deux vecteurs conditionnent chaque bloc résiduel.

### 4.2 Objectif d'entraînement

À chaque lot, l'entraînement tire un timestep (t), ajoute un bruit ε à l'image et demande au réseau de prédire ce bruit :

\[
\mathcal{L}_{MSE} =
\mathbb{E}_{x_0,t,\epsilon}\left[
\left\|\epsilon - \epsilon_\theta(x_t,t,y)\right\|_2^2
\right].
\]

Le réseau n'apprend pas à produire directement l'image finale en un passage. Il apprend à estimer la perturbation qu'il faut retirer à un niveau de bruit donné.

Le conditionnement est abandonné pendant environ 10 % des exemples d'entraînement (`class_dropout = 0.1`). Ces exemples apprennent au réseau une prédiction sans classe, nécessaire au classifier-free guidance lors de l'inférence.

### 4.3 Résultats d'entraînement

Le checkpoint final a été entraîné sur Colab jusqu'à 50 époques. Le meilleur checkpoint a été sauvegardé à l'époque 38 avec une MSE de validation de **0,0305149**. Le CSV d'historique montre qu'à l'époque 50 la MSE de validation est de **0,0320171**. La règle de sauvegarde du meilleur checkpoint explique pourquoi `best.pt` correspond à l'époque 38 plutôt qu'à la dernière époque.

La MSE qui baisse indique que le réseau prédit mieux le bruit sur les données de validation. Elle n'est pas une mesure directe de la qualité perceptuelle des vêtements générés : les échantillons visuels doivent également être examinés.

La courbe enregistrée est [training_loss.png](../results/graphs/training_loss.png). L'historique numérique est [training_history.csv](../results/training_history.csv).

## 5. Reverse diffusion et génération DDPM

À l'inférence, on commence par un bruit gaussien (x_T \sim \mathcal{N}(0,I)). Le réseau estime le bruit présent, puis le sampler calcule une image moins bruitée (x_{t-1}). Ce processus se répète jusqu'à (x_0).

La moyenne inverse prédite par DDPM s'écrit :

\[
\mu_\theta(x_t,t) =
\frac{1}{\sqrt{\alpha_t}}
\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}
\epsilon_\theta(x_t,t,y)\right).
\]

Le sampler ajoute un bruit proportionnel à la variance postérieure aux étapes non finales. Pour le checkpoint étudié, DDPM utilise les 1 000 timesteps. Il effectue donc beaucoup d'appels au U-Net et prend davantage de temps.

## 6. DDIM : accélérer le parcours inverse

DDIM utilise le même checkpoint et la même prédiction de bruit. Il sélectionne des timesteps espacés dans le calendrier de 1 000 étapes. Par exemple, DDIM à 100 pas fait environ 100 appels au U-Net au lieu de 1 000. DDIM à 10 pas n'en fait qu'environ 10.

À une étape sélectionnée, le sampler peut d'abord estimer l'image sans bruit :

\[
\hat{x}_0 =
\frac{x_t-\sqrt{1-\bar{\alpha}_t}\,
\epsilon_\theta(x_t,t,y)}{\sqrt{\bar{\alpha}_t}}.
\]

Il construit ensuite l'état au timestep précédent sélectionné à partir de \hat{x}_0 et de la prédiction du bruit. Avec η=0, le trajet DDIM est déterministe pour un bruit initial donné. Les générations suivantes restent différentes si le bruit initial change.

**Différence essentielle :** DDPM suit le processus inverse ancestral sur toutes les étapes et ajoute de l'aléa intermédiaire. DDIM utilise une trajectoire alternative qui peut sauter des étapes. Aucun nouveau modèle n'est entraîné pour DDIM.

## 7. Guidance conditionnelle

La guidance combine la prédiction sans condition ε₀ et la prédiction conditionnée par la classe εᵧ :

\[
\epsilon_{guided} = \epsilon_0 +
w(\epsilon_y-\epsilon_0).
\]

Le paramètre (w) correspond au curseur Guidance de Gradio. Une valeur plus élevée renforce l'influence de la classe demandée. Elle ne garantit pas une meilleure image et peut accentuer des défauts si elle est trop élevée. Le benchmark final utilise (w=1.5).

## 8. Résultats mesurés : vitesse et mémoire

Le benchmark final charge le checkpoint (T=1000), utilise un lot de 8 images, une guidance de 1,5, deux échauffements, puis cinq répétitions synchronisées sur un Tesla T4. Le tableau montre les temps médians :

| Sampler | Pas effectués | Temps par lot de 8 | Temps par image | Accélération vs DDPM |
|---|---:|---:|---:|---:|
| DDPM | 1 000 | 8,101245 s | 1,012656 s | 1,00× |
| DDIM | 100 | 0,757002 s | 0,094625 s | 10,70× |
| DDIM | 50 | 0,387402 s | 0,048425 s | 20,91× |
| DDIM | 20 | 0,189655 s | 0,023707 s | 42,72× |
| DDIM | 10 | 0,097156 s | 0,012145 s | 83,38× |

Les données brutes sont dans [metrics_1000_timesteps.csv](../results/metrics_1000_timesteps.csv), et le tableau dérivé dans [comparison_table_1000_timesteps.csv](../results/comparison_table_1000_timesteps.csv). Le graphe de vitesse est [sampling_speed_t1000.png](../results/graphs/sampling_speed_t1000.png).

![Temps médians mesurés sur Tesla T4 pour DDPM et DDIM](../results/graphs/sampling_speed_t1000.png)

### Interprétation

1. **Le temps baisse avec les appels réseau.** DDIM à 10 pas est environ 83,4 fois plus rapide que DDPM à 1 000 pas dans cette expérience.
2. **Le coût n'est pas exactement inverse au nombre de pas.** Le rapport théorique du nombre d'appels entre 1 000 et 10 est 100×, tandis que le temps mesuré donne 83,4×. Le coût fixe de lancement, les opérations de guidance et le traitement du lot expliquent une partie de l'écart.
3. **DDIM à 100 pas reste proche de 10,7× plus rapide.** Il utilise un dixième environ des étapes du DDPM tout en s'appuyant sur le même modèle.
4. **Le pic mémoire est pratiquement identique.** Le benchmark rapporte environ 45,97 millions d'octets, soit 43,84 MiB de mémoire GPU allouée par PyTorch, pour chaque méthode. La différence porte principalement sur le temps d'exécution, non sur la taille du modèle.
5. **La vitesse ne suffit pas à choisir un sampler.** Il faut inspecter les images à chaque pas et examiner la diversité sur plusieurs graines. La grille incluse compare visuellement quatre sneakers générées avec une graine commune. Elle montre des formes reconnaissables, avec des différences modestes entre les réglages DDIM et les limites de résolution du dataset.

Les mesures ci-dessus sont celles du Tesla T4 et du protocole indiqué. Les durées observées dans VS Code sur CPU ne sont pas directement comparables. Le benchmark antérieur avec un modèle à 100 timesteps doit rester séparé des mesures du checkpoint final (T=1000).

## 9. Lire l'interface Gradio

L'application permet de choisir :

- **Catégorie** : T-shirt/top, pantalon ou sneaker;
- **Sampler** : DDPM ou DDIM;
- **Pas DDIM** : nombre d'étapes DDIM; ce curseur ne modifie pas DDPM;
- **Nombre d'images** : taille du lot généré;
- **Guidance** : force du conditionnement par classe.

Après le clic sur Générer, la galerie affiche les échantillons et la zone Mesure affiche la méthode, le nombre de pas, la taille du lot et le temps mesuré par l'application. Le temps de Gradio est une observation de démonstration ; les comparaisons scientifiques du rapport proviennent du benchmark répété de `src/evaluation.py`.

Les images restent floues en agrandissement parce qu'elles sont générées à leur résolution native de 28 × 28 pixels. L'affichage agrandit les pixels sans créer de détails supplémentaires. Une image peut être reconnaissable comme sneaker ou pantalon tout en ayant des contours grossiers.

Les fichiers de comparaison visuelle sont [comparison_grid_T1000_sneaker.png](../results/generated_images/comparison_grid_T1000_sneaker.png) et [local_ddim20_sneaker.png](../results/generated_images/local_ddim20_sneaker.png).

![Grille de comparaison visuelle DDPM 1000 pas et DDIM 100, 50, 20 et 10 pas](../results/generated_images/comparison_grid_T1000_sneaker.png)

## 10. Limites de l'étude

- Trois catégories seulement sont incluses, avec des images de faible résolution.
- Le petit U-Net et le nombre d'époques donnent des objets reconnaissables, mais les détails restent limités.
- Une grille de quatre images par méthode permet une inspection visuelle, pas une mesure robuste de diversité.
- Aucun FID n'est rapporté. Un FID standard basé sur Inception ImageNet n'est pas automatiquement pertinent pour Fashion-MNIST 28 × 28 en niveaux de gris; il faudrait documenter un extracteur et une procédure d'évaluation adaptés.
- Le benchmark de vitesse est lié à un Tesla T4, au lot 8, à la guidance 1,5 et au code de cette version. Les temps d'un CPU ou d'un autre GPU seront différents.
- La comparaison visuelle commune utilise une graine initiale commune ; le DDPM ajoute de l'aléa au cours des étapes inverses. Une seule grille ne couvre pas tous les résultats possibles.

## 11. Proposition d'explication orale

> « J'ai entraîné un U-Net compact sur trois catégories de Fashion-MNIST. Je corromps progressivement les images avec un bruit gaussien et le réseau apprend à prédire le bruit à partir de l'image, du timestep et de la classe. Pour générer, DDPM suit les 1 000 étapes inverses, tandis que DDIM peut en sélectionner moins avec le même checkpoint. Sur un Tesla T4, un lot de huit images prend 8,10 secondes avec DDPM à 1 000 pas et 0,097 seconde avec DDIM à 10 pas, soit un facteur mesuré de 83,4. Les images restent limitées par leur résolution de 28 × 28 ; la vitesse doit donc être discutée avec la qualité visuelle et la diversité. »

### Questions du jury possibles

**Pourquoi le réseau prédit-il le bruit ?** La perturbation est connue pendant l'entraînement, ce qui fournit une cible supervisée à chaque timestep.

**Pourquoi DDIM peut-il aller plus vite sans nouvel entraînement ?** Il applique une trajectoire de débruitage alternative avec moins de timesteps et réutilise les prédictions du même réseau.

**DDIM à 10 pas est-il le meilleur réglage ?** Il est le plus rapide mesuré dans ce tableau. Il faut vérifier si la qualité et la diversité conviennent au cas d'usage.

**Pourquoi les images sont-elles floues ?** Fashion-MNIST est en 28 × 28 et le modèle compact ne peut pas produire les détails d'images haute résolution.

**La MSE de validation de 0,0305 prouve-t-elle que les images sont bonnes ?** Elle mesure l'erreur de prédiction du bruit sur la validation, pas directement la qualité perceptuelle des images finales.

**Pourquoi ne pas donner le FID ?** Aucun extracteur de caractéristiques adapté et validé pour ce jeu et cette résolution n'a été implémenté ; rapporter un score non adapté donnerait une comparaison trompeuse.

## 12. Fichiers utiles du projet

- Code U-Net : [src/unet.py](../src/unet.py)
- Processus de diffusion et perte : [src/diffusion.py](../src/diffusion.py)
- Samplers : [src/sampling.py](../src/sampling.py)
- Entraînement et checkpoints : [src/train.py](../src/train.py)
- Application : [demo/app.py](../demo/app.py)
- Notebook de résultats : [notebooks/07_report_results.ipynb](../notebooks/07_report_results.ipynb)
- Notebook de comparaison visuelle : [notebooks/08_visual_comparison.ipynb](../notebooks/08_visual_comparison.ipynb)
- CSV et figures finaux : dossier [results](../results/)

## Références

- Ho, Jain & Abbeel, “Denoising Diffusion Probabilistic Models”, NeurIPS, 2020.
- Song, Meng & Ermon, “Denoising Diffusion Implicit Models”, ICLR, 2021.
- Xiao, Rasul & Vollgraf, “Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms”, 2017.
