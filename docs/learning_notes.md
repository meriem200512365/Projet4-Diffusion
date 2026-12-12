# Notes pédagogiques

## 1. Données et normalisation

On limite l'expérience à trois classes: haut (0), pantalon (1), sneaker (7). Chaque image grayscale Fashion-MNIST mesure 28×28 pixels. Après conversion en tenseur, sa forme est `(1,28,28)` et les pixels sont normalisés de [0,1] vers [-1,1]. Un batch ajoute l'axe B. La validation provient du train officiel et le test officiel demeure indépendant: aucun exemple n'est partagé entre ces ensembles.

**Pourquoi ?** Un sous-ensemble réduit limite le temps et la mémoire GPU, tandis que trois classes rendent le conditionnement compréhensible. La séparation protège l'évaluation finale contre les fuites.

**À expliquer au professeur :** « Je sélectionne les classes avant de construire des sous-ensembles disjoints. Le test officiel reste scellé jusqu'à l'évaluation. »

Questions : comment lire `(B,C,H,W)`? pourquoi mettre les pixels autour de zéro? quel rôle joue le test?

## 2. Diffusion directe

On choisit un calendrier `beta_t`, puis `alpha_t=1-beta_t` et `alpha_bar_t=∏_{s≤t} alpha_s`. La distribution marginale est `q(x_t|x_0)=N(sqrt(alpha_bar_t)x_0,(1-alpha_bar_t)I)`, donc `x_t=sqrt(alpha_bar_t)x_0+sqrt(1-alpha_bar_t)epsilon`. `epsilon` est un bruit gaussien de même forme que l'image. L'expression fermée permet de tirer directement n'importe quel t.

**À dire :** « Le processus direct détruit progressivement l'information avec une variance connue; le modèle apprend ensuite à inverser cette corruption. »

Questions : que devient l'image quand alpha_bar tend vers zéro? pourquoi le bruit a-t-il exactement la forme de x0?

## 3. U-Net et apprentissage

Le timestep scalaire est transformé en vecteur sinusoidal puis MLP. L'étiquette vêtement est transformée en embedding. Les deux s'ajoutent et conditionnent chaque bloc résiduel. Les convolutions descendent spatialement 28→14→7; les canaux montent 32→64→128. Les connexions de saut concatènent des détails d'échelle correspondante au décodeur.

À chaque lot, on échantillonne un t et un bruit epsilon, construit x_t et minimise `MSE(epsilon, epsilon_theta(x_t,t,y))`. Le dropout de classe remplace occasionnellement y par la classe nulle. Il permet classifier-free guidance: `epsilon = epsilon_uncond + w*(epsilon_cond-epsilon_uncond)`.

Questions : pourquoi la sortie a-t-elle la forme de l'image? que font les connexions de saut? pourquoi abandonner parfois la condition?

## 4. Échantillonnage

DDPM ancestral prédit le bruit puis applique la moyenne de la distribution inverse à chacun des T pas; il ajoute un aléa aux pas non finaux. DDIM utilise la même prédiction mais parcourt un sous-ensemble d'indices et, avec eta=0, une trajectoire déterministe. Moins d'évaluations du U-Net réduisent le temps, au prix possible d'artefacts ou de diversité.

Les vitesses doivent être chronométrées sur la même machine après échauffement. Il faut comparer les grilles visuelles à seeds et conditions égales; une seule image ne démontre pas la diversité.

Questions : pourquoi DDIM n'exige-t-il pas un nouvel entraînement? que contrôle le nombre de pas? pourquoi une mesure sur CPU n'est-elle pas comparable au GPU?
