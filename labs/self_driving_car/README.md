# Selfing Drive Car — Voiture autonome par Deep Q-Learning<a href="https://github.com/mikl5/"><img src="../../assets/images/icon.webp" alt="L'intelligence artificielle" align="right" height="64"></a>
<div style="text-align: center;">

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) &nbsp; ![Kivy](https://img.shields.io/badge/Kivy-2.3.2-4CAF50?logo=kivy&logoColor=white) &nbsp; ![PyTorch](https://img.shields.io/badge/PyTorch-DQN-EE4C2C?logo=pytorch&logoColor=white) &nbsp; ![NumPy](https://img.shields.io/badge/NumPy-array%20computing-013243?logo=numpy&logoColor=white) &nbsp; ![Matplotlib](https://img.shields.io/badge/Matplotlib-plots-11557C) &nbsp; ![Conda](https://img.shields.io/badge/Conda-environment-44A833?logo=anaconda&logoColor=white)

![Type](https://img.shields.io/badge/type-guided%20lab-blueviolet) &nbsp; ![Status](https://img.shields.io/badge/status-learning%20lab-informational)

</div>

Simulation Kivy | Courbe d'entraînement (~73 000 pas)
:--: |:--:
![Simulation Kivy : voiture, capteurs et zones de sable](../../assets/images/sdc/circuit.webp) | ![Évolution du score et de l'exposition au sable](../../assets/images/sdc/figure.webp)
> <small><small><mark>Run unique (~73 000 pas)</mark> : pics sableux ~47 % et ~36 % (creux ~ -1,20 et -0,90), puis <mark>0 % de sable continu dès ~20 000 pas</mark> (score glissant ~ -0,07 ; OOD et micro-cycle non garantis).</small></small>

Ce **TP guidé** simule un taxi autonome faisant des allers-retours entre deux objectifs (l'« aéroport » en haut à gauche et le « centre-ville » en bas à droite) tout en évitant le **sable** que l'utilisateur place à la souris.

L'objectif pédagogique est de comprendre comment un agent d'**apprentissage par renforcement** perçoit un environnement, choisit une action et apprend à partir de récompenses. L'accent est mis sur l'intuition du fonctionnement plutôt que sur l'étude exhaustive de chaque ligne.
## Fonctionnement
### Architecture
```mermaid
flowchart LR
    U[Utilisateur\nsouris] -->|dessine| S[(Grille sand\n1 case = 1 px)]
    S -->|densité 20×20| C[Capteurs\n×3]
    C -->|3 signaux| ST[État\n5 dimensions]
    O[Orientation\nvers la cible] --> ST
    ST --> B[Dqn\nai.py]
    B -->|action 0, 1 ou 2| R[Rotation\n0°, +20°, -20°]
    R --> V[Voiture\nmove]
    V -->|récompense| B
    V --> C
```
### Espace d'états et d'actions
Élément | Définition
---|---
État (5 entrées) | `signal1`, `signal2`, `signal3` ∈ [0, 1], `orientation` ∈ [-1, 1] et `-orientation`
Actions (3) | `0` : tout droit · `1` : +20° (gauche) · `2` : -20° (droite)
Facteur d'actualisation γ | `0.9`
Capteurs | À 30 px de la voiture : devant, +30° (gauche), -30° (droite)
Signal | Pixels de sable dans une fenêtre 20×20, divisés par 400
Bords de carte | Traités comme 100 % de sable (signal = 1)
### Fonction de récompense
Situation | Récompense | Effet sur la vitesse
---|---|---
Voiture sur du sable | `-1` | Ralentie (1 px/tick)
Sur route, en s'éloignant de la cible | `-0.2` (pénalité de vie) | 6 px/tick
Sur route, en se rapprochant de la cible | `+0.1` | 6 px/tick
Contact avec un bord (marge de 10 px) | `-1` | Position recalée dans la marge

Lorsque la distance à la cible devient inférieure à 100 px, la cible bascule vers le coin opposé, ce qui produit un trajet aller-retour continu.

<details><summary><strong>Choix de conception et rappel théorique</strong></summary>

* **Q-learning profond.** Le réseau approxime la fonction de valeur d'action \(Q(s, a)\), mise à jour selon l'équation de Bellman avec un facteur d'actualisation \(\gamma = 0{,}9\).
* **Reward shaping.** La petite récompense positive lors d'un rapprochement oriente l'exploration sans supprimer la pénalité de vie.
* **Entrées normalisées.** Signaux et orientation sont bornés pour stabiliser l'apprentissage du réseau.
* **Orientation et son opposé.** Fournir `orientation` et `-orientation` donne au réseau une représentation symétrique du virage à effectuer.
* **Évaluation.** `scores` contient la moyenne glissante des 100 dernières récompenses, tracée via le bouton *save*.

</details>

## Installer
### Prérequis
* Python 3.13 (utilisé ici).
* [Conda](https://docs.conda.io/) (Miniconda ou Miniforge) ou le module venv fourni avec Python.
### Option A : conda (environnement de référence)
```sh
# Créer l'environnement conda
conda create -n rl-deep -c conda-forge python=3.13 kivy numpy matplotlib pytorch
conda activate rl-deep

# vérifier
python -c "import kivy; print(kivy.__version__)"     # attendu : 2.3.2
python -c "import torch; print(torch.__version__)"
```
### Option B : venv (sans Anaconda)

<details><summary><strong>Instructions pour les environnements virtuels Python</strong></summary>

```sh
# Créer l'environnement pip
python3 -m venv .venv

# L'activer (selon l'os)
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows (CMD)
.venv\Scripts\Activate.ps1       # Windows (PowerShell)

# Installer les dépendances
python -m pip install --upgrade pip setuptools
python -m pip install "kivy[base]>=2.3.2" numpy matplotlib torch

# Vérifier les versions
python -c "import kivy, torch; print(kivy.__version__, torch.__version__)"
```
⚠️ Le dossier .venv/ est local et n'est pas versionné : chaque testeur crée le sien.

</details>

## Utiliser
```bash
cd labs/self_driving_car
python map.py
```
> Exécutez le **script entier**, pas des cellules isolées : Kivy démarre sa propre boucle d'événements.
### Interface
Contrôle | Action
---|---
Clic gauche + glissement | Dessiner du sable
`clear` | Effacer le sable et réinitialiser la grille
`save` | Sauvegarder le « cerveau » du réseau et afficher la courbe des scores
`load` | Recharger le dernier cerveau sauvegardé
### Scénario de validation
1. Lancer l'application : la voiture, avec ses trois capteurs colorés, se déplace de façon erratique.
2. Tracer une route en sable : la voiture ralentit en la traversant.
3. Cliquer sur `save` : le fichier de poids est créé et la courbe des récompenses moyennes s'affiche.
4. Relancer, cliquer sur `load` : l'agent reprend avec les poids sauvegardés.
## Structure du dossier
```text
labs/
└── self_driving_car/
    ├── ai.py        # Réseau de neurones et agent Dqn
    ├── map.py       # Simulation Kivy : Car, Game, MyPaintWidget, CarApp
    ├── car.kv       # Description graphique (nom lié à la classe CarApp)
    └── README.md    # Ce document
```
> Le fichier `.kv` doit porter le nom de l'application sans le suffixe `App` (`CarApp` → `car.kv`).
## Dépanner

<details><summary><strong>Symptômes courants et résolutions</strong></summary>

Symptôme | Cause probable | Résolution
---|---|---
`ModuleNotFoundError: kivy` | Mauvais interpréteur dans l'IDE | Sélectionner `.../envs/rl-deep/bin/python`
Fenêtre sans voiture | `car.kv` absent ou mal nommé | Renommer en `car.kv`, même dossier que `map.py`
Le sable disparaît aussitôt | `global first_update` manquant dans `init()` | Déclarer `first_update` comme global
Erreur dans `ai.py` (softmax / multinomial) | Incompatibilité de version PyTorch | Appliquer les trois adaptations de la section "Option B"
`IndexError` en bordure | Indices hors grille | Voir « Limites connues »
Clic droit crée un point rouge | Émulation multitouch | `Config.set('input', 'mouse', 'mouse,multitouch_on_demand')`

</details>

## Limites connues
* **Dessin non filtré.**  
`on_touch_down` ne vérifie pas le bouton de souris : un clic sur un bouton peut tracer du sable.
* **Mémoire.**  
Les listes `scores` et `sand_rates` croissent sans limite au fil de la simulation (60 valeurs/s pour `scores`).
* **Placement des boutons.**  
`pos=(parent.width, 0)` est évalué avant l'affichage définitif de la fenêtre, et la barre empiète sur le coin inférieur gauche du terrain.
* **Reproductibilité.**  
Aucune graine aléatoire n'est fixée (`random`, `numpy`, `torch`) : deux exécutions donnent des courbes différentes.
* **Micro-cycles périodiques et décalage de récompense.**  
Après stabilisation (à partir de ~20 000 pas jusqu'à ~73 000 pas sur le run de référence), la moyenne glissante conserve un léger ruban/micro-cycle autour de `-0,07` à `0 %` de sable ; de plus, `last_reward` est transmis à `brain.update()` au tick suivant, ce qui décale d'un pas l'attribution du crédit.