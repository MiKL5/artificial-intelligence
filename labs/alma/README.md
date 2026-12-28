# ALMA — Agent Local Minimaliste et Auditable<a href="https://github.com/mikl5/"><img src="../../assets/images/icon.webp" alt="L'intelligence artificielle" align="right" height="64"></a>
<div align="center">

![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=yellow)
&nbsp; ![Stdlib](https://img.shields.io/badge/Dependencies-stdlib%20only-2E7D32)
&nbsp; [![Tests](https://github.com/MiKL5/artificial-intelligence/actions/workflows/alma-tests.yml/badge.svg?branch=main)](https://github.com/MiKL5/artificial-intelligence/actions/workflows/alma-tests.yml)
&nbsp; ![Privacy](https://img.shields.io/badge/Donn%C3%A9es-hors%20ligne%20%7C%20aucun%20transfert-00695C)
&nbsp; ![Status](https://img.shields.io/badge/status-learning%20lab-informational)

</div>

**ALMA** (*Agent Local Minimaliste et Auditable*) est l'implémentation d'un **agent à boucle d'appel d'outils** (*tool-calling loop*), entièrement déterministe, sans dépendance externe, ni appel réseau, ni clé d'API.

L'objectif pédagogique est de décortiquer le cœur mécanique d'un agent IA — la **boucle d'appel d'outils** (**modèle → décision structurée → exécution d'outil → observation → réponse finale**) — en combinant une calculatrice AST sécurisée, une recherche documentaire locale (mini-RAG sur un dossier Markdown `docs/` découplé du dépôt) et un mode `--trace` pour observer chaque étape.

> Le fonctionnement hors ligne évite tout transfert de données vers un tiers, mais ne vaut pas, à lui seul, conformité au RGPD : celle-ci dépend de la finalité, de la base légale et des données effectivement traitées.

**Sommaire** : [Démarrage rapide](#démarrage-rapide) · [Fonctionnement](#fonctionnement) · [Installer](#installer) · [Utiliser](#utiliser) · [Tester](#tester) · [Limites connues](#limites-connues-et-pistes-dévolution)

## Démarrage rapide
```bash
conda activate rl-deep
cd labs/alma
python main.py --demo                              # -> Le résultat est 216
python main.py --trace "57 fois treize"            # boucle étape par étape
python -m unittest discover -s tests -t . -v       # suite de tests
```

## Fonctionnement
### Architecture
```mermaid
flowchart LR
    U["Utilisateur / CLI<br/>main.py (--trace)"] -->|"tâche (str)"| A["Boucle d'appel d'outils<br/>run_agent() — agent.py"]
    A -->|"copie défensive de messages"| L["Modèle (Protocol LLM)<br/>FakeLLM — llm.py + nlp.py"]
    L -->|"JSON structuré"| V{"Validation<br/>JSON + action"}
    V -->|"action = final"| R["Réponse finale (str)"]
    V -->|"action = tool"| G{"Outil autorisé<br/>dans tools ?"}
    G -->|"oui"| T["Exécution isolée<br/>calculator (tools.py)<br/>search_docs (docs_store.py)"]
    G -->|"non"| E["Erreur contrôlée"]
    V -->|"invalide / > MAX_STEPS"| E
    T -->|"ajout assistant + tool"| A
```
À chaque itération (dans la limite de `MAX_STEPS = 5` par défaut), `run_agent()` :

1. transmet une copie défensive de l'historique `messages` à `llm.complete(...)` ;
2. vérifie que la sortie brute est une chaîne JSON représentant un objet (`dict`) ;
3. renvoie la réponse si `action == "final"`, ou exécute l'outil demandé si `action == "tool"` et qu'il figure dans la liste blanche `tools` ;
4. journalise l'étape si `trace` (`--trace`) est actif, puis enrichit l'historique (`assistant` + `tool`) avant le tour suivant.

<details>
<summary><strong>Protocole d'échange (contrat <code>LLM</code>)</strong></summary>

Tout modèle compatible implémente le protocole `LLM` défini dans [agent.py](agent.py) (`complete(self, messages: list[dict[str, str]]) -> str`) et renvoie l'un des deux objets JSON suivants :

Action | Format JSON attendu | Effet dans `run_agent()`
---|---|---
Appel d'outil | `{"action": "tool", "name": "calculator", "input": "12 * 18"}` | Vérifie `name`, exécute l'outil et ajoute les messages `assistant` + `tool` à l'historique
Réponse finale | `{"action": "final", "answer": "Le résultat est 216"}` | Termine la boucle et retourne `answer` (`""` si `null` ou absent)

Messages stockés dans l'historique `messages` :

Rôle | Clés | Description
---|---|---
`user` | `role`, `content` | Tâche initiale soumise à l'agent
`assistant` | `role`, `content` | Réponse JSON brute produite par le modèle
`tool` | `role`, `name`, `content` | Sortie textuelle retournée par l'outil exécuté

</details>

### Outils exposés
Outil | Signature | Rôle
---|---|---
`calculator` | `calculator(expression: str) -> str` | Évalue une expression arithmétique via `ast.parse(..., mode="eval")`, sans jamais appeler `eval()`
`search_docs` | `search_docs(query: str) -> str` | Recherche pondérée, insensible aux accents et tolérante aux fautes, dans un dossier Markdown local

<details>
<summary><strong>Garde-fous et comportement détaillés des outils</strong></summary>

* **`calculator`** : évalue `+`, `-`, `*`, `/`, `//`, `%`, puissance bornée `**`, division euclidienne `divmod(a, b)`, signes unaires, parenthèses et fonctions sûres (`sqrt`, `abs`, `round`, `factorial`). Bloque les expressions `> 200` caractères, la profondeur AST `> 100`, les exposants et factorielles `> 100`, les valeurs `> 10^100`, les booléens, les appels hors liste blanche, la division par zéro et les résultats non finis (`inf`, `nan`).
* **`search_docs`** : indexe un dossier Markdown via [docs_store.py](docs_store.py). Le dossier est résolu dans l'ordre : `--docs-dir` / argument → `ALMA_DOCS_DIR` → `./docs` local puis parents jusqu'à la racine Git. Le scoring est pondéré (titre, chemin camelCase découpé, mini-IDF sur le corps). Il affiche les **3 premières lignes du premier paragraphe hors titres** et le **lien direct rendu** (détecté depuis `.git` ou `ALMA_DOCS_URL` / `--docs-url`, ou chemin relatif hors Git), sans extension `.md` ni URL codée en dur.

</details>

<details>
<summary><strong>Routage déterministe de <code>FakeLLM</code></strong></summary>

Le modèle simulé [llm.py](llm.py), appuyé par [nlp.py](nlp.py), applique quatre règles dans un ordre strict :

1. **Retour d'outil (`role == "tool"`)** : renvoie directement la réponse pour `search_docs` ou en cas d'erreur / absence de résultat ; formate `"Le résultat est <contenu>"` pour `calculator`.
2. **Recherche documentaire (`docs`)** : reconnaît `docs: <mots-clés>`, `docs <mots-clés>` (et variantes/fautes comme `doc:`, `dosc:`, `documentation`), ainsi que `docs` seul pour lister les rubriques de `docs/`.
3. **Calcul en chiffres ou en français** : traduit les nombres en lettres (`deux plus trois`, `57 fois treize`, `trois virgule zéro cinq`), les opérateurs en mots (`+` / `plus` / `et` / `&`, `*` / `fois` / `multiplier`, divisions euclidiennes, puissances, racines, factorielles) et leurs fautes courantes (`foix`, `traize`, `divison euclidiene`, `puisance`, `rassine care`), puis extrait en temps linéaire `O(n)` l'expression avant d'appeler `calculator`.
4. **Repli explicite** : si aucune règle ne correspond (ou si `messages` est vide), indique qu'il ne sait pas traiter la demande **et rappelle ses capacités** (`describe_capabilities()`).

</details>

<details>
<summary><strong>Choix de conception, sécurité et conformité</strong></summary>

* **Zéro `eval()` / `exec()`.** La calculatrice parcourt uniquement une liste blanche stricte de nœuds AST (`Expression`, `Constant` `int`/`float` hors `bool`, `BinOp`, `UnaryOp`, et `Call` limité à `sqrt`, `abs`, `round`, `factorial`, plus `divmod` au premier niveau).
* **Protection contre le déni de service.** Longueur bornée (`MAX_EXPRESSION_LENGTH = 200`), profondeur d'arbre bornée (`MAX_AST_DEPTH = 100`), exposants et factorielles bornés (`100`), amplitude maximale `10^100`, rejet des valeurs non finies (`math.isfinite`) et extraction arithmétique linéaire (anti-ReDoS).
* **Mini-RAG local et projet isolable.** Aucune donnée ni URL GitHub n'est codée en dur : le dossier documentaire et l'URL de base se configurent par options CLI (`--docs-dir`, `--docs-url`), variables d'environnement (`ALMA_DOCS_DIR`, `ALMA_DOCS_URL`) ou auto-détection locale (`.git/config` + `.git/HEAD`), avec normalisation Unicode NFC et protection contre les faux positifs d'acronymes courts (`llm` ne correspond pas à `bellman`, `knn` ne correspond pas à `rnn`).
* **Observabilité (`--trace`).** Le callback `trace` de `run_agent()` expose chaque décision du modèle et chaque sortie d'outil sans polluer la logique métier.
* **Confidentialité et conformité.** `run_agent(task, llm, *, tools=..., max_steps=..., trace=...)` permet de substituer `FakeLLM` par un adaptateur LLM local tout en gardant un traitement hors ligne, sans transfert vers un tiers. Ce choix réduit les risques, mais la conformité au RGPD dépend de la finalité, de la base légale et des données traitées.

</details>

## Installer
### Prérequis
* **Python 3.13 ou supérieur** (testé sous Python 3.13 dans l'environnement Conda `rl-deep`).
* **Aucune dépendance tierce** : bibliothèque standard uniquement. Aucune étape `pip install` n'est nécessaire.

<details>
<summary><strong>Modules de la bibliothèque standard utilisés</strong></summary>

`ast`, `dataclasses`, `functools`, `json`, `math`, `operator`, `os`, `pathlib`, `re`, `sys`, `textwrap`, `unicodedata`, `unittest`, `urllib.parse`.

</details>

### Environnement du dépôt
```bash
conda activate rl-deep
python --version
```
## Utiliser
### Mode interactif (par défaut)
Lancé sans tâche (ou avec `-i` / `--interactive`), [main.py](main.py) annonce ses capacités, exécute vos demandes et propose de lire la suite des fiches `docs/` directement dans la console ou via le lien direct :
```bash
python3 labs/alma/main.py
# Ou avec la trace de la boucle d'appel d'outils activée dès le départ :
python3 labs/alma/main.py --trace
# Ou sur un dossier documentaire autonome :
python3 labs/alma/main.py --docs-dir ./mes-docs --docs-url https://docs.exemple.fr
```

<details><summary><strong>Exemple de session interactive complète</strong></summary>

```text
Hello ! Je suis Alma (tapez « aide », « trace » pour activer/couper le détail de la boucle d'appel d'outils, ou « quitter »).
Voici ce que je sais faire :
➜ Calculs (en chiffres ou en français, avec tolérance aux fautes courantes) : addition (+, plus, et, &), soustraction (-, moins), multiplication (*, fois, multiplier),
division (/), division euclidienne, quotient entier (//), reste / modulo (%), puissance (^, **, carré, cube), racine carrée, valeur absolue et factorielle.
➜ Interroger la documentation locale (dossier docs/) : « docs: <mots-clés> », « docs <mots-clés> » (e.g. « docs: knn ») ou « docs » pour lister les rubriques.

Alma ➜ Que puis-je faire ?
Vous ➜ docs: knn
Alma ➜ [1] L'algorithme des KNN
L'algorithme des K plus proches voisins (K-Nearest Neighbors, KNN) est un estimateur non
paramétrique, à apprentissage paresseux (lazy learning), proposé dans sa forme initiale
par Fix & Hodges en 1951. Il appartient à la famille des méthodes d'apprentissage par…
Lire la suite : https://github.com/MiKL5/artificial-intelligence/tree/main/docs/algo/unsupervisedLearningAlgorithms/knn

Souhaitez-vous en lire plus ? Tapez « lire plus » ou ouvrez le lien direct ci-dessus.

Alma ➜ Autre chose ? (ou « quitter »)
Vous ➜ lire plus
Alma ➜
=== L'algorithme des KNN ===
...
Lien direct : https://github.com/MiKL5/artificial-intelligence/tree/main/docs/algo/unsupervisedLearningAlgorithms/knn

Alma ➜ Autre chose ? (ou « quitter »)
Vous ➜ trace
Alma ➜ Mode trace activé.

Alma ➜ Autre chose ? (ou « quitter »)
Vous ➜ 8 fois 9
  [Step 1] LLM -> tool: calculator('8 * 9')
  [Step 1] Tool calculator -> '72'
  [Step 2] LLM -> final (Le résultat est 72)
Alma ➜ Le résultat est 72

Alma ➜ Autre chose ? (ou « quitter »)
Vous ➜ à bientôt
Alma ➜ Au revoir !
```

Commandes interactives intégrées : `aide` / `help` / `?`, `trace` / `verbose` (bascule), `lire plus` / `lire 1` / `lire 2` / `suite` (après une recherche `docs`), `quitter` / `quit` / `exit` / `q` / `stop` / `salut` / `bye` / `chao` / `ciao` / `à bientôt` / `au revoir` (ou `Ctrl+C` / `Ctrl+D`).

</details>

### En commande unique (ligne de commande)
```bash
python main.py --trace "9 fois 9"                # trace étape par étape
python main.py "division euclidienne de 9 par 8"
python main.py "docs: llm"                       # recherche documentaire
python main.py --help                            # aide
```

<details><summary><strong>Tous les exemples de ligne de commande</strong></summary>

```bash
# Mode trace étape par étape (boucle d'appel d'outils)
python main.py --trace "57 fois treize"
# -> [Step 1] LLM -> tool: calculator('57 * 13')
# -> [Step 1] Tool calculator -> '741'
# -> [Step 2] LLM -> final (Le résultat est 741)
# -> Le résultat est 741

# Tâche de démonstration par défaut ("Combien font 12 * 18 ?")
python main.py --demo
# -> Le résultat est 216

# Calculs en chiffres, en français, avec fautes courantes ou division euclidienne
python main.py "2 plus 3"
# -> Le résultat est 5

python main.py "2 et 2"
# -> Le résultat est 4

python main.py "4&4"
# -> Le résultat est 8

python main.py "57 multiplier treize"
# -> Le résultat est 741

python main.py "cinquante sept foix traize"
# -> Le résultat est 741

python main.py "division euclidienne de 57 par 13"
# -> Le résultat est quotient = 4, reste = 5 (57 = 13 × 4 + 5)

python main.py -5 + 2
# -> Le résultat est -3

# Recherche dans la documentation locale (dossier docs/)
python main.py "docs: llm"
python main.py "docs: neuronne"
python main.py "docs"

# Demande hors périmètre (rappelle les capacités)
python main.py "Bonjour"

# Aide
python main.py --help
```

> Les nombres négatifs en tête d'arguments (comme `-5 + 2`) sont préservés : seuls les drapeaux reconnus (`-i`/`--interactive`, `-v`/`--trace`/`--verbose`, `--docs-dir`, `--docs-url`, `--demo`, `-h`/`--help`) sont interprétés comme des options.

</details><details><summary><strong>Utiliser ALMA comme module Python (outil ou modèle personnalisé)</strong></summary>

Depuis `labs/alma/` :
```python
import json
from agent import run_agent


class CustomLLM:
    def complete(self, messages: list[dict[str, str]]) -> str:
        if messages[-1]["role"] == "tool":
            return json.dumps({"action": "final", "answer": messages[-1]["content"]})
        return json.dumps({"action": "tool", "name": "upper", "input": messages[-1]["content"]})


reponse = run_agent(
    "bonjour",
    CustomLLM(),
    tools={"upper": str.upper},
    max_steps=3,
    trace=print,
)
print(reponse)  # -> BONJOUR
```

</details><details><summary><strong>Lancer ALMA dans PyCharm</strong></summary>

Ouvrez [main.py](main.py) et cliquez sur la flèche verte **Run** (ou `⌃R` sur macOS) : la session interactive démarre dans la console *Run*. Pour une commande ponctuelle ou la trace dès le lancement, renseignez **Parameters** dans *Run → Edit Configurations...* (ex. `--trace "docs: knn"`).

</details>

## Tester
La suite est **hermétique** : elle s'exécute sur des fiches temporaires, sans dépendre du dépôt parent ni de `sys.path.insert`. L'état courant est affiché par le badge *Tests* en tête de ce fichier.
```bash
cd labs/alma
python -m unittest discover -s tests -t . -v
```

<details><summary><strong>Périmètre couvert, autres exécuteurs et éditeurs</strong></summary>

Fichier | Périmètre couvert
---|---
[tests/test_tools.py](tests/test_tools.py) | Calculatrice AST (`+`, `-`, `*`, `/`, `//`, `%`, `divmod`, `**` borné, `sqrt`, `abs`, `round`, `factorial`, sécurité), moteur `docs_store` hermétique (extrait 3 lignes hors titres, lien direct sans `.md`, encodage NFC, découplage `ALMA_DOCS_DIR` / `ALMA_DOCS_URL` / `.git`, tolérance aux fautes)
[tests/test_agent.py](tests/test_agent.py) | Calculs français/fautes/Unicode/`et`/`&`/`multiplier`, divisions euclidiennes, commande `docs` hermétique et suppression de `note`, rappel des capacités, mode `--trace` (nominal + erreurs), copie défensive, anti-ReDoS, options `--docs-dir` / `--docs-url` et mode interactif ALMA (`lire plus`, `lire N`, `trace`, sorties conviviales)

**Depuis la racine du dépôt**
```bash
python -m unittest discover -s labs/alma/tests -t labs/alma -v
conda run -n rl-deep python -m unittest discover -s labs/alma/tests -t labs/alma -v
```
**`pytest`** (si installé dans votre environnement)
```bash
cd labs/alma && pytest -v
# ou depuis la racine :
pytest labs/alma -v
```
**Éditeurs et CI**
* **PyCharm** : clic droit sur `labs/alma` → *Mark Directory as → Sources Root*, puis clic droit sur `labs/alma/tests` → **Run 'Python tests in tests'** (ou `⌃⇧R` dans [tests/test_agent.py](tests/test_agent.py) / [tests/test_tools.py](tests/test_tools.py)).
* **VS Code** : panneau **Testing** → *Configure Python Tests* → `unittest` → `labs/alma/tests` → `test_*.py` (avec `labs/alma` dans `PYTHONPATH`).
* **GitHub Actions** : automatisé dans [.github/workflows/alma-tests.yml](../../.github/workflows/alma-tests.yml) (`python -m unittest discover -s tests -t . -v`).

</details><details><summary><strong>Structure du dossier</strong></summary>

```text
labs/
└── alma/
    ├── .gitignore
    ├── README.md
    ├── agent.py               # Boucle d'appel d'outils run_agent(), protocole LLM et trace
    ├── docs_store.py          # Indexation et recherche locale découplée
    ├── llm.py                 # FakeLLM déterministe et rappel des capacités
    ├── main.py                # CLI (--trace, --docs-dir, --demo) et session interactive ALMA
    ├── nlp.py                 # Nombres/opérateurs français, fautes courantes et parse_docs_intent
    ├── tools.py               # Registre TOOLS (calculator AST, search_docs) et capacités
    └── tests/
        ├── __init__.py        # Active la découverte automatique par unittest discover
        ├── test_agent.py      # Tests hermétiques : boucle d'appel d'outils, trace, docs, CLI
        └── test_tools.py      # Tests hermétiques : calculatrice AST et docs_store découplé
```

</details>

## Dépanner

<details><summary><strong>Symptômes courants et résolutions</strong></summary>

Symptôme | Cause probable | Résolution
---|---|---
`ModuleNotFoundError: No module named 'agent'` | Option `-t` oubliée hors du dossier `labs/alma` | Lancer `python -m unittest discover -s tests -t .` depuis `labs/alma` (ou `-t labs/alma` depuis la racine)
`command not found: pytest` | Environnement `rl-deep` sans `pytest` | Utiliser `python -m unittest discover -s tests -t . -v` ou installer `pytest`
Imports soulignés en rouge dans PyCharm | `labs/alma` non marqué comme dossier source | Clic droit sur `labs/alma` → *Mark Directory as → Sources Root*
`TypeError` sur les annotations d'union (PEP 604) | Version de Python antérieure à 3.10 | Utiliser Python 3.10+ (ex. `conda activate rl-deep`)
`Erreur : résultat hors limites.` sur `9**9**9` | Les exposants et factorielles sont bornés à `100` (anti-DoS) | Utiliser des exposants raisonnables (ex. `2 ** 8` ou `2^8`)

</details>

## Limites connues et pistes d'évolution
* **Modèle déterministe.** `FakeLLM` repose sur des règles explicites et n'enchaîne pas spontanément plusieurs outils sur une même requête ; il sert de doublure testable avant de brancher un vrai LLM.
* **Heuristique arithmétique.** Une date isolée au format `2026-12-28` contient des `-` entre des chiffres et est interprétée comme une soustraction par `FakeLLM`.
* **Précision flottante IEEE 754.** `calculator` utilise les flottants natifs (`0.1 + 0.2` → `0.30000000000000004`) ; pour un usage financier, utiliser `decimal.Decimal`.
* **Évolutions naturelles.** Brancher un adaptateur LLM local (ex. Ollama via `urllib.request`) conforme au protocole `LLM`, et enrichir la recherche documentaire par embeddings locaux.
