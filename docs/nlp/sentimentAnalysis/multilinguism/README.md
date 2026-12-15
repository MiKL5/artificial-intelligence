# **Le multilinguisme en NLP**<a href="https://github.com/MiKL5/artificial-intelligence/docs"><img src="../../../../assets/images/atomicAi.png" alt="L'intelligence artificielle" align="right" height="64px"></a>
Un modèle de langue multilingue est un réseau de neurones dont les paramètres sont appris sur des textes de plusieurs langues mélangés dans un même entraînement. Il partage ses paramètres et son vocabulaire entre toutes les langues. Cela permet le transfert interlingue : on affine le modèle sur une langue riche en données (souvent l'anglais), puis on l'utilise sur une autre, sans annotation supplémentaire.
-

## Pourquoi le multilinguisme compte

Une même idée se dit différemment d'une langue à l'autre. L'ironie, la politesse, l'intensité et la négation obéissent à des conventions propres à chaque langue. En analyse de sentiments, un lexique conçu pour l'anglais comme [VADER](../../tools/vader) ne se transpose pas tel quel au français. Un modèle multilingue offre un second moyen : apprendre des représentations partagées entre langues, plutôt que d'écrire un outil par langue.

Le transfert interlingue répond aussi au manque de données annotées. La plupart des langues disposent de peu de corpus étiquetés, et le multilingue permet d'en tirer parti à partir de langues mieux dotées.

## Principes techniques

### Représentations partagées

Un modèle comme [mBERT](../mbert) est pré-entraîné par **modélisation de langage masquée** sur des corpus monolingues concaténés. Aucune donnée parallèle (textes traduits) n'est exigée. Le modèle ne reçoit aucun marqueur de langue en entrée, ce qui est volontaire : cela rend possible le transfert *zero-shot*.

### Tokenisation partagée

Un seul vocabulaire de sous-mots sert toutes les langues (voir [la tokenisation](../../tokenization)). mBERT utilise un vocabulaire WordPiece partagé de 110 000 unités, pondéré pour sur-représenter les langues pauvres. Le chinois y est tokenisé quasiment caractère par caractère. [XLM-RoBERTa](../xlmroberta) s'appuie sur SentencePiece.

### Rééquilibrage des langues

Les corpus sont très inégaux. mBERT applique un lissage exponentiel avec un facteur S = 0,7. L'anglais est sous-échantillonné et l'islandais sur-échantillonné : l'anglais passe d'environ 1000 fois à environ 100 fois plus échantillonné que l'islandais.

### Transfert zero-shot

On affine le modèle sur une langue source, puis on l'évalue sur une langue cible jamais vue en fine-tuning. Le jeu de référence est **XNLI**, une version de MultiNLI dont les ensembles de validation et de test sont traduits par des humains en 15 langues.

## Les modèles de référence

Modèle | Langues | Données | Tokeniseur | Particularité
:-:|:-:|---|:-:|---
**[**BERT**](../bert)** <br>(Devlin et al., 2019) | Anglais | BooksCorpus et Wikipédia anglaise | WordPiece | Base bidirectionnelle
**[**RoBERTa**](../roberta)** <br>(Liu et al., 2019) | Anglais | Corpus plus large que BERT | BPE au niveau octet | BERT était sous-entraîné
**[**mBERT**](../mbert)** <br>(Google) | 104 (version *cased*) | Wikipédias | WordPiece partagé, 110 k | Premier modèle multilingue de la famille
**[**XLM-RoBERTa**](../xlmRoberta)** <br>(Conneau et al., 2020) | 100 | Plus de 2 To de CommonCrawl filtré | SentencePiece | Objectif RoBERTa appliqué à l'échelle multilingue
**[***CamemBERT***](../camembert)** <br>(Martin et al., 2020) | Français | Données web | SentencePiece | Monolingue, de référence pour le français

### RoBERTa

RoBERTa est une étude de réplication de BERT. Ses auteurs concluent que BERT était significativement sous-entraîné. Les changements sont : masquage dynamique, empaquetage de phrases, lots plus grands et tokeniseur BPE au niveau octet. Le modèle est **monolingue anglais**. Il est présenté ici car XLM-RoBERTa en reprend la recette.

### mBERT

mBERT est publié par Google en deux versions : *Multilingual Cased* (104 langues, recommandée, normalisation corrigée) et *Multilingual Uncased* (102 langues, déconseillée). Les deux ont 12 couches, 768 dimensions cachées, 12 têtes d'attention et environ 110 millions de paramètres. Les langues sont les 100 premières par taille de Wikipédia, auxquelles s'ajoutent le thaï et le mongol dans la version *cased*.

Les travaux de Pires et al. (2019) montrent que mBERT est étonnamment bon en transfert zero-shot, même entre écritures différentes. Le transfert est meilleur entre langues typologiquement proches, et les représentations présentent des déficiences systématiques pour certaines paires de langues.

### XLM-RoBERTa

XLM-RoBERTa (XLM-R) est un modèle masqué entraîné sur 100 langues avec plus de 2 To de CommonCrawl filtré. Les auteurs rapportent un gain par rapport à mBERT de +14,6 % de précision moyenne sur XNLI, de +13 % de F1 sur MLQA et de +2,4 % de F1 en NER. Le gain est marqué sur les langues pauvres : +15,7 % sur XNLI pour le swahili et +11,4 % pour l'ourdou, par rapport aux modèles XLM précédents. Il n'exige pas de tenseur de langue : il déduit la langue des identifiants d'entrée.

### CamemBERT

CamemBERT est un modèle monolingue français. Ses auteurs montrent que les données issues du web valent mieux que Wikipédia. Un jeu web de 4 Go donne des résultats équivalents à ceux de jeux de plus de 130 Go. Il atteint ou améliore l'état de l'art sur l'étiquetage morphosyntaxique, l'analyse en dépendances, la reconnaissance d'entités nommées et l'inférence en langage naturel.

## Multilingue ou monolingue ?

Google le dit sans ambiguïté pour mBERT : pour les langues riches en ressources, le modèle multilingue est un peu moins bon qu'un modèle monolingue. Sur XNLI, l'anglais passe de 84,2 (BERT monolingue) à 81,4 en zero-shot avec mBERT. En chinois, le modèle monolingue dépasse mBERT d'environ 3 points (77,2 contre 74,2).

Rust et al. (2021) nuancent : la qualité du **tokeniseur** compte autant que la quantité de données. Quand une langue est bien représentée dans le vocabulaire multilingue, l'écart avec un modèle monolingue devient négligeable. Remplacer le tokeniseur multilingue par un tokeniseur monolingue améliore presque toutes les tâches et langues testées.

Pour une tâche en français pur, un modèle monolingue comme [CamemBERT](../camembert) reste donc un candidat sérieux. Un modèle multilingue convient mieux quand le projet couvre plusieurs langues ou manque de données annotées dans la langue cible.

## Limites et risques

* La **malédiction du multilinguisme** : à capacité fixe, ajouter des langues dilue le modèle. XLM-R décrit un compromis entre transfert positif et dilution de capacité. Chang et al. (2023) trouvent qu'un peu de données multilingues aide les langues pauvres, mais qu'au-delà d'un certain volume cela nuit à toutes les langues.
* La **sous-représentation** : les langues rares sont mal segmentées et moins bien servies. Muller et al. (2021) montrent que l'écriture empêche parfois le transfert vers des langues absentes de mBERT, et que la translittération améliore nettement les résultats.
* La **normalisation destructrice** : la version *uncased* de mBERT supprime les accents. Google reconnaît qu'ils ont un sens dans certaines langues. Pour le français (« a » et « à », « sur » et « sûr »), préférez la version *cased*.
* Les **biais** : les corpus web et Wikipédia reflètent des déséquilibres culturels, de genre et géographiques. Un score moyen peut masquer de mauvaises performances sur une langue ou un dialecte.
* L'**évaluation** : un bon score en anglais ne garantit rien ailleurs. Évaluez sur la langue réelle de production, avec des annotateurs natifs.
* Le **coût environnemental** : un grand vocabulaire et un grand modèle augmentent le coût de calcul. Choisissez la plus petite variante suffisante (éco-conception).

## Cadre juridique et éthique

> Ces repères sont pédagogiques, pas un avis juridique.

**RGPD (règlement (UE) 2016/679)**
* Les corpus d'entraînement web peuvent contenir des données personnelles : appliquez minimisation, limitation des finalités et base légale (art. 5 et 6).
* Les données de commentaires utilisateurs peuvent révéler des opinions ou la santé (catégories particulières, art. 9). Une analyse de sentiments sur des avis peut donc être sensible.
* Une analyse d'impact (AIPD, art. 35) peut être requise pour un traitement à grande échelle.

**Règlement (UE) 2024/1689 (AI Act)**
* Selon l'usage, un système d'analyse de sentiments ou d'émotions peut relever d'obligations de transparence, voire de pratiques encadrées ou interdites (reconnaissance des émotions au travail ou à l'école notamment). Qualifiez le cas d'usage avant le déploiement.
* Les exigences de gouvernance des données et de représentativité s'appliquent aux systèmes à haut risque.
* Les obligations entrent en application par étapes : vérifiez le calendrier en vigueur, car des aménagements sont en discussion.

⚠️ **Droit français** : la loi Toubon (loi n° 94-665 du 4 août 1994) impose l'usage du français dans certaines informations destinées aux consommateurs. Cela concerne une interface ou une réponse générée par un système multilingue.

⚠️ **Licences** : vérifiez la licence de chaque modèle et de chaque corpus avant tout usage commercial.

## Exemple minimal

<details><summary>Comparer la tokenisation de mBERT et de XLM-RoBERTa (code non exécuté ici)</summary>

```python
from transformers import AutoTokenizer

phrases = [
    "Ce film est vraiment excellent.",
    "This film is truly excellent.",
    "この映画は本当に素晴らしい。",
]

for nom in ("bert-base-multilingual-cased", "xlm-roberta-base"):
    tok = AutoTokenizer.from_pretrained(nom)
    for p in phrases:
        print(nom, len(tok.tokenize(p)), tok.tokenize(p))
```

Comparer le nombre de sous-mots par phrase donne une mesure de la qualité de segmentation par langue.

</details>

___
## Glossaire

Terme | Définition
--:|---
Zero-shot | Évaluation sur une tâche ou une langue sans exemple d'entraînement correspondant
Transfert interlingue | Réutilisation d'un apprentissage d'une langue vers une autre
Langue pauvre | Langue disposant de peu de données numériques
WordPiece | Algorithme de tokenisation en sous-mots, utilisé par BERT et mBERT
SentencePiece | Bibliothèque de tokenisation en sous-mots indépendante de la langue
XNLI | Jeu d'inférence en langage naturel en 15 langues
Malédiction du multilinguisme | Perte de performance liée à l'ajout de langues à capacité constante
___
## Références

**Documentation technique**
* [Google Research, _BERT multilingual_](https://github.com/google-research/bert/blob/master/multilingual.md)
* [Hugging Face, _XLM-RoBERTa_](https://huggingface.co/docs/transformers/model_doc/xlm-roberta)
* [Hugging Face, _RoBERTa_](https://huggingface.co/docs/transformers/model_doc/roberta)
* [IBM Think, _Qu'est-ce que la tokenisation ?_](https://www.ibm.com/fr-fr/think/topics/tokenization)
* [IBM Think, _What is NLP?_](https://www.ibm.com/think/topics/natural-language-processing)
* [IBM, _Tokenization and Word Segmentation_ (Watson NLP)](https://www.ibm.com/docs/en/watson-libraries?topic=tasks-tokenization-word-segmentation)
* [Red Hat, _What are large language models?_](https://www.redhat.com/en/topics/ai/what-are-large-language-models)
* [Anthropic, _Prise en charge multilingue_ (Claude Platform Docs)](https://platform.claude.com/docs/fr/build-with-claude/multilingual-support)

**Articles scientifiques**
* Devlin et al., [_BERT: Pre-training of Deep Bidirectional Transformers_](https://arxiv.org/abs/1810.04805), 2019.
* Liu et al., [_RoBERTa: A Robustly Optimized BERT Pretraining Approach_](https://arxiv.org/abs/1907.11692), 2019.
* Pires, Schlinger, Garrette, [_How multilingual is Multilingual BERT?_](https://arxiv.org/abs/1906.01502), ACL 2019.
* Conneau et al., [_Unsupervised Cross-lingual Representation Learning at Scale_](https://arxiv.org/abs/1911.02116), ACL 2020.
* Martin et al., [_CamemBERT: a Tasty French Language Model_](https://arxiv.org/abs/1911.03894), ACL 2020.
* Rust et al., [_How Good is Your Tokenizer?_](https://arxiv.org/abs/2012.15613), ACL 2021.
* Muller et al., [_When Being Unseen from mBERT is just the Beginning_](https://arxiv.org/abs/2010.12858), NAACL 2021.
* Chang et al., [_When Is Multilinguality a Curse?_](https://arxiv.org/abs/2311.09205), 2023.
* Conneau et al., [_XNLI: Evaluating Cross-lingual Sentence Representations_](https://arxiv.org/abs/1809.05053), EMNLP 2018.

**Textes juridiques**
* [Règlement (UE) 2016/679 (RGPD)](https://eur-lex.europa.eu/eli/reg/2016/679/oj)
* [Règlement (UE) 2024/1689 (AI Act)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)
* [Loi n° 94-665 du 4 août 1994 (loi Toubon)](https://www.legifrance.gouv.fr/loda/id/JORFTEXT000005616741)