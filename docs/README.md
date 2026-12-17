# **L'intelligence artificielle**<a href="https://github.com/MiKL5/artificial-intelligence"><img src="../assets/images/icon.webp" alt="Icône de l'intelligence artificielle" align="right" width="64"></a>

> **Comment les modèles computationnels estiment-ils des fonctions, effectuent-ils des inférences et sélectionnent-ils des actions ?**

Base de connaissances sur l'IA<!-- : fondements théoriques, architectures d'apprentissage, algorithmes, systèmes génératifs, bases vectorielles, éthique et métiers associés-->.
___
## Parcours rapide par objectif
* **Comprendre les bases** : &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;  &nbsp; [Définition](basics/define) · [Algorithme simple vs IA](basics/aiOrNotAi) · [Taxonomie](basics/taxonomy) · [4 phases de développement](basics/aiDevelopmentPeriods)
* **Maîtriser l'apprentissage** : &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Machine Learning](machineLearning/definition) · [Réseaux de neurones](artificialNeuralNetwork/WhatsDeepLearning) · [Apprentissage par renforcement](reinforcementLearning)
* **Explorer les systèmes récents** : [IA générative](basics/howConversationalGenerativeAiWorks) · [LLM](generativeAi/llm) · [Bases vectorielles](vectorDB/def)
* **Évaluer, encadrer et s'orienter** : [Éthique](ethics) · [Privacy by design](basics/privacyByDesign) · [Métiers de la Data](jobs/data) · [Métiers de l'IA](jobs/AI)

---

## 🧭 Fondations et paradigmes
* **Concepts & histoire** : &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Définition](basics/define) · [Algorithme vs IA](basics/aiOrNotAi) · [Concepts de base](basics/basicConcepts) · [Taxonomie](basics/taxonomy) · [Domaines connexes](basics/relatedFields) · [Philosophie](basics/philosophy) · [Histoire](basics/history) · [Hivers de l'IA](basics/winters)
* **Vagues & niveaux** : &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Vagues de l'IA](basics/waves) ([1](basics/waves/1), [2](basics/waves/2), [3](basics/waves/3), [4](basics/waves/4)) · [4 phases](basics/aiDevelopmentPeriods) · [IA étroite](basics/weakAI) · [AGI](basics/agi) · [ASI](basics/asi)
* **Approches & architectures** : [Symbolique](basics/sai) · [Connexionniste](basics/cai) · [Neurosymbolique](nesy) · [Hybride](basics/hai) · [Multimodale](basics/mai) · [Hybride vs multimodale](basics/haiVsMai) · [Data mining](other/dataMining)

## 🤖 Apprentissage automatique, neuronal et par renforcement
* **Machine Learning** : [Définition](machineLearning/definition) · [Objectif](machineLearning/goal) · [Types d'apprentissages](machineLearning/typesOfLearning) · [Modèles](machineLearning/models) · [Biais](machineLearning/bias)
* **Réseaux de neurones & séquences** : [Deep Learning](artificialNeuralNetwork/WhatsDeepLearning) · [Neurone](artificialNeuralNetwork/Neuron) · [Activation](artificialNeuralNetwork/activationFunction) · [Fonctionnement des ANN](artificialNeuralNetwork/HowANNswork) · [Apprentissage des ANN](artificialNeuralNetwork/HowANNsLearn) · [CNN](cnn) · [RNN](rnn) ([LSTM](rnn/LSTM), [GRU](rnn/GRU)) · [Seq2Seq](seq2Seq) ([Transformers](seq2Seq/transformers))
* **Apprentissage par renforcement & Deep RL** : [Fondamentaux RL](reinforcementLearning) · [Équation de Bellman](bellmanEquation) · [MDP](processusDeDecisionMarkoviens) · [Stratégie vs plan](strategieVsPlan) · [Pénalité de vie](penaliteDeVie) · [Q-Learning](q-learningIntuition) ([Différence temporelle](timeDifference), [Visualisation](q-learningVisualisation)) · [Deep Q-Learning](deep_Q-Learning_intuition/ccm) ([Experience Replay](deep_Q-Learning_intuition/experienceReplay)) · [Conv Deep Q-Learning](convolutional_Deep_Q-learning/Intuition) ([Eligibility Trace](convolutional_Deep_Q-learning/eligibilityTrace))

## ⚙️ Algorithmes
* **Optimisation & apprentissage** : [Gradient](artificialNeuralNetwork/gradientAlgorithm) · [Gradient stochastique](artificialNeuralNetwork/stochasticGradientAlgorithm) · [Rétropropagation](artificialNeuralNetwork/Retropropagation) · [KNN](algo/unsupervisedLearningAlgorithms/knn) · [Clustering](algo/unsupervisedLearningAlgorithms/clustering) · [Dictionnaires](algo/introDl) · [Dictionary learning vs Online dictionary learning](algo/dlVsOdl) · [Échantillonnage de Thompson](algo/reinforcement/thompsonSampling)
* **Recherche & graphes** : [Recherche et planification](https://github.com/MiKL5/DataScience/tree/master/algo/ResearchAndPlanningProblems) · [Recherche (déf.)](https://github.com/MiKL5/DataScience/tree/master/algo/search) · [A*](https://github.com/MiKL5/DataScience/tree/master/algo/a) · [Recherche tabou](https://github.com/MiKL5/DataScience/tree/master/algo/tabou) · [Prim](https://github.com/MiKL5/DataScience/tree/master/algo/prim) · [Recherche hybride](https://github.com/MiKL5/DataScience/tree/master/algo/hybride) · [Parcours (déf.)](https://github.com/MiKL5/DataScience/tree/master/algo/path) · [DFS](https://github.com/MiKL5/DataScience/tree/master/algo/dfs) · [BFS](https://github.com/MiKL5/DataScience/tree/master/algo/bfs) · [Dijkstra](https://github.com/MiKL5/DataScience/tree/master/algo/Dijkstra) · [Tri topologique](https://github.com/MiKL5/DataScience/tree/master/algo/topologicalSort) · [Kahn](https://github.com/MiKL5/DataScience/tree/master/algo/Kahn) · [Tarjan](https://github.com/MiKL5/DataScience/tree/master/algo/tarjan) · [Bellman-Ford](https://github.com/MiKL5/DataScience/tree/master/algo/bF) · [Kruskal](https://github.com/MiKL5/DataScience/tree/master/algo/kruskal) · [Kahn vs Tarjan](https://github.com/MiKL5/DataScience/tree/master/algo/tarjan)

## 🎨 IA générative et bases vectorielles
* **IA générative** : [Fonctionnement conversationnel](basics/howConversationalGenerativeAiWorks) · [LLM](generativeAi/llm) · [MLLM](generativeAi/llm/mllm) · [Token](generativeAi/token) · [Fenêtre contextuelle](generativeAi/contextWindow) · [Fine-tuning](generativeAi/fineTuning) · [Confabulation (hallucination)](generativeAi/confabulation)
* **Bases vectorielles** : [Définition](vectorDB/def) · [Vecteurs, embeddings et dimensionnalité](vectorDB/embeddings)

<div align="center"><a href="#-ia-générative-et-bases-vectorielles"><img src="../assets/images/vectordb.webp" alt="Visualisation d'espaces vectoriels et de graphes" width="60%"></a></div>

## ⚖️ Éthique, évaluation et gouvernance
* **Principes & risques** : [Éthique](ethics) · [Craintes](basics/fears) · [Gestion des risques](basics/riskManagement) · [Ethic by design](ethics/ethicByDesign) · [Privacy by design](basics/privacyByDesign) · [Privacy by default](basics/privacyByDefault) · [Non-discrimination](algo/EthicalNon-discriminationPrinciples) · [Défis en santé](ethics/challenges/health)
* **États, cognition & benchmarks** : [Semi-stateful](ethics/semiStateful) · [Stateful](ethics/stateful) · [Stateless](ethics/stateless) · [Effet Eliza](ethics/eliza) · [Chambre chinoise](ethics/chineseRoom) · [Paréidolie et IA](algo/perception/pareidolie) · [Turing](ethics/benchmarks/turing) · [MIST](ethics/benchmarks/mist) · [Tests alternatifs](ethics/benchmarks/alternativeTests) · [GLUE](ethics/benchmarks/glue) · [Autres benchmarks](ethics/benchmarks/othersBenchmarks) · [SuperGLUE](ethics/benchmarks/superGlue)

<div align="center"><a href="#-éthique-évaluation-et-gouvernance"><img src="../assets/images/ethic.webp" alt="Équilibre entre cognition humaine et système artificiel" width="60%"></a></div>

## 👥 Métiers, outils et domaines transverses
* **Carrières & outillage** : [Langages et frameworks](basics/languagesAndFrameworks) · [Métiers de la Data](jobs/data) · [Rôles Data](jobs/data/roles) · [Métiers de l'IA](jobs/AI) · [Métiers transverses](jobs/cross)
* **Sujets connexes** : &nbsp; &nbsp; &nbsp; &nbsp; [Big Data](other/bigData) · [Prompt engineering](other/promptEngineering) · [Business Intelligence](other/bi) · [Taxonomie BI](https://github.com/MiKL5/Business_Intelligence/tree/master/docs/taxonomy) · [BI vs Data Stewarding](other/DSvsBI) · [Data stewarding](other/dataStewarding) · [Quality monitoring](other/qualityMonitoring) · [Informatique quantique](other/qc) · [Métavers](other/metavers) · [Marketing digital](other/md) · [Copywriting](other/c) · [Robotique](https://github.com/MiKL5/robotics)