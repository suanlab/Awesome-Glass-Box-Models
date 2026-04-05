# Awesome Glass-Box Models [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> A curated list of papers, libraries, and resources for **glass-box models** — machine learning models that are inherently interpretable by design, not explained post-hoc.

Glass-box models provide transparency through their structure: you can inspect *how* they make predictions, not just *what* they predict. This distinguishes them from post-hoc explanation methods like SHAP or LIME applied to black-box models.

---

## Contents

- [Foundational Reading](#foundational-reading)
- [Classical Statistical Models](#classical-statistical-models)
  - [Linear and Logistic Models](#linear-and-logistic-models)
  - [Scoring Systems](#scoring-systems)
  - [Generalized Additive Models (Classical)](#generalized-additive-models-classical)
- [Tree and Rule-Based Models](#tree-and-rule-based-models)
  - [Decision Trees](#decision-trees)
  - [Optimal Decision Trees](#optimal-decision-trees)
  - [Sparse Oblique Trees](#sparse-oblique-trees)
  - [Rule-Based Models](#rule-based-models)
  - [Bayesian Tree and Rule Models](#bayesian-tree-and-rule-models)
  - [Differentiable Decision Trees](#differentiable-decision-trees)
- [Additive Neural Models](#additive-neural-models)
  - [Neural Additive Models (NAM)](#neural-additive-models-nam)
  - [Explainable Boosting Machine (EBM)](#explainable-boosting-machine-ebm)
  - [Kolmogorov-Arnold Networks (KAN)](#kolmogorov-arnold-networks-kan)
- [Concept and Prototype-Based Models](#concept-and-prototype-based-models)
  - [Concept Bottleneck Models](#concept-bottleneck-models)
  - [Prototype-Based Models](#prototype-based-models)
  - [Self-Explaining Neural Networks](#self-explaining-neural-networks)
- [Symbolic and Logic-Based Models](#symbolic-and-logic-based-models)
  - [Symbolic Regression](#symbolic-regression)
  - [Boolean and Logic Gate Networks](#boolean-and-logic-gate-networks)
  - [Neurosymbolic Approaches](#neurosymbolic-approaches)
- [Constrained Neural Models](#constrained-neural-models)
  - [Monotonic Networks](#monotonic-networks)
  - [B-cos Networks](#b-cos-networks)
  - [Disentangled Representations](#disentangled-representations)
- [Mixture and Attention-Based Models](#mixture-and-attention-based-models)
  - [Mixture of Interpretable Experts](#mixture-of-interpretable-experts)
  - [Attention-Based Interpretable Models](#attention-based-interpretable-models)
- [Surveys and Taxonomies](#surveys-and-taxonomies)
- [Software Libraries](#software-libraries)
- [Comparison](#comparison)
- [Related Awesome Lists](#related-awesome-lists)

---

## Foundational Reading

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2019 | **Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead** | Cynthia Rudin | Nature Machine Intelligence | [Paper](https://www.nature.com/articles/s42256-019-0048-x) |
| 2022 | **Interpretable Machine Learning — A Brief History, State-of-the-Art and Challenges** | Molnar, Casalicchio, Bischl | ECML-PKDD 2020 / Springer | [Paper](https://arxiv.org/abs/2010.09337) |

---

## Classical Statistical Models

### Linear and Logistic Models

The simplest glass-box models: each feature's coefficient directly represents its contribution.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 1996 | **Regression Shrinkage and Selection via the Lasso** | Tibshirani | Journal of the Royal Statistical Society | [Paper](https://www.jstor.org/stable/2346178) |
| 2005 | **Regularization and Variable Selection via the Elastic Net** | Zou, Hastie | Journal of the Royal Statistical Society | [Paper](https://doi.org/10.1111/j.1467-9868.2005.00503.x) |

### Scoring Systems

Integer point-based models computable with pen and paper. Widely used in clinical risk scoring.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2015 | **Supersparse Linear Integer Models for Optimized Medical Scoring Systems (SLIM)** | Ustun, Rudin | Machine Learning | [Paper](https://arxiv.org/abs/1502.04269) |
| 2022 | **FasterRisk: Fast and Accurate Interpretable Risk Scores** | Liu, Zhong, Seltzer, Rudin | NeurIPS 2022 | [Paper](https://arxiv.org/abs/2210.05846) · [Code](https://github.com/jiachangliu/FasterRisk) |

### Generalized Additive Models (Classical)

Predictions as a sum of smooth functions, one per feature: **g(E[y]) = f₁(x₁) + f₂(x₂) + ... + fₚ(xₚ)**.

> For a comprehensive list, see **[Awesome Generalized Additive Models](https://github.com/suanlab/Awesome-Generalized-Additive-Models)**.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 1986 | **Generalized Additive Models** | Hastie, Tibshirani | Statistical Science | [Paper](https://projecteuclid.org/journals/statistical-science/volume-1/issue-3/Generalized-Additive-Models/10.1214/ss/1177013604.full) |
| 2017 | **Generalized Additive Models: An Introduction with R** (2nd ed.) | Simon N. Wood | Chapman & Hall/CRC | [Book](https://www.routledge.com/Generalized-Additive-Models-An-Introduction-with-R-Second-Edition/Wood/p/book/9781498728331) |

---

## Tree and Rule-Based Models

### Decision Trees

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 1986 | **Classification and Regression Trees (CART)** | Breiman, Friedman, Stone, Olshen | Chapman & Hall/CRC | [Book](https://www.routledge.com/Classification-and-Regression-Trees/Breiman-Friedman-Stone-Olshen/p/book/9780412048418) |
| 1993 | **C4.5: Programs for Machine Learning** | J. Ross Quinlan | Morgan Kaufmann | [Book](https://dl.acm.org/doi/book/10.5555/152181) |

### Optimal Decision Trees

Provably optimal trees via mathematical programming, not greedy heuristics.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2019 | **Optimal Sparse Decision Trees (OSDT)** | Hu, Rudin, Seltzer | NeurIPS 2019 | [Paper](https://arxiv.org/abs/1904.12847) |
| 2020 | **Generalized and Scalable Optimal Sparse Decision Trees (GOSDT)** | Lin, Zhong, Hu, Rudin, Seltzer | NeurIPS 2020 | [Paper](https://arxiv.org/abs/2006.08690) · [Code](https://github.com/ubc-systopia/gosdt-guesses) |
| 2020 | **MurTree: Optimal Classification Trees via Dynamic Programming and Search** | Demirović, Lukina, Hebrard, Chan, Bailey, Stuckey, Guns, Harabor | JMLR | [Paper](https://arxiv.org/abs/2007.12652) |
| 2020 | **DL8.5: Optimal Decision Trees via Dynamic Programming** | Aglin, Nijssen, Schaus | IJCAI 2020 | [Code](https://github.com/aia-uclouvain/pydl8.5) |
| 2024 | **Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*** | — | ICML 2025 | [Paper](https://arxiv.org/abs/2406.02175) |
| 2025 | **Optimal Classification Trees for Continuous Feature Data** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2501.07903) |

### Sparse Oblique Trees

| Year | Title | Venue | Links |
|------|-------|-------|-------|
| 2025 | **LHT: Statistically-Driven Oblique Decision Trees** | arXiv 2025 | [Paper](https://arxiv.org/abs/2505.04139) |
| 2025 | **CART-ELC: Oblique Decision Tree Induction via Exhaustive Search** | arXiv 2025 | [Paper](https://arxiv.org/abs/2505.05402) |

### Rule-Based Models

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2008 | **RuleFit: Predictive Learning via Rule Ensembles** | Friedman, Popescu | Annals of Applied Statistics | [Paper](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-2/issue-3/Predictive-learning-via-rule-ensembles/10.1214/07-AOAS148.full) |
| 2015 | **Bayesian Rule Lists (BRL)** | Letham, Rudin, McCormick, Madigan | Annals of Applied Statistics | [Paper](https://arxiv.org/abs/1602.08610) |
| 2017 | **CORELS: Certifiably Optimal Rule Lists** | Angelino, Larus-Stone, Alabi, Seltzer, Rudin | KDD 2017 / JMLR | [Paper](https://arxiv.org/abs/1704.01701) · [Code](https://github.com/corels/corels) |
| 2020 | **FairCORELS** | — | — | [Code](https://github.com/ferryjul/fairCORELS) |

### Bayesian Tree and Rule Models

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2010 | **BART: Bayesian Additive Regression Trees** | Chipman, George, McCulloch | Annals of Applied Statistics | [Paper](https://arxiv.org/abs/0806.3286) |

### Differentiable Decision Trees

| Year | Title | Venue | Links |
|------|-------|-------|-------|
| 2024 | **DTPO: Differentiable Tree Policy Optimization for RL** | arXiv 2024 | [Paper](https://arxiv.org/abs/2408.11632) |
| 2024 | **Can Differentiable Decision Trees Enable Interpretable Reward Learning from Human Feedback?** | arXiv 2024 | [Paper](https://arxiv.org/abs/2306.13004) |

---

## Additive Neural Models

### Neural Additive Models (NAM)

Neural networks that maintain GAM's additive structure: one sub-network per feature, predictions are their sum.

> For the complete list of NAM papers and variants, see **[Awesome Neural Additive Models](https://github.com/suanlab/Awesome-Neural-Additive-Models)**.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2021 | **Neural Additive Models: Interpretable Machine Learning with Neural Nets** | Agarwal, Melnick, Frosst, Zhang, Lengerich, Caruana, Hinton | NeurIPS 2021 | [Paper](https://arxiv.org/abs/2004.13912) · [Code](https://github.com/google-research/google-research/tree/master/neural_additive_models) |
| 2022 | **NODE-GAM: Neural Generalized Additive Model for Interpretable Deep Learning** | Chang, Caruana, Goldenberg | ICLR 2022 | [Paper](https://arxiv.org/abs/2106.01613) · [Code](https://github.com/zzzace2000/nodegam) |
| 2022 | **Neural Basis Models for Interpretability (NBM)** | Radenovic, Dubey, Mahajan | NeurIPS 2022 | [Paper](https://arxiv.org/abs/2205.14120) · [Code](https://github.com/facebookresearch/nbm-spam) |
| 2021 | **GAMI-Net: Explainable Neural Network based on GAMs with Structured Interactions** | Yang, Zhang, Sudjianto | Pattern Recognition | [Paper](https://arxiv.org/abs/2003.07132) · [Code](https://github.com/SelfExplainML/GamiNet) |
| 2024 | **IGANN: Interpretable Generalized Additive Neural Networks** | Kraus, Tschernutter, Weinzierl, Zschech | EJOR 2024 | [Paper](https://doi.org/10.1016/j.ejor.2023.06.032) · [Code](https://github.com/MathiasKraus/igann) |

### Explainable Boosting Machine (EBM)

Tree-based cyclic gradient boosting GAM with automatic pairwise interaction detection. The primary non-neural glass-box baseline.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2013 | **Accurate Intelligible Models with Pairwise Interactions (GA²M)** | Lou, Caruana, Gehrke, Hooker | KDD 2013 | [Paper](https://www.cs.cornell.edu/~yinlou/papers/lou-kdd13.pdf) |
| 2019 | **InterpretML: A Unified Framework for Machine Learning Interpretability** | Nori, Jenkins, Koch, Caruana | arXiv | [Paper](https://arxiv.org/abs/1909.09223) · [Code](https://github.com/interpretml/interpret) |
| 2025 | **Pushing the Boundaries of EBM** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2512.00528) |
| 2026 | **Statistical Inference for Explainable Boosting Machines** | — | AISTATS 2026 | [Paper](https://arxiv.org/abs/2601.18857) |

### Kolmogorov-Arnold Networks (KAN)

Replace fixed activations on nodes with learnable univariate functions on edges, enabling visualization and symbolic extraction.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2024 | **KAN: Kolmogorov-Arnold Networks** | Liu, Wang, Vaidya, Ruehle, Halverson, Hohlfeld, Tegmark | ICLR 2025 | [Paper](https://arxiv.org/abs/2404.19756) · [Code](https://github.com/KindXiaoming/pykan) |
| 2024 | **Wav-KAN: Wavelet Kolmogorov-Arnold Networks** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2405.12832) |
| 2024 | **MonoKAN: Certified Monotonic Kolmogorov-Arnold Networks** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2409.11078) |
| 2024 | **KA-GNN: Kolmogorov-Arnold Graph Neural Networks** | — | Nature Machine Intelligence 2025 | [Paper](https://arxiv.org/abs/2406.18354) |
| 2024 | **QKAN: Quantum Kolmogorov-Arnold Networks** | — | npj Quantum Information 2026 | [Paper](https://arxiv.org/abs/2410.04435) |
| 2025 | **Projective KANs (P-KANs): Entropy-Driven Functional Space Discovery** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2509.20049) |
| 2025 | **A Practitioner's Guide to Kolmogorov-Arnold Networks** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2510.25781) |

---

## Concept and Prototype-Based Models

### Concept Bottleneck Models

Predictions must pass through human-interpretable concepts, enabling concept-level inspection and intervention.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2020 | **Concept Bottleneck Models** | Koh, Nguyen, Tang, Mussmann, Pierson, Kim, Liang | ICML 2020 | [Paper](https://arxiv.org/abs/2007.04612) |
| 2024 | **Concept Bottleneck Large Language Models (CB-LLM)** | Sun, Oikarinen, Ustun, Weng | ICLR 2025 | [Paper](https://arxiv.org/abs/2412.07992) · [Code](https://github.com/Trustworthy-ML-Lab/CB-LLMs) |
| 2024 | **Interpretability for Time Series Transformers using Concept Bottleneck Framework** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2410.06070) |
| 2025 | **Graph Concept Bottleneck Models** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2508.14255) |
| 2025 | **Minimal Concept Bottleneck Models (MCBM)** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2506.04877) |

### Prototype-Based Models

"This looks like that" — predictions are explained by similarity to learned prototypical parts.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2019 | **This Looks Like That: Deep Learning for Interpretable Image Recognition (ProtoPNet)** | Chen, Li, Tao, Barnett, Rudin, Su | NeurIPS 2019 | [Paper](https://arxiv.org/abs/1806.10574) · [Code](https://github.com/cfchen-duke/ProtoPNet) |
| 2021 | **Neural Prototype Trees for Interpretable Fine-Grained Image Recognition (ProtoTree)** | Nauta, van Bree, Seifert | CVPR 2021 | [Paper](https://arxiv.org/abs/2012.02046) |
| 2023 | **PIPNet: Patch-Based Intuitive Prototypes for Interpretable Image Classification** | Nauta, Schlötterer, van Keulen, Seifert | CVPR 2023 | [Paper](https://arxiv.org/abs/2307.10181) |
| 2024 | **ProtoPNeXt: Better Interpretable Prototypical-Part Models** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2406.14675) |
| 2024 | **ProtoViT: Adaptive Prototype-based Vision Transformers** | — | NeurIPS 2024 | [Paper](https://arxiv.org/abs/2410.20722) · [Code](https://github.com/Henrymachiyu/ProtoViT) |
| 2024 | **ProtoPFormer: Prototypical Parts in Vision Transformers** | — | IJCAI 2024 | [Paper](https://arxiv.org/abs/2208.10431) · [Code](https://github.com/zju-vipa/ProtoPFormer) |
| 2025 | **Rashomon Sets for Prototypical-Part Networks** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2503.01087) |

### Self-Explaining Neural Networks

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2018 | **Towards Robust Interpretability with Self-Explaining Neural Networks (SENN)** | Alvarez-Melis, Jaakkola | NeurIPS 2018 | [Paper](https://arxiv.org/abs/1806.07538) |
| 2024 | **Q-SENN: Quantized Self-Explaining Neural Networks** | Norrenbrock et al. | AAAI 2024 | [Paper](https://arxiv.org/abs/2312.13839) · [Code](https://github.com/ThomasNorr/Q-SENN) |

---

## Symbolic and Logic-Based Models

### Symbolic Regression

Discover closed-form mathematical expressions from data.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2019 | **AI Feynman: A Physics-Inspired Method for Symbolic Regression** | Udrescu, Tegmark | Science Advances | [Paper](https://arxiv.org/abs/1905.11481) |
| 2023 | **PySR: Interpretable Machine Learning for Science** | Miles Cranmer | arXiv | [Paper](https://arxiv.org/abs/2305.01582) · [Code](https://github.com/MilesCranmer/PySR) |
| 2024 | **SymFormer: End-to-End Symbolic Regression via Transformer** | Vastl, Derner | — | [Paper](https://erik-derner.github.io/research/files/vastl2024symformer.pdf) |
| 2025 | **LIES Networks: Sparse Interpretable Deep Learning for Symbolic Regression** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2506.08267) |
| 2025 | **SyMANTIC: Efficient Symbolic Regression for Interpretable Model Discovery** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2502.03367) |

### Boolean and Logic Gate Networks

Differentiable Boolean logic circuits trainable by gradient descent with up to 1000x faster inference.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2024 | **Learning Interpretable Differentiable Logic Networks (DLN)** | Chang Yue, Niraj K. Jha | IEEE | [Paper](https://arxiv.org/abs/2407.04168) |
| 2025 | **Deep Differentiable Logic Gate Networks for Regression** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2505.23615) |
| 2025 | **Neural Logic Networks for Interpretable Classification** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2508.08172) |

### Neurosymbolic Approaches

| Year | Title | Venue | Links |
|------|-------|-------|-------|
| 2025 | **Neuro-Symbolic AI in 2024: A Systematic Review** | arXiv 2025 | [Paper](https://arxiv.org/abs/2501.05435) |
| 2025 | **NeuroLogic: From Neural Representations to Interpretable Logic Rules** | arXiv 2025 | [Paper](https://arxiv.org/abs/2501.08281) |
| 2025 | **Extracting Interpretable Logic Rules from Graph Neural Networks** | arXiv 2025 | [Paper](https://arxiv.org/abs/2503.19476) |

---

## Constrained Neural Models

### Monotonic Networks

Architecturally enforce monotonicity constraints for regulatory compliance and domain knowledge.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| — | **TensorFlow Lattice (TFL)** | Google | — | [Docs](https://www.tensorflow.org/lattice) · [Code](https://github.com/tensorflow/lattice) |
| 2024 | **Scalable Monotonic Neural Networks (HLL)** | — | ICLR 2024 | [Paper](https://openreview.net/forum?id=96e35b532b4932) |
| 2025 | **Advancing Constrained Monotonic Neural Networks** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2505.02537) |

### B-cos Networks

Weight-input alignment induces a single linear transformation faithfully summarizing the full computation.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2024 | **B-cos v2: Alignment for Inherently Interpretable CNNs and Vision Transformers** | — | IEEE TPAMI 2024 | [Paper](https://arxiv.org/abs/2306.10898) · [Code](https://github.com/B-cos/B-cos-v2) |
| 2024 | **B-cosification: Transforming Pre-trained DNNs to be Inherently Interpretable** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2411.00715) |

### Disentangled Representations

Each latent dimension captures an independent, human-interpretable factor of variation.

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2017 | **beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework** | Higgins et al. | ICLR 2017 | [Paper](https://openreview.net/forum?id=Sy2fzU9gl) |
| 2018 | **Disentangling by Factorising (FactorVAE)** | Kim, Mnih | ICML 2018 | [Paper](https://arxiv.org/abs/1802.05983) |
| 2024 | **DiSeNE: Disentangled and Self-Explainable Node Embedding** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2410.21043) |
| 2026 | **Disentangled Representation Learning via Flow Matching** | — | arXiv 2026 | [Paper](https://arxiv.org/abs/2602.05214) |

---

## Mixture and Attention-Based Models

### Mixture of Interpretable Experts

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2024 | **InterpretCC: Intrinsic User-Centric Interpretability through Global MoE** | — | arXiv 2024 | [Paper](https://arxiv.org/abs/2402.02933) |
| 2025 | **MoE-X: Mixture of Experts Made Intrinsically Interpretable** | — | ICML 2025 | [Paper](https://arxiv.org/abs/2503.07639) |
| 2025 | **I2MoE: Interpretable Multimodal Interaction-aware MoE** | — | ICML 2025 | [Code](https://github.com/Raina-Xin/I2MoE) |

### Attention-Based Interpretable Models

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2021 | **TabNet: Attentive Interpretable Tabular Learning** | Arik, Pfister | AAAI 2021 | [Paper](https://arxiv.org/abs/1908.07442) · [Code](https://github.com/dreamquark-ai/tabnet) |
| 2025 | **Sparse Attention Post-Training for Mechanistic Interpretability** | — | arXiv 2025 | [Paper](https://arxiv.org/abs/2512.05865) |

---

## Surveys and Taxonomies

| Year | Title | Authors | Venue | Links |
|------|-------|---------|-------|-------|
| 2019 | **Stop Explaining Black Box Models, Use Interpretable Models Instead** | Rudin | Nature Machine Intelligence | [Paper](https://www.nature.com/articles/s42256-019-0048-x) |
| 2022 | **Interpretable ML: A Brief History, State-of-the-Art and Challenges** | Molnar, Casalicchio, Bischl | Springer | [Paper](https://arxiv.org/abs/2010.09337) |
| 2025 | **A Comprehensive Survey on Self-Interpretable Neural Networks** | Ji, Sun, Zhang et al. | IEEE TNNLS / Proc. IEEE | [Paper](https://arxiv.org/abs/2501.15638) · [Code](https://github.com/yangji721/Awesome-Self-Interpretable-Neural-Network) |
| 2025 | **Ante-Hoc Methods for Interpretable Deep Models: A Survey** | — | ACM Computing Surveys | [Paper](https://dl.acm.org/doi/10.1145/3728637) |

---

## Software Libraries

| Library | Description | Links |
|---------|-------------|-------|
| **InterpretML** | Microsoft's unified glass-box ML framework (EBM, linear models, decision trees) | [Code](https://github.com/interpretml/interpret) · [Docs](https://interpret.ml/) |
| **pykan** | Official KAN implementation | [Code](https://github.com/KindXiaoming/pykan) |
| **PySR** | High-performance symbolic regression (Julia + Python) | [Code](https://github.com/MilesCranmer/PySR) |
| **pyGAM** | Penalized B-spline GAMs with scikit-learn API | [Code](https://github.com/dswah/pyGAM) |
| **GOSDT** | Optimal sparse decision trees | [Code](https://github.com/ubc-systopia/gosdt-guesses) |
| **CORELS** | Certifiably optimal rule lists | [Code](https://github.com/corels/corels) |
| **FasterRisk** | Fast interpretable risk scores | [Code](https://github.com/jiachangliu/FasterRisk) |
| **TensorFlow Lattice** | Constrained lattice models with monotonicity/convexity | [Code](https://github.com/tensorflow/lattice) |
| **B-cos v2** | Inherently interpretable CNNs and ViTs | [Code](https://github.com/B-cos/B-cos-v2) |
| **PiML Toolbox** | Interpretable ML pipeline (GAM, GAMI-Net, EBM, XGB) | [Code](https://github.com/SelfExplainML/PiML-Toolbox) |
| **NAMpy** | NAM, NAMLSS, NAMformer with formula-based API | [Code](https://github.com/AnFreTh/NAMpy) |
| **scikit-learn** | Linear models, decision trees, rule-based classifiers | [Code](https://github.com/scikit-learn/scikit-learn) |

---

## Comparison

| Category | Glass-Box Mechanism | Accuracy | Scalability | Best Use Case |
|----------|-------------------|----------|-------------|---------------|
| **Linear / Scoring** | Coefficients / integer points | Low | High | Regulatory compliance, clinical scoring |
| **Decision Trees** | If-then paths | Medium | Medium | Small data, decision rules |
| **Optimal Trees** | Provably optimal if-then | Medium | Low | Accuracy + interpretability required |
| **Rule-Based** | Rule lists / sets | Medium | Medium | Policy, fairness constraints |
| **GAM / EBM** | Per-feature shape functions | High | High | General tabular data |
| **NAM** | Neural shape functions | High | High | Large-scale tabular data |
| **KAN** | Edge function visualization / symbolic extraction | High | Medium | Scientific law discovery |
| **CBM** | Per-concept contributions | High | High | Domains with expert knowledge |
| **Prototype** | "This looks like that" | High | High | Image classification, case-based |
| **Symbolic Regression** | Closed-form formulas | Variable | Low | Physics / engineering law discovery |
| **Logic Networks** | AND / OR / NOT rules | Medium | Medium | Boolean domains, ultra-fast inference |
| **Monotonic** | Guaranteed monotonicity | Medium | Medium | Fairness / regulatory needs |
| **B-cos** | Weight-input alignment | High | High | Computer vision |
| **MoE-X** | Sparse expert activation | High | High | Large language models |

---

## Related Awesome Lists

- **[Awesome Neural Additive Models](https://github.com/suanlab/Awesome-Neural-Additive-Models)** — Complete catalog of NAM papers and variants
- **[Awesome Generalized Additive Models](https://github.com/suanlab/Awesome-Generalized-Additive-Models)** — Classical and modern GAM resources
- **[Awesome Self-Interpretable Neural Networks](https://github.com/yangji721/Awesome-Self-Interpretable-Neural-Network)** — Five-category taxonomy of self-interpretable NNs

---

## Contributing

Contributions welcome! If you find a paper, library, or method missing from this list, please open a pull request.

---

## License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)
