# Awesome Prior-Data Fitted Networks

A curated collection of papers, repositories, and resources on **Prior-data Fitted Networks (PFNs)**.

## Table of Contents

- [What are PFNs?](#what-are-pfns)
  - [Example — TabPFN](#example--tabpfn)
- [Highlights](#highlights)
- [Technical Reports](#technical-reports)
- [Foundations](#foundations)
- [Papers](#papers)
  - [On Tabular Data](#on-tabular-data)
  - [Tabular Benchmarks](#tabular-benchmarks)
  - [On Time Series](#on-time-series)
  - [On Graphs](#on-graphs)
  - [On Relational Databases](#on-relational-databases)
  - [On Causal](#on-causal)
  - [On AI4Science](#on-ai4science)
  - [All Papers](#all-papers)
- [GitHub Repositories](#github-repositories)
- [Contributing](#contributing)
- [License & Credits](#license--credits)

## What are PFNs?

As the name says, [**Prior-data Fitted Networks (PFNs)**](https://www.automl.org/pfns) are a class of neural networks trained on **synthetic datasets sampled from a prior distribution** to directly approximate the **posterior predictive distribution (PPD)**. They enable **Bayesian prediction** through in-context learning and have been applied across tabular data, time series, Bayesian optimization, symbolic regression, and beyond.

### Example — TabPFN

A landmark success of the PFN framework is the **Tabular Foundation Model (TabPFN)** published in *Nature*: [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6). It showed that a TabPFN trained on over 100 million synthetic tabular tasks can outperform traditional ML models (like XGBoost, CatBoost, LightGBM) on a wide range of small real datasets.  

- Key idea: Train a transformer on 100 million synthetic tabular tasks, enabling zero-training predictions on new datasets.  
- Architecture: An adapted transformer encoder designed for two-dimensional tabular data, supporting categorical + numeric features, missing values, and heterogeneous distributions.  
- Impact: TabPFN demonstrates that PFNs can act as *foundation models* for tabular data, achieving state-of-the-art accuracy on small-data benchmarks in seconds, outperforming conventional AutoML systems.

This work established PFNs as a new family of **foundation models for structured data**, analogous to LLMs for text.

<p align="center">
  <img src="https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-024-08328-6/MediaObjects/41586_2024_8328_Fig1_HTML.png" alt="Overview of TabPFN" width="650">
  <br>
  <em>Figure: Overview of TabPFN.</em>
</p>



## Highlights

| Venue      | Title                                                        | Code                                        |
| :--------- | :----------------------------------------------------------- | :------------------------------------------ |
| ICLR 2023  | [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848) | [Code](https://github.com/PriorLabs/TabPFN) |
| Nature     | [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | [Code](https://github.com/PriorLabs/TabPFN) |
| arXiv 2025 | [TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models](https://arxiv.org/abs/2511.08667) | [Code](https://github.com/PriorLabs/TabPFN) |
| arXiv 2026 | [TabPFN-3: Technical Report](https://arxiv.org/abs/2605.13986) | [Code](https://github.com/PriorLabs/TabPFN) |
| arXiv 2026 | [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895) | [Code](https://github.com/PriorLabs/TabPFN) |
| ICML 2025 | [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564) | [Code](https://github.com/soda-inria/tabicl) |
| ICML 2026 | [TabICLv2: A better, faster, scalable, and open tabular foundation model](https://arxiv.org/abs/2602.11139) | [Code](https://github.com/soda-inria/tabicl) |
| arXiv 2026 | [NVIDIA Kumo Tabular: Pushing the Accuracy–Efficiency Frontier for Tabular Prediction](https://arxiv.org/abs/2611.23001) | [Code](https://github.com/NVIDIA/structured-data-models) |

**Please see the [Foundation Models for Structured Data Workshop](https://icml-structured-fm-workshop.github.io) for recent progress.**



## Technical Reports

The tabular foundation model technical reports.

| Report | Organization | Date | Code |
| :----- | :----------- | :--- | :--- |
| [LightPFN 2](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf) | Independent | 2026-12-08 | [Code](https://github.com/GioOtto/LightPFN) |
| [Causilo 1.5](https://arxiv.org/abs/2612.08668) | nums-ai | 2026-12-05 | [Code](https://github.com/nums-ai/causilo) |
| [Lattice](https://arxiv.org/abs/2612.02229) | Nanjing University & Lattice Team | 2026-12-01 | [Code](https://github.com/hachure-ai/Lattice) |
| [NVIDIA Kumo Tabular](https://arxiv.org/abs/2611.23001) | NVIDIA | 2026-11-17 | [Code](https://github.com/NVIDIA/structured-data-models) |
| [TabFM](https://arxiv.org/abs/2609.37959) | Google Research | 2026-09-29 | [Code](https://github.com/google-research/tabfm) |
| [Causilo](https://arxiv.org/abs/2609.22866) | nums-ai | 2026-09-19 | [Code](https://github.com/nums-ai/causilo) |
| [LimiX-2](https://arxiv.org/abs/2609.17488) | Stable AI & Tsinghua University | 2026-09-15 | [Code](https://github.com/limix-ldm/LimiX) |
| [TabPFN-3.5](https://arxiv.org/abs/2609.17895) | Prior Labs | 2026-09-15 | [Code](https://github.com/PriorLabs/TabPFN) |
| [Xiaomi-TabLDM](https://arxiv.org/abs/2609.03880) | Xiaomi | 2026-09-03 | [Code](https://github.com/xiaomi-research/xiaomi-tabldm) |
| [Mitra-v2](https://arxiv.org/abs/2609.04540) | Amazon | 2026-09-03 | [Code](https://huggingface.co/autogluon/mitra-classifier-2) |
| [EXAONE Tabular 1.0](https://arxiv.org/abs/2608.25774) | LG AI Research | 2026-08-26 | [Code](https://github.com/LGAI-Research/EXAONE-Tabular) |
| [LimiX-2M](https://arxiv.org/abs/2606.04485) | Stable AI & Tsinghua University | 2026-06-03 | [Code](https://github.com/limix-ldm-ai/LimiX) |
| [TabPFN-3](https://arxiv.org/abs/2605.13986) | Prior Labs | 2026-05-13 | [Code](https://github.com/PriorLabs/TabPFN) |
| [TabICLv2](https://arxiv.org/abs/2602.11139) | Inria | 2026-02-11 | [Code](https://github.com/soda-inria/tabicl) |
| [TabPFN-2.5](https://arxiv.org/abs/2511.08667) | Prior Labs | 2025-11-11 | [Code](https://github.com/PriorLabs/TabPFN) |
| [Mitra](https://arxiv.org/abs/2510.21204) | Amazon | 2025-10-24 | [Code](https://huggingface.co/autogluon/mitra-classifier) |
| [LimiX](https://arxiv.org/abs/2509.03505) | Stable AI & Tsinghua University | 2025-09-03 | [Code](https://github.com/limix-ldm/LimiX) |
| [TabICL](https://arxiv.org/abs/2502.05564) | Inria | 2025-02-08 | [Code](https://github.com/soda-inria/tabicl) |
| [TabPFN v2](https://www.nature.com/articles/s41586-024-08328-6) | Prior Labs / University of Freiburg | 2025-01-08 | [Code](https://github.com/PriorLabs/TabPFN) |
| [TabPFN v1](https://arxiv.org/abs/2207.01848) | Prior Labs / University of Freiburg | 2022-07-05 | [Code](https://github.com/PriorLabs/TabPFN) |



## Foundations

*Foundations and theoretical insights into PFNs, amortized inference, and Bayesian learning.*

| Venue        | Title                                                        | Code                                                         |
| :----------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| ICLR 2022    | [Transformers Can Do Bayesian Inference](https://arxiv.org/abs/2112.10510) | [Code](https://github.com/automl/TransformersCanDoBayesianInference) |
| ICML 2023    | [Statistical Foundations of Prior-Data Fitted Networks](https://arxiv.org/abs/2305.11097) | [Code](https://gist.github.com/tnagler/62f6ce1f996333c799c81f1aef147e72) |
| NeurIPS 2023 | [Transformers as Statisticians: Provable In-Context Learning with In-Context Algorithm Selection](https://arxiv.org/abs/2306.04637) | [Code](https://github.com/allenbai01/transformers-as-statisticians) |
| ICML 2024    | [Is In-Context Learning in Large Language Models Bayesian? A Martingale Perspective](https://arxiv.org/abs/2406.00793) | [Code](https://github.com/meta-inf/bayes_icl)                |
| ICML 2025    | [Can Transformers Learn Full Bayesian Inference in Context?](https://arxiv.org/abs/2501.16825) | [Code](https://github.com/ArikReuter/ICL_for_Full_Bayesian_Inference) |
| ICML 2026    | [Transformers Can Learn Posterior Predictive Distribution In-context](https://proceedings.mlr.press/v306/kang26h.html) | [Code](https://github.com/hun-learning94/transformer-uq) |
| ICLR 2027    | [Can Tabular Foundation Models Amortize Statistical Inference?](https://openreview.net/forum?id=ADtO50cFDC) | — |
| ICLR 2027    | [Characterizing the Separability Gap in Prior-Data Fitted Networks](https://openreview.net/forum?id=m51bD7lgjx) | — |
| ICLR 2027    | [Learning to Fluctuate: Statistical Foundations for Causal Tabular Pretraining](https://openreview.net/forum?id=unrtjEkmHk) | — |




## Papers

- [On Tabular Data](#on-tabular-data)
- [Tabular Benchmarks](#tabular-benchmarks)
- [On Time Series](#on-time-series)
- [On Graphs](#on-graphs)
- [On Relational Databases](#on-relational-databases)
- [On Causal](#on-causal)
- [All Papers](#all-papers)

### On Tabular Data

| Venue        | Title                                                        | Code                                                         |
| :----------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| ICLR 2027 | [A Natively Differentially Private Foundation Model from Noisy Chebyshev Moments](https://openreview.net/forum?id=WNMMzIJwrn) | — |
| ICLR 2027 | [Adapting Linear-Time Architectures for Tabular In-Context Learning](https://openreview.net/forum?id=ci5rXZp0QI) | — |
| ICLR 2027 | [Amortizing Label Shift for In-Context Tabular Prediction](https://openreview.net/forum?id=ythPZ2iLaD) | — |
| ICLR 2027 | [Architecture Alignment with Sparse Priors in Tabular Foundation Models](https://arxiv.org/abs/2609.36883) | [Code](https://github.com/Tianqi-Zhao/ArchitecturePriorTFMs) |
| ICLR 2027 | [Beyond Oracle Headroom: Evaluating Context Selection in Tabular Foundation Models](https://openreview.net/forum?id=CdkSYmW4cu) | — |
| ICLR 2027 | [CARVEPrep: Model-Aware Data Preparation for Tabular Foundation Model Post-Training](https://openreview.net/forum?id=b46UkkoZIT) | — |
| ICLR 2027 | [Can Tabular Foundation Models Amortize Statistical Inference?](https://openreview.net/forum?id=ADtO50cFDC) | — |
| ICLR 2027 | [Characterizing Tabular Foundation Models in Early Literacy](https://openreview.net/forum?id=v7kG4uGXEJ) | — |
| ICLR 2027 | [Characterizing the Separability Gap in Prior-Data Fitted Networks](https://openreview.net/forum?id=m51bD7lgjx) | — |
| ICLR 2027 | [D-ICL: Decentralized In-Context Learning with Tabular Foundation Models](https://openreview.net/forum?id=iX1z5mIkuw) | — |
| ICLR 2027 | [Debiased Prior-Data Fitted Networks for Amortized Bayesian Semi-Parametric Inference](https://openreview.net/forum?id=IhddmioLtO) | — |
| ICLR 2027 | [Decision-TabPFN: Ordering Perishables under Unknown Demand Cycles](https://openreview.net/forum?id=bwDEyxc3jZ) | — |
| ICLR 2027 | [Differentially Private Adaptations for Tabular Foundation Models](https://openreview.net/forum?id=L0Kgn7Uyx4) | — |
| ICLR 2027 | [GradPAO: Gradient-Based Pseudo-Anomaly Optimization for Tabular Anomaly Detection](https://openreview.net/forum?id=ctKipVwyzz) | — |
| ICLR 2027 | [Information-Set Confounding in Consistency Tests for Tabular Foundation Models](https://openreview.net/forum?id=x2qt73ys2A) | — |
| ICLR 2027 | [LATTE: Bridging LLMs and Tabular Foundation Models for Tabular Learning with Strings](https://openreview.net/forum?id=ee5VY7QruR) | — |
| ICLR 2027 | [LoopICL: Looping a single transformer block to solve tabular tasks](https://openreview.net/forum?id=27eKWCdSy4) | — |
| ICLR 2027 | [MT-Tab: Leveraging Inter-Target Dependencies in Tabular Foundation Models for Multi-Target Prediction](https://openreview.net/forum?id=CjfiLD0imi) | — |
| ICLR 2027 | [Mechanisms and Symmetries of Tabular Foundation Models](https://openreview.net/forum?id=23Wm3aUHF6) | — |
| ICLR 2027 | [MotherTree: Meta-learning on synthetic data improves decision tree training](https://openreview.net/forum?id=PqNmICxBkC) | — |
| ICLR 2027 | [OrbitTune: Input-Output Task-Orbit Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models](https://openreview.net/forum?id=lQuqVt3b0c) | — |
| ICLR 2027 | [Parameter-Efficient Distributionally Robust Adaptation of Tabular Foundation Models under Subpopulation Shift](https://openreview.net/forum?id=3jaT3mK0U5) | — |
| ICLR 2027 | [QuTab: A Single Mutable-State Transformer for Mechanistically Interpretable Tabular In-Context Learning](https://openreview.net/forum?id=ftyxA5CVXR) | — |
| ICLR 2027 | [Recursive Tabular Foundation Models Exhibit Behavior Consistent with Bayesian Model Selection](https://openreview.net/forum?id=pLMs1pNTwD) | — |
| ICLR 2027 | [Rethinking Tabular Foundation Models On Data Streams](https://openreview.net/forum?id=HoP6ZjH60r) | — |
| ICLR 2027 | [Row Selection in Context-Label Attacks on Tabular Foundation Models](https://openreview.net/forum?id=dCb3HntcgY) | — |
| ICLR 2027 | [TAFFY: A Task-Adaptive Tabular Foundation Model with In-Context Diversity](https://openreview.net/forum?id=kplY1m9O5W) | — |
| ICLR 2027 | [TICDA: Tabular In-Context Data attribution](https://openreview.net/forum?id=lmphORz8RT) | — |
| ICLR 2027 | [TabACE: Robust Inference in Tabular Foundation Models via Adaptive Context Ensembling](https://openreview.net/forum?id=uUsY8NUhFV) | — |
| ICLR 2027 | [TabFM-Auto: Self-Evolving Pipelines for Tabular Foundation Models](https://arxiv.org/abs/2609.37989) | — |
| ICLR 2027 | [TabMF: Learning Dataset Representations with Tabular Foundation Models](https://openreview.net/forum?id=A8VXqBzs74) | — |
| ICLR 2027 | [Tabular Foundation Models Are Effectively Shallow](https://openreview.net/forum?id=Zia17Ahafr) | — |
| ICLR 2027 | [Tabular Selective Attention](https://openreview.net/forum?id=WIVg3A3mBq) | — |
| ICLR 2027 | [TaskBridge: Bridging Unsupervised Tabular Anomaly Detection and In-Context Learning via Virtual Tasks](https://openreview.net/forum?id=9BAPF6L77V) | — |
| ICLR 2027 | [Towards Principled Data Generation for Prior-Data Fitted Networks](https://openreview.net/forum?id=zm8rhu1kzf) | — |
| ICLR 2027 | [Vulnerable Sets Need Not Yield Reliable Pointwise Rankings: Wrong-Label Causal Vulnerability in Two Tabular Foundation-Model Readouts](https://openreview.net/forum?id=oKazreE5XQ) | — |
| ICLR 2027 | [When Less Compute Is More: Adaptive Early Exit Improves Pretrained Outlier Detection](https://openreview.net/forum?id=4HiVB5eVlZ) | — |
| Dec 2026 | [LightPFN 2: Hub-and-Spoke In-Context Learning for Tables with Millions of Rows](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf) | [Code](https://github.com/GioOtto/LightPFN) |
| arXiv 2026 | [Causilo 1.5 Technical Report](https://arxiv.org/abs/2612.08668) | [Code](https://github.com/nums-ai/causilo) |
| arXiv 2026 | [Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems](https://arxiv.org/abs/2612.02229) | [Code](https://github.com/hachure-ai/Lattice) |
| NeurIPS 2026 | [Auditing Privacy Leakage in Tabular Foundation Model Embeddings](https://openreview.net/forum?id=qLsP2gDvC0) | [Code](https://github.com/sprintml/PrivacyCliff) |
| NeurIPS 2026 | [Benchmarking Attention for Tabular Foundation Models](https://arxiv.org/abs/2609.31306) | [Code](https://github.com/SAP-samples/tabular-attention-benchmark) |
| NeurIPS 2026 | [Beyond IID: How General Are Tabular Foundation Models, Really?](https://arxiv.org/abs/2606.30410) | [Code](https://github.com/autogluon/tabarena) |
| NeurIPS 2026 | [CRUMB: Efficient Prior Fitted Network Inference via Distributionally Matched Context Batching](https://arxiv.org/abs/2606.11473) | — |
| NeurIPS 2026 | [FlexTab: A Flexible Encoder-Decoder Architecture for In-Context Learning Across Diverse Tabular Tasks](https://arxiv.org/abs/2606.30336) | [Code](https://github.com/SAP-samples/flextab) |
| NeurIPS 2026 | [RAD-TFM: Robust and Domain-Adapted Tabular Foundation Models](https://openreview.net/forum?id=6dfLwFHIwj) | — |
| NeurIPS 2026 | [TabClustPFN: A Prior-Fitted Network for Tabular Data Clustering](https://arxiv.org/abs/2601.21656) | [Code](https://github.com/Tianqi-Zhao/TabClustPFN) |
| NeurIPS 2026 | [Tabular Foundation Model for Generative Modelling](https://arxiv.org/abs/2605.09424) | [Code](https://github.com/SilenceX12138/TabFORGE) |
| NeurIPS 2026 | [Understanding the Surprising Generalization Properties of Tabular Foundation Models](https://arxiv.org/abs/2608.17957) | — |
| NeurIPS 2026 | [When to Trust a PFN: Detecting Harmful Shift in Tabular Foundation Models](https://openreview.net/forum?id=ixQvsT5Hku) | — |
| arXiv 2026 | [NVIDIA Kumo Tabular: Pushing the Accuracy–Efficiency Frontier for Tabular Prediction](https://arxiv.org/abs/2611.23001) | [Code](https://github.com/NVIDIA/structured-data-models) |
| arXiv 2026 | [TabFM: A Zero-Shot Foundation Model for Tabular Data](https://arxiv.org/abs/2609.37959) | [Code](https://github.com/google-research/tabfm) |
| arXiv 2026 | [Causilo Technical Report](https://arxiv.org/abs/2609.22866) | [Code](https://github.com/nums-ai/causilo) |
| arXiv 2026 | [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895) | [Code](https://github.com/PriorLabs/TabPFN) |
| arXiv 2026 | [LimiX-2: A Contextual Mechanism Network Towards General Structured-Data Intelligence](https://arxiv.org/abs/2609.17488) | [Code](https://github.com/limix-ldm/LimiX) |
| arXiv 2026 | [Xiaomi-TabLDM: A Tabular Foundation Model Technical Report](https://arxiv.org/abs/2609.03880) | [Code](https://github.com/xiaomi-research/xiaomi-tabldm) |
| arXiv 2026 | [EXAONE Tabular 1.0 : Technical Report](https://arxiv.org/abs/2608.25774) | [Code](https://github.com/LGAI-Research/EXAONE-Tabular) |
| arXiv 2026   | [TabPFN-3: Technical Report](https://arxiv.org/abs/2605.13986) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| arXiv 2026   | [FEAT: A Linear-Complexity Foundation Model for Extremely Large Structured Data](https://arxiv.org/abs/2603.16513) | —                                                            |
| ICML 2026    | [LimiX-2M: Mitigating Low-Rank Collapse and Attention Bottlenecks in Tabular Foundation Models](https://arxiv.org/abs/2606.04485) | [Code](https://github.com/limix-ldm-ai/LimiX)                |
| ICML 2026    | [TabICLv2: A better, faster, scalable, and open tabular foundation model](https://arxiv.org/abs/2602.11139) | [Code](https://github.com/soda-inria/tabicl)                 |
| WWW 2026     | [Tabular Foundation Models are Strong Graph Anomaly Detectors](https://arxiv.org/abs/2601.17301) | [Code](https://github.com/Cloudy1225/TFM4GAD)                |
| arXiv 2025   | [nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN](https://arxiv.org/abs/2511.03634) | [Code](https://github.com/automl/nanoTabPFN)                 |
| arXiv 2025   | [TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models](https://arxiv.org/abs/2511.08667) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| arXiv 2025   | [TabTune: A Unified Library for Inference and Fine-Tuning Tabular Foundation Models](https://arxiv.org/abs/2511.02802) | [Code](https://github.com/Lexsi-Labs/TabTune)                |
| arXiv 2025   | [LimiX: Unleashing Structured-Data Modeling Capability for Generalist Intelligence](https://arxiv.org/abs/2509.03505) | [Code](https://github.com/limix-ldm/LimiX)                   |
| arXiv 2025   | [On Finetuning Tabular Foundation Models](https://arxiv.org/abs/2506.08982) | [Code](https://github.com/yandex-research/tabpfn-finetuning) |
| NeurIPS 2025 | [TabSTAR: A Tabular Foundation Model for Tabular Data with Text Fields](https://arxiv.org/abs/2505.18125) | [Code](https://github.com/alanarazi7/TabSTAR)    |
| NeurIPS 2025 | [Mitra: Mixed Synthetic Priors for Enhancing Tabular Foundation Models](https://www.amazon.science/blog/mitra-mixed-synthetic-priors-for-enhancing-tabular-foundation-models) | [Code](https://huggingface.co/autogluon/mitra-classifier)    |
| NeurIPS 2025 | [Do-PFN: In-context Learning for Causal Effect Estimation](https://arxiv.org/abs/2506.06039) | [Code](https://github.com/jr2021/Do-PFN)                     |
| NeurIPS 2025 | [TabDPT: An Open Tabular Foundation Model](https://arxiv.org/abs/2410.18164) | [Code](https://github.com/layer6ai-labs/TabDPT-inference)    |
| NeurIPS 2025 | [A Closer Look at TabPFN v2: Understanding Its Strengths and Extending Its Capabilities](https://arxiv.org/abs/2502.17361) | —                                                            |
| ICML 2025    | [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564) | [Code](https://github.com/soda-inria/tabicl)                 |
| Nature 2025  | [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| ICLR 2023    | [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848) | [Code](https://github.com/PriorLabs/TabPFN)                  |

### Tabular Benchmarks

*Curated benchmarks and evaluation suites for tabular ML.*

| Venue        | Title                                                        | Code                                                         |
| :----------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| arXiv 2021   | [Tabular Data: Deep Learning is Not All You Need](https://arxiv.org/abs/2106.03253) | —                                                   |
| NeurIPS 2022 | [Why do tree-based models still outperform deep learning on typical tabular data?](https://arxiv.org/abs/2207.08815) | [Code](https://github.com/LeoGrin/tabular-benchmark)         |
| NeurIPS 2023 | [Benchmarking Distribution Shift in Tabular Data with TableShift](https://arxiv.org/abs/2312.07577) | [Code](https://github.com/mlfoundations/tableshift)          |
| NeurIPS 2024 | [TabularBench: Benchmarking Adversarial Robustness for Tabular Deep Learning in Real-world Use-cases](https://arxiv.org/abs/2408.07579) | [Code](https://github.com/serval-uni-lu/tabularbench)        |
| NeurIPS 2024 | [A Data-Centric Perspective on Evaluating Machine Learning Models for Tabular Data](https://arxiv.org/abs/2407.02112) | [Code](https://github.com/atschalz/dc_tabeval)               |
| ICLR 2025    | [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/abs/2406.19380) | [Code](https://github.com/yandex-research/tabred)            |
| JMLR 2025    | [TALENT: A Tabular Analytics and Learning Toolbox](https://arxiv.org/abs/2407.04057) | [Code](https://github.com/qile2000/LAMDA-TALENT)             |
| ICML 2025    | [TabFSBench: Tabular Benchmark for Feature Shifts in Open Environments](https://arxiv.org/abs/2501.18935) | [Code](https://github.com/LAMDASZ-ML/TabFSBench)             |
| NeurIPS 2025 | [TabArena: A Living Benchmark for Machine Learning on Tabular Data](https://arxiv.org/abs/2506.16791) | [Code](https://tabarena.ai)                                  |
| NeurIPS 2025 | [CLIMB: Class-imbalanced Learning Benchmark on Tabular Data](https://arxiv.org/abs/2505.17451) | [Code](https://github.com/ZhiningLiu1998/imbalanced-ensemble) |
| NeurIPS 2026 | [RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](https://arxiv.org/abs/2605.02003) | [Code](https://huggingface.co/spaces/HTW-KI-Werkstatt/RamanBench) |
| NeurIPS 2026 | [MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image](https://arxiv.org/abs/2605.10616) | [Code](https://github.com/alanarazi7/MulTaBench)             |
| NeurIPS 2026 | [STRABLE: Benchmarking Tabular Machine Learning with Strings](https://arxiv.org/abs/2605.12292) | [Code](https://github.com/soda-inria/strable)                |
| NeurIPS 2026 | [TabPrep: Closing the Feature Engineering Gap in Tabular Benchmarks](https://arxiv.org/abs/2606.02384) | [Code](https://github.com/atschalz/tabprep)                  |
| NeurIPS 2026 | [TRL-Bench: Standardizing Cross-Paradigm Representation-Level Evaluation of Tabular Encoders](https://arxiv.org/abs/2606.09323) | [Code](https://github.com/LOGO-CUHKSZ/TRL-Bench)             |
| NeurIPS 2026 | [Beyond IID: How General Are Tabular Foundation Models, Really?](https://arxiv.org/abs/2606.30410) | [Code](https://github.com/TabArena/data-foundry)             |
| NeurIPS 2026 | [Benchmarking Attention for Tabular Foundation Models](https://arxiv.org/abs/2609.31306) | [Code](https://github.com/SAP-samples/tabular-attention-benchmark) |
| NeurIPS 2026 | [Where Tabular Foundation Models Falter on Genetic Data: Datasets That Expose and Provide a Path to Address the Gap](https://doi.org/10.64898/2026.09.25.754520) | [Code](https://github.com/ai4pm/Bridging-Ancestry-Gaps-in-Genomic-Risk-Prediction-with-Tabular-Foundation-Models) |
| NeurIPS 2026 | [TabBioMed: A Large-Scale Benchmark for Biomedical Tabular Learning](https://openreview.net/forum?id=4WpEeaOeGW) | [Code](https://huggingface.co/BenchmarkDatasets)             |
| arXiv 2026   | [TabReliBench: Evaluating Tabular Foundation Models Beyond Predictive Accuracy](https://arxiv.org/abs/2610.13654) | [Code](https://github.com/Tianqi-Zhao/TabReliBench)     |
| arXiv 2026   | [Advancing Open and Reproducible Relational Learning: RelArena-α, TabPFN-Rel and RPI](https://arxiv.org/abs/2608.16319) | [Code](https://github.com/PriorLabs/relarena)                |
| arXiv 2026   | [V4FinBench: Benchmarking Tabular Foundation Models, LLMs, and Standard Methods on Corporate Bankruptcy Prediction](https://arxiv.org/abs/2605.10896) | [Code](https://github.com/genwro-ai/V4FinBench)              |
| ICLR 2027    | [A Controlled Study of Scaling Training Data in Tabular Machine Learning](https://openreview.net/forum?id=7HPFlaMcTZ) | — |
| ICLR 2027    | [ScoringBench: A Benchmark for Evaluating Tabular Foundation Models with Proper Scoring Rules](https://arxiv.org/abs/2603.29928) | [Code](https://github.com/jonaslandsgesell/ScoringBench)     |
| ICLR 2027    | [TabBench-Bio: A Living Benchmark for Machine Learning on High-Dimensional Biomedical Tables](https://arxiv.org/abs/2609.07441) | [Code](https://tabbench-bio.eu)                              |

### On Time Series

| Venue                | Title                                                        | Code                                                    |
| :------------------- | :----------------------------------------------------------- | :------------------------------------------------------ |
| ICLR 2027            | [Joint Prior-Fitted Prediction for Partially Observed Multivariate Time Series](https://openreview.net/forum?id=74CvVWINcF) | — |
| ICLR 2027            | [TimEE: End-to-end Time Series Classification via In-Context Learning](https://openreview.net/forum?id=OZXwQZJuMz) | — |
| Mistral 2026         | [Timestral: Mistral's Family of Time-Series Foundation Models](https://mistral.ai/news/timestral/) | [Code](https://github.com/mistralai/timestral)        |
| NeurIPS 2026         | [DynaPFN: Zero-Shot Dynamical System Forecasting with Tabular Prior-Fitted Networks](https://openreview.net/forum?id=m581slK2rD) | [Code](https://github.com/chiararov/DynaPFN)                                                       |
| NeurIPS 2026         | [TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting](https://arxiv.org/abs/2510.25502) | [Code](https://github.com/automl/TempoPFN)              |
| TSALM @ ICLR 2026    | [Interventional Time Series Priors for Causal Foundation Models](https://arxiv.org/abs/2603.11090) | [Code](https://github.com/thummd/CausalTimePrior)       |
| ICLR 2026            | [CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data](https://arxiv.org/abs/2508.02879) | [Code](https://github.com/ShifengXIE/CauKer)            |
| arXiv 2025           | [From Tables to Time: How TabPFN-v2 Outperforms Specialized Time Series Forecasting Models](https://arxiv.org/abs/2501.02945) | [Code](https://github.com/PriorLabs/tabpfn-time-series) |
| FMSD @ ICML 2025     | [From Tabular to Time Series: Can TabPFN Handle Mixed Data? A Study on PhysioNet](https://openreview.net/forum?id=HVugmZyXbd) | —                                                       |
| FMSD @ ICML 2025     | [Explore the Time Series Forecasting Potential of TabPFN Leveraging the Intrinsic Periodicity of Data](https://openreview.net/forum?id=7JGD1kNlzU) | [Code](https://github.com/sibo-cai/TabPFN-TSP)          |
| AAAI 2025            | [TimePFN: Effective Multivariate Time Series Forecasting with Synthetic Data](https://arxiv.org/abs/2502.16294) | [Code](https://github.com/egetaga/TimePFN)              |
| arXiv 2024           | [LaT-PFN: A Joint Embedding Predictive Architecture for In-context Time-series Forecasting](https://arxiv.org/abs/2405.10093) | [Code](https://github.com/StijnVerdenius/Lat-PFN)       |
| TSALM @ NeurIPS 2024 | [Mamba4Cast: Efficient Zero-Shot Time Series Forecasting with State Space Models](https://openreview.net/forum?id=YBOQ5HnzI6) | [Code](https://github.com/automl/Mamba4Cast)            |
| NeurIPS 2023         | [ForecastPFN: Synthetically-Trained Zero-Shot Forecasting](https://arxiv.org/abs/2311.01933) | [Code](https://github.com/abacusai/ForecastPFN)         |

### On Graphs

| Venue      | Title                                                        | Code                                                |
| :--------- | :----------------------------------------------------------- | :-------------------------------------------------- |
| ICLR 2027  | [Graph Neural Diffusion as the Prior for In-Context Node Classification](https://openreview.net/forum?id=k6Pd98Z9pu) | — |
| ICLR 2027  | [LPLP: Learning Patterns for Link Prediction from Context](https://openreview.net/forum?id=UiLIbJ9scW) | — |
| ICLR 2027  | [Looping in Context: Node Classification with Looped Prior-Fitted Networks](https://openreview.net/forum?id=Sp9jcZDRoC) | — |
| arXiv 2026 | [Learning a Prior-Data Fitted Network for Graph Foundation Models via Structural Causal Model Priors](https://arxiv.org/abs/2610.38335) | [Code](https://anonymous.4open.science/r/GSCM-PFN-A3A3/) |
| arXiv 2026 | [Towards One-for-All Foundation Model for Attributed Graph Clustering](https://arxiv.org/abs/2610.07778) | [Code](https://github.com/Cloudy1225/OFAG)          |
| arXiv 2026 | [To Learn is to Wander: Learning Across Graphs and Tasks with Random Walks](https://arxiv.org/abs/2610.06694) | [Code](https://github.com/louistichelman/wander-gfm) |
| arXiv 2026 | [Message Passing Does More with Less for In-Context Learning on Graphs](https://arxiv.org/abs/2609.37057) | [Code](https://github.com/nums-ai/ephris)           |
| KDD 2026   | [Node4All: Learning Node Representation Beyond Datasets](https://github.com/dooho00/node4all/blob/main/docs/node4all_kdd_2026.pdf) | [Code](https://github.com/dooho00/node4all)         |
| arXiv 2026 | [KGPFN: Unlocking the Potential of Knowledge Graph Foundation Model via In-Context Learning](https://arxiv.org/abs/2605.14907) | [Code](https://github.com/HKUST-KnowComp/KGPFN)     |
| ICML 2026  | [GraphPFN: A Prior-Data Fitted Graph Foundation Model](https://arxiv.org/abs/2509.21489) | [Code](https://github.com/yandex-research/graphpfn) |
| arXiv 2026 | [TFMLinker: Universal Link Predictor by Graph In-Context Learning with Tabular Foundation Models](https://arxiv.org/abs/2602.08592) | —                                                   |
| WWW 2026   | [Tabular Foundation Models are Strong Graph Anomaly Detectors](https://arxiv.org/abs/2601.17301) | [Code](https://github.com/Cloudy1225/TFM4GAD)       |
| ICLR 2026              | [Learning Posterior Predictive Distributions for Node Classification from Synthetic Graph Priors](https://openreview.net/forum?id=FmxRzlu0rT) | [Code](https://sites.google.com/view/nodepfn)                |
| arXiv 2025 | [Can TabPFN Compete with GNNs for Node Classification via Graph Tabularization?](https://arxiv.org/pdf/2512.08798) | —                                                   |
| arXiv 2025 | [Turning Tabular Foundation Models into Graph Foundation Models](https://arxiv.org/abs/2508.20906) | [Code](https://github.com/yandex-research/G2T-FM)   |
| arXiv 2025 | [Bringing Graphs to the Table: Zero-shot Node Classification via Tabular Foundation Models](https://arxiv.org/abs/2509.07143) | [Code](https://github.com/ahayler/tag)              |

### On Relational Databases

| Venue      | Title                                                        | Code                                            |
| :--------- | :----------------------------------------------------------- | :---------------------------------------------- |
| arXiv 2026 | [OpenRFM: Dissecting Relational In-Context Learning](https://arxiv.org/abs/2606.04320) | —                                               |
| ICML 2026  | [No Need to Train Your RDB Foundation Model](https://arxiv.org/abs/2602.13697) | [Code](https://github.com/HKUSHXLab/rdblearn)   |
| ICML 2026  | [Relational In-Context Learning via Synthetic Pre-training with Structural Prior](https://arxiv.org/abs/2603.03805) | [Code](https://github.com/MuLabPKU/RDBPFN)      |
| ICML 2026  | [PluRel: Synthetic Data unlocks Scaling Laws for Relational Foundation Models](https://arxiv.org/abs/2602.04029) | [Code](https://github.com/snap-stanford/plurel) |
| TaDA @ VLDB 2026  | [Curriculum Matters: Data-Efficient Relational PFN Pretraining with Synthetic Data](https://arxiv.org/abs/2607.29120) | — |

### On Causal 

| Venue        | Title                                                        | Code                                                   |
| :----------- | :----------------------------------------------------------- | :----------------------------------------------------- |
| ICLR 2027    | [A Foundation Model for Policy In-Context Longitudinal Causal Effect Estimation](https://openreview.net/forum?id=hDeSNInVWk) | — |
| ICLR 2027    | [Amortizing Causal Sensitivity Analysis via Prior Data-Fitted Networks](https://openreview.net/forum?id=LNDn6Nbr2h) | — |
| ICLR 2027    | [DCD-PFN: A Decoupling-Aware Foundation Model for Causal Discovery](https://openreview.net/forum?id=FUSuNqVtsV) | — |
| ICLR 2027    | [Learning to Fluctuate: Statistical Foundations for Causal Tabular Pretraining](https://openreview.net/forum?id=unrtjEkmHk) | — |
| ICLR 2027    | [What You Observe Determines How You Identify Causal Effects: Evaluating Causal Models across Observational Views](https://openreview.net/forum?id=A4D0Gz5VV2) | — |
| NeurIPS 2026 | [Learning Causal Orderings for In-Context Tabular Prediction](https://arxiv.org/abs/2605.22335) | — |
| NeurIPS 2026 | [MapPFN: Learning Causal Perturbation Maps in Context](https://arxiv.org/abs/2601.21092) | [Code](https://github.com/marvinsxtr/MapPFN) |
| ICML 2026 | [Unveiling Prior-Data Fitted Networks on Causal Effect Estimation: Pre-Training or Fine-Tuning](https://openreview.net/forum?id=YjPDsCH5zg) | — |
| ICML 2026    | [Frequentist Consistency of Prior-Data Fitted Networks for Causal Inference](https://arxiv.org/abs/2603.12037) | [Code](https://github.com/Valentyn1997/freq-cons-pfns) |
| ICLR 2026    | [Foundation Models for Causal Inference via Prior-Data Fitted Networks](https://arxiv.org/abs/2506.10914) | [Code](https://github.com/yccm/CausalFM)               |
| arXiv 2025   | [Amortized Causal Discovery with Prior-Fitted Networks](https://arxiv.org/abs/2512.11840) | —                                                      |
| NeurIPS 2025 | [Do-PFN: In-context Learning for Causal Effect Estimation](https://arxiv.org/abs/2506.06039) | [Code](https://github.com/jr2021/Do-PFN)               |
| NeurIPS 2025 | [CausalPFN: Amortized Causal Effect Estimation via In-Context Learning](https://arxiv.org/abs/2506.07918) | [Code](https://github.com/vdblm/CausalPFN)             |
| ICML 2025    | [FairPFN: A Tabular Foundation Model for Causal Fairness](https://arxiv.org/abs/2506.07049) | [Code](https://github.com/jr2021/FairPFN)              |

### On AI4Science

| Venue | Title | Code |
| :---- | :---- | :--- |
| ICLR 2027 | [BrainPFN: Amortized Brain-Behaviour Prediction via Prior-Data Fitted Networks](https://openreview.net/forum?id=NXCIy3ulhn) | — |
| ICLR 2027 | [GeneICL: A Tabular Foundation Model for Bulk Transcriptomics](https://openreview.net/forum?id=vqXZRvGinH) | — |
| ICLR 2027 | [SurvICL: a Foundation Model for In-Context Survival Analysis](https://openreview.net/forum?id=KpUbdBhfy4) | — |
| ICLR 2027 | [Tabular In-Context Learning for Structural Generalization in Molecular Property Prediction](https://openreview.net/forum?id=xwnxpBcsr1) | — |
| NeurIPS 2026 | [PDE-PFN: Prior-Data Fitted Neural PDE Solver](https://arxiv.org/abs/2610.13334) | — |
| NeurIPS 2026 | [SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference](https://arxiv.org/abs/2605.15488) | [Code](https://github.com/rgklab/SurvivalPFN) |
| NeurIPS 2026 | [Where Tabular Foundation Models Falter on Genetic Data: Datasets That Expose and Provide a Path to Address the Gap](https://openreview.net/forum?id=3qspmxVnC1) | [Code](https://github.com/ai4pm/Bridging-Ancestry-Gaps-in-Genomic-Risk-Prediction-with-Tabular-Foundation-Models) |
| FMSD @ ICML 2026 | [PerturbPFN: Probing the Limits of Synthetic Priors in Drug Perturbation Modelling](https://arxiv.org/abs/2607.23447) | — |
| ICLR 2025              | [KinPFN: Bayesian Approximation of RNA Folding Kinetics using Prior-Data Fitted Networks](https://openreview.net/forum?id=E1m5yGMOiV) | [Code](https://github.com/automl/KinPFN)                     |
| TCBBIO 2025            | [GPFN: Prior-Data Fitted Networks for Genomic Prediction](https://www.biorxiv.org/content/10.1101/2023.09.20.558648) | [Code](https://github.com/jubbens/gpfn)                      |

### All Papers

| Venue                  | Title                                                        | Code                                                         |
| :--------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| ICLR 2027 | [A Foundation Model for Policy In-Context Longitudinal Causal Effect Estimation](https://openreview.net/forum?id=hDeSNInVWk) | — |
| ICLR 2027 | [A Natively Differentially Private Foundation Model from Noisy Chebyshev Moments](https://openreview.net/forum?id=WNMMzIJwrn) | — |
| ICLR 2027 | [Adapting Linear-Time Architectures for Tabular In-Context Learning](https://openreview.net/forum?id=ci5rXZp0QI) | — |
| ICLR 2027 | [Amortized Off-Policy Evaluation for LLMs](https://openreview.net/forum?id=fFbZ3xcTAS) | — |
| ICLR 2027 | [Amortizing Causal Sensitivity Analysis via Prior Data-Fitted Networks](https://openreview.net/forum?id=LNDn6Nbr2h) | — |
| ICLR 2027 | [Amortizing Label Shift for In-Context Tabular Prediction](https://openreview.net/forum?id=ythPZ2iLaD) | — |
| ICLR 2027 | [Architecture Alignment with Sparse Priors in Tabular Foundation Models](https://arxiv.org/abs/2609.36883) | [Code](https://github.com/Tianqi-Zhao/ArchitecturePriorTFMs) |
| ICLR 2027 | [Beyond Oracle Headroom: Evaluating Context Selection in Tabular Foundation Models](https://openreview.net/forum?id=CdkSYmW4cu) | — |
| ICLR 2027 | [BrainPFN: Amortized Brain-Behaviour Prediction via Prior-Data Fitted Networks](https://openreview.net/forum?id=NXCIy3ulhn) | — |
| ICLR 2027 | [CARVEPrep: Model-Aware Data Preparation for Tabular Foundation Model Post-Training](https://openreview.net/forum?id=b46UkkoZIT) | — |
| ICLR 2027 | [Can Tabular Foundation Models Amortize Statistical Inference?](https://openreview.net/forum?id=ADtO50cFDC) | — |
| ICLR 2027 | [Characterizing Tabular Foundation Models in Early Literacy](https://openreview.net/forum?id=v7kG4uGXEJ) | — |
| ICLR 2027 | [Characterizing the Separability Gap in Prior-Data Fitted Networks](https://openreview.net/forum?id=m51bD7lgjx) | — |
| ICLR 2027 | [D-ICL: Decentralized In-Context Learning with Tabular Foundation Models](https://openreview.net/forum?id=iX1z5mIkuw) | — |
| ICLR 2027 | [DCD-PFN: A Decoupling-Aware Foundation Model for Causal Discovery](https://openreview.net/forum?id=FUSuNqVtsV) | — |
| ICLR 2027 | [Debiased Prior-Data Fitted Networks for Amortized Bayesian Semi-Parametric Inference](https://openreview.net/forum?id=IhddmioLtO) | — |
| ICLR 2027 | [Decision-TabPFN: Ordering Perishables under Unknown Demand Cycles](https://openreview.net/forum?id=bwDEyxc3jZ) | — |
| ICLR 2027 | [Differentially Private Adaptations for Tabular Foundation Models](https://openreview.net/forum?id=L0Kgn7Uyx4) | — |
| ICLR 2027 | [GeneICL: A Tabular Foundation Model for Bulk Transcriptomics](https://openreview.net/forum?id=vqXZRvGinH) | — |
| ICLR 2027 | [GradPAO: Gradient-Based Pseudo-Anomaly Optimization for Tabular Anomaly Detection](https://openreview.net/forum?id=ctKipVwyzz) | — |
| ICLR 2027 | [Graph Neural Diffusion as the Prior for In-Context Node Classification](https://openreview.net/forum?id=k6Pd98Z9pu) | — |
| ICLR 2027 | [Information-Set Confounding in Consistency Tests for Tabular Foundation Models](https://openreview.net/forum?id=x2qt73ys2A) | — |
| ICLR 2027 | [Joint Prior-Fitted Prediction for Partially Observed Multivariate Time Series](https://openreview.net/forum?id=74CvVWINcF) | — |
| ICLR 2027 | [LATTE: Bridging LLMs and Tabular Foundation Models for Tabular Learning with Strings](https://openreview.net/forum?id=ee5VY7QruR) | — |
| ICLR 2027 | [LPLP: Learning Patterns for Link Prediction from Context](https://openreview.net/forum?id=UiLIbJ9scW) | — |
| ICLR 2027 | [Learning to Fluctuate: Statistical Foundations for Causal Tabular Pretraining](https://openreview.net/forum?id=unrtjEkmHk) | — |
| ICLR 2027 | [LoopICL: Looping a single transformer block to solve tabular tasks](https://openreview.net/forum?id=27eKWCdSy4) | — |
| ICLR 2027 | [Looping in Context: Node Classification with Looped Prior-Fitted Networks](https://openreview.net/forum?id=Sp9jcZDRoC) | — |
| ICLR 2027 | [MT-Tab: Leveraging Inter-Target Dependencies in Tabular Foundation Models for Multi-Target Prediction](https://openreview.net/forum?id=CjfiLD0imi) | — |
| ICLR 2027 | [Mechanisms and Symmetries of Tabular Foundation Models](https://openreview.net/forum?id=23Wm3aUHF6) | — |
| ICLR 2027 | [MotherTree: Meta-learning on synthetic data improves decision tree training](https://openreview.net/forum?id=PqNmICxBkC) | — |
| ICLR 2027 | [OrbitTune: Input-Output Task-Orbit Symmetrization for Reliable Fine-Tuning of Tabular Foundation Models](https://openreview.net/forum?id=lQuqVt3b0c) | — |
| ICLR 2027 | [PFN-TS: Thompson Sampling for Contextual Bandits via Prior-Data Fitted Networks](https://openreview.net/forum?id=DOImDIPjJh) | — |
| ICLR 2027 | [Parameter-Efficient Distributionally Robust Adaptation of Tabular Foundation Models under Subpopulation Shift](https://openreview.net/forum?id=3jaT3mK0U5) | — |
| ICLR 2027 | [Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](https://openreview.net/forum?id=oCe9jXGzQE) | — |
| ICLR 2027 | [QuTab: A Single Mutable-State Transformer for Mechanistically Interpretable Tabular In-Context Learning](https://openreview.net/forum?id=ftyxA5CVXR) | — |
| ICLR 2027 | [Recursive Tabular Foundation Models Exhibit Behavior Consistent with Bayesian Model Selection](https://openreview.net/forum?id=pLMs1pNTwD) | — |
| ICLR 2027 | [Rethinking Tabular Foundation Models On Data Streams](https://openreview.net/forum?id=HoP6ZjH60r) | — |
| ICLR 2027 | [Row Selection in Context-Label Attacks on Tabular Foundation Models](https://openreview.net/forum?id=dCb3HntcgY) | — |
| ICLR 2027 | [Solver-Label-Free Pretraining for In-Context Primal Solution Prediction in ILPs](https://openreview.net/forum?id=NcylgTdPFB) | — |
| ICLR 2027 | [SurvICL: a Foundation Model for In-Context Survival Analysis](https://openreview.net/forum?id=KpUbdBhfy4) | — |
| ICLR 2027 | [TAFFY: A Task-Adaptive Tabular Foundation Model with In-Context Diversity](https://openreview.net/forum?id=kplY1m9O5W) | — |
| ICLR 2027 | [TICDA: Tabular In-Context Data attribution](https://openreview.net/forum?id=lmphORz8RT) | — |
| ICLR 2027 | [TabACE: Robust Inference in Tabular Foundation Models via Adaptive Context Ensembling](https://openreview.net/forum?id=uUsY8NUhFV) | — |
| ICLR 2027 | [TabFM-Auto: Self-Evolving Pipelines for Tabular Foundation Models](https://arxiv.org/abs/2609.37989) | — |
| ICLR 2027 | [TabMF: Learning Dataset Representations with Tabular Foundation Models](https://openreview.net/forum?id=A8VXqBzs74) | — |
| ICLR 2027 | [Tabular Foundation Models Are Effectively Shallow](https://openreview.net/forum?id=Zia17Ahafr) | — |
| ICLR 2027 | [Tabular In-Context Learning for Structural Generalization in Molecular Property Prediction](https://openreview.net/forum?id=xwnxpBcsr1) | — |
| ICLR 2027 | [Tabular Selective Attention](https://openreview.net/forum?id=WIVg3A3mBq) | — |
| ICLR 2027 | [TaskBridge: Bridging Unsupervised Tabular Anomaly Detection and In-Context Learning via Virtual Tasks](https://openreview.net/forum?id=9BAPF6L77V) | — |
| ICLR 2027 | [TimEE: End-to-end Time Series Classification via In-Context Learning](https://openreview.net/forum?id=OZXwQZJuMz) | — |
| ICLR 2027 | [Towards Principled Data Generation for Prior-Data Fitted Networks](https://openreview.net/forum?id=zm8rhu1kzf) | — |
| ICLR 2027 | [Vulnerable Sets Need Not Yield Reliable Pointwise Rankings: Wrong-Label Causal Vulnerability in Two Tabular Foundation-Model Readouts](https://openreview.net/forum?id=oKazreE5XQ) | — |
| ICLR 2027 | [What You Observe Determines How You Identify Causal Effects: Evaluating Causal Models across Observational Views](https://openreview.net/forum?id=A4D0Gz5VV2) | — |
| ICLR 2027 | [When Less Compute Is More: Adaptive Early Exit Improves Pretrained Outlier Detection](https://openreview.net/forum?id=4HiVB5eVlZ) | — |
| NeurIPS 2026 | [Auditing Privacy Leakage in Tabular Foundation Model Embeddings](https://openreview.net/forum?id=qLsP2gDvC0) | [Code](https://github.com/sprintml/PrivacyCliff) |
| NeurIPS 2026 | [Benchmarking Attention for Tabular Foundation Models](https://arxiv.org/abs/2609.31306) | [Code](https://github.com/SAP-samples/tabular-attention-benchmark) |
| NeurIPS 2026 | [Beyond IID: How General Are Tabular Foundation Models, Really?](https://arxiv.org/abs/2606.30410) | [Code](https://github.com/autogluon/tabarena) |
| NeurIPS 2026 | [CRUMB: Efficient Prior Fitted Network Inference via Distributionally Matched Context Batching](https://arxiv.org/abs/2606.11473) | — |
| NeurIPS 2026 | [DynaPFN: Zero-Shot Dynamical System Forecasting with Tabular Prior-Fitted Networks](https://openreview.net/forum?id=m581slK2rD) | [Code](https://github.com/chiararov/DynaPFN) |
| NeurIPS 2026 | [FlexTab: A Flexible Encoder-Decoder Architecture for In-Context Learning Across Diverse Tabular Tasks](https://arxiv.org/abs/2606.30336) | [Code](https://github.com/SAP-samples/flextab) |
| NeurIPS 2026 | [Learning Causal Orderings for In-Context Tabular Prediction](https://arxiv.org/abs/2605.22335) | — |
| NeurIPS 2026 | [MapPFN: Learning Causal Perturbation Maps in Context](https://arxiv.org/abs/2601.21092) | [Code](https://github.com/marvinsxtr/MapPFN) |
| NeurIPS 2026 | [PDE-PFN: Prior-Data Fitted Neural PDE Solver](https://arxiv.org/abs/2610.13334) | — |
| NeurIPS 2026 | [RAD-TFM: Robust and Domain-Adapted Tabular Foundation Models](https://openreview.net/forum?id=6dfLwFHIwj) | — |
| NeurIPS 2026 | [SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference](https://arxiv.org/abs/2605.15488) | [Code](https://github.com/rgklab/SurvivalPFN) |
| NeurIPS 2026 | [TabClustPFN: A Prior-Fitted Network for Tabular Data Clustering](https://arxiv.org/abs/2601.21656) | [Code](https://github.com/Tianqi-Zhao/TabClustPFN) |
| NeurIPS 2026 | [TabK: Amortized Bayesian Estimation of the Number of Clusters in Tabular Data](https://openreview.net/forum?id=vH1EUKvrHt) | [Code](https://github.com/mrbakhtyari/TabK) |
| NeurIPS 2026 | [Tabular Foundation Model for Generative Modelling](https://arxiv.org/abs/2605.09424) | [Code](https://github.com/SilenceX12138/TabFORGE) |
| NeurIPS 2026 | [TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting](https://arxiv.org/abs/2510.25502) | [Code](https://github.com/automl/TempoPFN) |
| NeurIPS 2026 | [Thompson Sampling using Prior-fitted Diffusion Transformers](https://openreview.net/forum?id=hRNiI7uR2f) | — |
| NeurIPS 2026 | [Understanding the Surprising Generalization Properties of Tabular Foundation Models](https://arxiv.org/abs/2608.17957) | — |
| NeurIPS 2026 | [When to Trust a PFN: Detecting Harmful Shift in Tabular Foundation Models](https://openreview.net/forum?id=ixQvsT5Hku) | — |
| NeurIPS 2026 | [Where Tabular Foundation Models Falter on Genetic Data: Datasets That Expose and Provide a Path to Address the Gap](https://openreview.net/forum?id=3qspmxVnC1) | [Code](https://github.com/ai4pm/Bridging-Ancestry-Gaps-in-Genomic-Risk-Prediction-with-Tabular-Foundation-Models) |
| Dec 2026 | [LightPFN 2: Hub-and-Spoke In-Context Learning for Tables with Millions of Rows](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf) | [Code](https://github.com/GioOtto/LightPFN) |
| arXiv 2026 | [Causilo 1.5 Technical Report](https://arxiv.org/abs/2612.08668) | [Code](https://github.com/nums-ai/causilo) |
| arXiv 2026 | [Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems](https://arxiv.org/abs/2612.02229) | [Code](https://github.com/hachure-ai/Lattice) |
| arXiv 2026 | [NVIDIA Kumo Tabular: Pushing the Accuracy–Efficiency Frontier for Tabular Prediction](https://arxiv.org/abs/2611.23001) | [Code](https://github.com/NVIDIA/structured-data-models) |
| arXiv 2026 | [Learning a Prior-Data Fitted Network for Graph Foundation Models via Structural Causal Model Priors](https://arxiv.org/abs/2610.38335) | [Code](https://anonymous.4open.science/r/GSCM-PFN-A3A3/) |
| arXiv 2026 | [TabFM: A Zero-Shot Foundation Model for Tabular Data](https://arxiv.org/abs/2609.37959) | [Code](https://github.com/google-research/tabfm) |
| arXiv 2026 | [Causilo Technical Report](https://arxiv.org/abs/2609.22866) | [Code](https://github.com/nums-ai/causilo) |
| arXiv 2026 | [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895) | [Code](https://github.com/PriorLabs/TabPFN) |
| arXiv 2026 | [LimiX-2: A Contextual Mechanism Network Towards General Structured-Data Intelligence](https://arxiv.org/abs/2609.17488) | [Code](https://github.com/limix-ldm/LimiX) |
| arXiv 2026 | [Xiaomi-TabLDM: A Tabular Foundation Model Technical Report](https://arxiv.org/abs/2609.03880) | [Code](https://github.com/xiaomi-research/xiaomi-tabldm) |
| arXiv 2026 | [EXAONE Tabular 1.0 : Technical Report](https://arxiv.org/abs/2608.25774) | [Code](https://github.com/LGAI-Research/EXAONE-Tabular) |
| arXiv 2026 | [Uncertainty Decomposition for Bayes-Filtered Transformers via Bayesian Predictive Inference](https://arxiv.org/abs/2602.04596) | [Code](https://github.com/weiyaw/ud4pfn) |
| Nature Communications 2026 | [A multi-fidelity tabular prior-data fitted network model for accurate prediction and uncertainty quantification](https://www.nature.com/articles/s41467-026-75163-w) | [Code](https://github.com/Rockou/MFTabPFN)         |
| FMSD @ ICML 2026 | [PerturbPFN: Probing the Limits of Synthetic Priors in Drug Perturbation Modelling](https://arxiv.org/abs/2607.23447) | — |
| KDD 2026               | [StablePFN: Stable Prediction with Causal-Aware Tabular Foundation Model](https://dl.acm.org/doi/10.1145/3770855.3818030) | [Code](https://github.com/GuanZhengkang/StablePFN)           |
| KDD 2026               | [Node4All: Learning Node Representation Beyond Datasets](https://github.com/dooho00/node4all/blob/main/docs/node4all_kdd_2026.pdf) | [Code](https://github.com/dooho00/node4all)                  |
| KDD 2026               | [One Sequential Recommendation Model Pretrained from Synthetic Priors Predicts Multiple Datasets](https://arxiv.org/abs/2606.15752) | [Code](https://zenodo.org/records/20403804)                  |
| KDD 2026               | [In-context Learning of Evolving Data Streams with Tabular Foundational Models](https://arxiv.org/abs/2502.16840) | —                                                            |
| SIGIR 2026             | [RecPFN: Prior-Fitted Networks for In-Context-Based Recommendations](https://arxiv.org/abs/2608.19735) | [Code](https://github.com/SAP-samples/tabular-ai-recpfn)     |
| arXiv 2026             | [TabPFN-3: Technical Report](https://arxiv.org/abs/2605.13986) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| arXiv 2026             | [OpenRFM: Dissecting Relational In-Context Learning](https://arxiv.org/abs/2606.04320) | —                                                            |
| arXiv 2026             | [VIP-COP: Context Optimization for Tabular Foundation Models](https://arxiv.org/abs/2605.12904) | —                                                            |
| arXiv 2026             | [Toward Privileged Foundation Models:LUPI for Accelerated and Improved Learning](https://arxiv.org/abs/2605.07799) | [Code](https://github.com/xyvivian/PIQL)                     |
| arXiv 2026             | [KGPFN: Unlocking the Potential of Knowledge Graph Foundation Model via In-Context Learning](https://arxiv.org/abs/2605.14907) | [Code](https://github.com/HKUST-KnowComp/KGPFN)              |
| arXiv 2026             | [TACTIC for Navigating the Unknown: Tabular Anomaly deteCTion via In-Context inference](https://arxiv.org/abs/2603.14171) | [Code](https://github.com/gmum/TACTIC)                       |
| ICML 2026 | [α-PFN: Fast Entropy Search via In-Context Learning](https://arxiv.org/abs/2606.07134) | [Code](https://github.com/automl/AlphaPFN) |
| ICML 2026 | [Unveiling Prior-Data Fitted Networks on Causal Effect Estimation: Pre-Training or Fine-Tuning](https://openreview.net/forum?id=YjPDsCH5zg) | — |
| ICML 2026              | [No Need to Train Your RDB Foundation Model](https://arxiv.org/abs/2602.13697) | [Code](https://github.com/HKUSHXLab/rdblearn)                |
| ICML 2026              | [Is One Layer Enough? Understanding Inference Dynamics in Tabular Foundation Models](https://arxiv.org/abs/2605.06510) | [Code](https://github.com/amirbalef/is_one_layer_enough)     |
| ICML 2026              | [End-to-End Compression for Tabular Foundation Models](https://arxiv.org/abs/2602.05649) | [Code](https://github.com/machinelearningnuremberg/TACO)     |
| ICML 2026              | [LimiX-2M: Mitigating Low-Rank Collapse and Attention Bottlenecks in Tabular Foundation Models](https://arxiv.org/abs/2606.04485) | [Code](https://github.com/limix-ldm-ai/LimiX)                |
| ICML 2026              | [TabICLv2: A better, faster, scalable, and open tabular foundation model](https://arxiv.org/abs/2602.11139) | [Code](https://github.com/soda-inria/tabicl)                 |
| ICML 2026              | [TabSwift: An Efficient Tabular Foundation Model with Row-Wise Attention](https://arxiv.org/abs/2606.07345) | [Code](https://github.com/LAMDA-Tabular/TabSwift)            |
| ICML 2026              | [Frequentist Consistency of Prior-Data Fitted Networks for Causal Inference](https://arxiv.org/abs/2603.12037) | [Code](https://github.com/Valentyn1997/freq-cons-pfns)       |
| ICML 2026              | [Mitigating Label Shift in Tabular In-Context Learning via Test-Time Posterior Adjustment](https://arxiv.org/abs/2605.04363) | [Code](https://github.com/seunghan96/DistPFN)                |
| ICML 2026              | [Relational In-Context Learning via Synthetic Pre-training with Structural Prior](https://arxiv.org/abs/2603.03805) | [Code](https://github.com/MuLabPKU/RDBPFN)                   |
| ICML 2026              | [PluRel: Synthetic Data unlocks Scaling Laws for Relational Foundation Models](https://arxiv.org/abs/2602.04029) | [Code](https://github.com/snap-stanford/plurel)              |
| ICML 2026              | [From Zero to Hero: Advancing Zero-Shot Foundation Models for Tabular Outlier Detection](https://arxiv.org/abs/2602.03018) | [Code](https://github.com/psorus/Outformer)                  |
| ICML 2026              | [GraphPFN: A Prior-Data Fitted Graph Foundation Model](https://arxiv.org/abs/2509.21489) | [Code](https://github.com/yandex-research/graphpfn)          |
| ICML 2026              | [Distribution Transformers: Fast Approximate Bayesian Inference With On-The-Fly Prior Adaptation](https://arxiv.org/abs/2502.02463) | [Code](https://github.com/GWhittle110/distribution-transformers) |
| ICML 2026              | [When Tabular Foundation Models Meet Strategic Tabular Data: A Prior Alignment Approach](https://arxiv.org/abs/2605.19662) | —                                                            |
| ICML 2026              | [Transformers Can Learn Posterior Predictive Distribution In-context](https://proceedings.mlr.press/v306/kang26h.html) | [Code](https://github.com/hun-learning94/transformer-uq) |
| ICML 2026              | [TabMGP: Martingale Posterior with TabPFN](https://arxiv.org/abs/2510.25154) | [Code](https://github.com/weiyaw/tabmgp) |
| arXiv 2026             | [Can Tabular Foundation Models Guide Exploration in Robot Policy Learning](https://arxiv.org/abs/2604.27667) | —                                                            |
| CVPR 2026              | [MultiModalPFN: Extending Prior-Data Fitted Networks for Multimodal Tabular Learning](https://arxiv.org/abs/2602.20223) | [Code](https://github.com/too-z/MultiModalPFN)               |
| arXiv 2026             | [FEAT: A Linear-Complexity Foundation Model for Extremely Large Structured Data](https://arxiv.org/abs/2603.16513) | —                                                            |
| arXiv 2026             | [FoMo X: Modular Explainability Signals for Outlier Detection Foundation Models](https://arxiv.org/abs/2603.17570) | [Code](https://github.com/psorus/FoMo-X)                     |
| arXiv 2026             | [Improving TabPFN's Synthetic Data Generation by Integrating Causal Structure](https://arxiv.org/abs/2603.10254) | [Code](https://github.com/DavideTugnoli/tabpfn-causal-synthetic) |
| arXiv 2026             | [Amortized Spectral Kernel Discovery via Prior-Data Fitted Network](https://arxiv.org/abs/2601.21731) | —                                                            |
| TSALM @ ICLR 2026      | [Interventional Time Series Priors for Causal Foundation Models](https://arxiv.org/abs/2603.11090) | [Code](https://github.com/thummd/CausalTimePrior)            |
| arXiv 2026             | [Time-Aware Prior Fitted Networks for Zero-Shot Forecasting with Exogenous Variables](https://arxiv.org/abs/2603.15802) | —                                                            |
| arXiv 2026             | [TFMLinker: Universal Link Predictor by Graph In-Context Learning with Tabular Foundation Models](https://arxiv.org/abs/2602.08592) | —                                                            |
| ICLR 2026              | [CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data](https://arxiv.org/abs/2508.02879) | [Code](https://github.com/ShifengXIE/CauKer)                 |
| ICLR 2026              | [Foundation Models for Causal Inference via Prior-Data Fitted Networks](https://arxiv.org/abs/2506.10914) | [Code](https://github.com/yccm/CausalFM)                     |
| ICLR 2026              | [GIT-BO: High-Dimensional Bayesian Optimization with Tabular Foundation Models](https://openreview.net/forum?id=9iTdKS4SRQ) | [Code](https://github.com/deepbiolab/gitbo)                  |
| ICLR 2026              | [Learning Posterior Predictive Distributions for Node Classification from Synthetic Graph Priors](https://openreview.net/forum?id=FmxRzlu0rT) | [Code](https://sites.google.com/view/nodepfn)                |
| ICLR 2026              | [Using maximal information auxiliary variables to improve synthetic data generation based on TabPFN foundation models](https://openreview.net/forum?id=6PkiUAcTWF) | —                                                            |
| ICLR 2026              | [Efficient Autoregressive Inference for Transformer Probabilistic Models](https://arxiv.org/abs/2510.09477) | [Code](https://github.com/acerbilab/transformer-ar-buffer)   |
| WWW 2026               | [Tabular Foundation Models are Strong Graph Anomaly Detectors](https://arxiv.org/abs/2601.17301) | [Code](https://github.com/Cloudy1225/TFM4GAD)                |
| WWW 2026               | [Causal Pre-training Under the Fairness Lens: An Empirical Study of TabPFN](https://arxiv.org/abs/2601.17912) | [Code](https://github.com/ql909/An-Empirical-Study-of-TabPFN) |
| WWW 2026               | [Exploring Fine-Tuning for Tabular Foundation Models](https://arxiv.org/abs/2601.09654) | —                                                            |
| WWW 2026               | [Orion-Bix: Bi-Axial Attention for Tabular In-Context Learning](https://arxiv.org/abs/2512.00181) | [Code](https://github.com/Lexsi-Labs/Orion-BiX)              |
| arXiv 2025             | [Can TabPFN Compete with GNNs for Node Classification via Graph Tabularization?](https://arxiv.org/pdf/2512.08798) | —                                                            |
| arXiv 2025             | [nanoTabPFN: A Lightweight and Educational Reimplementation of TabPFN](https://arxiv.org/abs/2511.03634) | [Code](https://github.com/automl/nanoTabPFN)                 |
| arXiv 2025             | [TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models](https://arxiv.org/abs/2511.08667) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| arXiv 2025             | [Amortized Causal Discovery with Prior-Fitted Networks](https://arxiv.org/abs/2512.11840) | —                                                            |
| arXiv 2025             | [Orion-MSP: Multi-Scale Sparse Attention for Tabular In-Context Learning](https://arxiv.org/abs/2511.02818) | [Code](https://github.com/Lexsi-Labs/Orion-MSP)              |
| arXiv 2025             | [TabTune: A Unified Library for Inference and Fine-Tuning Tabular Foundation Models](https://arxiv.org/abs/2511.02802) | [Code](https://github.com/Lexsi-Labs/TabTune)                |
| arXiv 2025             | [Transformers Can Do Bayesian Clustering](https://arxiv.org/abs/2510.24318) | [Code](https://github.com/pbhaskaran/Cluster-PFN)            |
| OpenReview             | [Task-Aligned Attention Retrieval for Scaling Tabular Foundation Models](https://openreview.net/forum?id=qBMNsGiE3u) | —                                                            |
| OpenReview             | [Large-Scale Pretraining Offers Modest Benefits for Tabular Transfer Learning](https://openreview.net/forum?id=G5zJaSxMGN) | —                                                            |
| OpenReview             | [RaBEL: Scale-Aware Radial-Basis Embeddings for Tabular Foundation Models](https://openreview.net/forum?id=odoTDh3QUk) | —                                                            |
| arXiv 2025             | [TabPFN: One Model to Rule Them All?](https://arxiv.org/abs/2505.20003) | [Code](https://github.com/qinglong-tian/tabpfn_study)        |
| arXiv 2025             | [TabImpute: Accurate and Fast Zero-Shot Missing-Data Imputation with a Pre-Trained Transformer](https://arxiv.org/abs/2510.02625) | [Code](https://github.com/jacobf18/tabular)                  |
| arXiv 2025             | [Decoupled-Value Attention for Prior-Data Fitted Networks: GP Inference for Physical Equations](https://arxiv.org/abs/2509.20950) | [Code](https://github.com/PSquare-Lab/DVA-PFN)               |
| arXiv 2025             | [Turning Tabular Foundation Models into Graph Foundation Models](https://arxiv.org/abs/2508.20906) | [Code](https://github.com/yandex-research/G2T-FM)            |
| arXiv 2025             | [Bringing Graphs to the Table: Zero-shot Node Classification via Tabular Foundation Models](https://arxiv.org/abs/2509.07143) | [Code](https://github.com/ahayler/tag)                       |
| arXiv 2025             | [LimiX: Unleashing Structured-Data Modeling Capability for Generalist Intelligence](https://arxiv.org/abs/2509.03505) | [Code](https://github.com/limix-ldm/LimiX)                   |
| arXiv 2025             | [Gradient Free Deep Reinforcement Learning With TabPFN](https://arxiv.org/abs/2509.11259) | —                                                            |
| arXiv 2025             | [Clustering by Attention: Leveraging Prior Fitted Transformers for Data Partitioning](https://arxiv.org/abs/2507.20369) | —                                                            |
| arXiv 2025             | [On Finetuning Tabular Foundation Models](https://arxiv.org/abs/2506.08982) | [Code](https://github.com/yandex-research/tabpfn-finetuning) |
| arXiv 2025             | [TabPFN-Wide: Continued Pre-Training for Extreme Feature Counts](https://arxiv.org/abs/2510.06162) | [Code](https://github.com/pfeiferAI/TabPFN-Wide)             |
| arXiv 2025             | [Chunked TabPFN: Exact Training-Free In-Context Learning for Long-Context Tabular Data](https://arxiv.org/abs/2509.00326) | [Code](https://github.com/mrsergazinov/chunk_tabpfn)         |
| arXiv 2025             | [From Tables to Time: How TabPFN-v2 Outperforms Specialized Time Series Forecasting Models](https://arxiv.org/abs/2501.02945) | [Code](https://github.com/PriorLabs/tabpfn-time-series)      |
| arXiv 2025             | [Realistic Evaluation of TabPFN v2 in Open Environments](https://arxiv.org/abs/2505.16226) | [Code](https://anonymous.4open.science/r/tabpfn-ood-4E65)    |
| SSRN 2025              | [MultiTabPFN: Codebook-based Extensions of TabPFN for High-Class-Count Tabular Classification](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5545797) | —                                                            |
| TCBBIO 2025            | [GPFN: Prior-Data Fitted Networks for Genomic Prediction](https://www.biorxiv.org/content/10.1101/2023.09.20.558648) | [Code](https://github.com/jubbens/gpfn)                      |
| RML @ NeurIPS 2025     | [Robust Multi-task Modeling for Bayesian Optimization via In-Context Learning](https://openreview.net/forum?id=iwqJLEPgvF) | —                                                            |
| NeurIPS 2025               | [When and How Unlabeled Data Provably Improve In-Context Learning](https://arxiv.org/abs/2506.15329) | —                                                            |
| NeurIPS 2025           | [TabSTAR: A Tabular Foundation Model for Tabular Data with Text Fields](https://arxiv.org/abs/2505.18125) | [Code](https://github.com/alanarazi7/TabSTAR)    |
| NeurIPS 2025           | [Mitra: Mixed Synthetic Priors for Enhancing Tabular Foundation Models](https://www.amazon.science/blog/mitra-mixed-synthetic-priors-for-enhancing-tabular-foundation-models) | [Code](https://huggingface.co/autogluon/mitra-classifier)    |
| NeurIPS 2025           | [Effortless, Simulation-Efficient Bayesian Inference using Tabular Foundation Models](https://arxiv.org/abs/2504.17660) | [Code](https://github.com/mackelab/npe-pfn)                  |
| NeurIPS 2025           | [Do-PFN: In-context Learning for Causal Effect Estimation](https://arxiv.org/abs/2506.06039) | [Code](https://github.com/jr2021/Do-PFN)                     |
| NeurIPS 2025           | [ConTextTab: A Semantics-Aware Tabular In-Context Learner](https://arxiv.org/abs/2506.10707) | [Code](https://github.com/SAP-samples/contexttab)            |
| NeurIPS 2025           | [ZEUS: Zero-shot Embeddings for Unsupervised Separation of Tabular Data](https://arxiv.org/abs/2505.10704) | [Code](https://github.com/gmum/zeus)                         |
| NeurIPS 2025           | [TabDPT: An Open Tabular Foundation Model](https://arxiv.org/abs/2410.18164) | [Code](https://github.com/layer6ai-labs/TabDPT-inference)    |
| NeurIPS 2025           | [CausalPFN: Amortized Causal Effect Estimation via In-Context Learning](https://arxiv.org/abs/2506.07918) | [Code](https://github.com/vdblm/CausalPFN)                   |
| NeurIPS 2025           | [A Closer Look at TabPFN v2: Understanding Its Strengths and Extending Its Capabilities](https://arxiv.org/abs/2502.17361) | —                                                            |
| NeurIPS 2025           | [EquiTabPFN: A Target-Permutation Equivariant Prior Fitted Networks](https://arxiv.org/abs/2502.06684) | [Code](https://github.com/geoalgo/equitabpfn)                |
| ECAI 2025              | [In-Context Decision Making for Optimizing Complex AutoML Pipelines](https://arxiv.org/abs/2508.13657) | [Code](https://github.com/amirbalef/CASHPlus)                |
| FMSD @ ICML 2025       | [State-Space Models for Tabular Prior-Data Fitted Networks](https://arxiv.org/abs/2510.14573) | [Code](https://github.com/felixmkoch/Structured-State-Space-Models-for-PFNs) |
| FMSD @ ICML 2025       | [Real-TabPFN: Improving Tabular Foundation Models via Continued Pre-training With Real-World Data](https://arxiv.org/abs/2507.03971) | —                                                            |
| FMSD @ ICML 2025       | [From Tabular to Time Series: Can TabPFN Handle Mixed Data? A Study on PhysioNet](https://openreview.net/forum?id=HVugmZyXbd) | —                                                            |
| FMSD @ ICML 2025       | [Early Stopping Tabular In-Context Learning](https://arxiv.org/abs/2506.21387) | —                                                            |
| FMSD @ ICML 2025       | [Explore the Time Series Forecasting Potential of TabPFN Leveraging the Intrinsic Periodicity of Data](https://openreview.net/forum?id=7JGD1kNlzU) | [Code](https://github.com/sibo-cai/TabPFN-TSP)               |
| ICML 2025              | [Position: The Future of Bayesian Prediction Is Prior-Fitted](https://arxiv.org/abs/2505.23947) | —                                                            |
| ICML 2025              | [Bayesian Neural Scaling Law Extrapolation with Prior-Data Fitted Networks](https://arxiv.org/abs/2505.23032) | [Code]([DongWooLee-Eli/nslpfn](https://github.com/DongWooLee-Eli/nslpfn)) |
| ICML 2025              | [Zero-shot Meta-learning for Tabular Prediction Tasks with Adversarially Pre-trained Transformer](https://arxiv.org/abs/2502.04573) | [Code](https://github.com/yulun-rayn/APT)                    |
| ICML 2025              | [TabPFN-Unleashed: A Scalable and Effective Solution to Tabular Prediction](https://proceedings.mlr.press/v267/liu25cn.html) | [Code](https://github.com/LAMDA-Tabular/BETA)                |
| ICML 2025              | [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://arxiv.org/abs/2502.05564) | [Code](https://github.com/soda-inria/tabicl)                 |
| ICML 2025              | [TabFlex: Scaling Tabular Learning to Millions with Linear Attention](https://arxiv.org/abs/2506.05584v1) | [Code](https://github.com/tuanqdinh/ICML25_TabFlex)          |
| ICML 2025              | [FairPFN: A Tabular Foundation Model for Causal Fairness](https://arxiv.org/abs/2506.07049) | [Code](https://github.com/jr2021/FairPFN)                    |
| ICML 2025              | [Can Transformers Learn Full Bayesian Inference in Context?](https://arxiv.org/abs/2501.16825) | [Code](https://github.com/ArikReuter/ICL_for_Full_Bayesian_Inference) |
| AISTATS 2025           | [Prior-Fitted Networks Scale to Larger Datasets When Treated as Weak Learners](https://arxiv.org/abs/2503.01256) | [Code](https://github.com/yxzwang/BoostPFN)                  |
| TMLR 2025              | [FoMo-0D: A Foundation Model for Zero-shot Tabular Outlier Detection](https://arxiv.org/abs/2409.05672) | [Code](https://github.com/A-Chicharito-S/FoMo-0D)            |
| AABI @ ICLR 2025       | [Uncertainty Quantification for Prior-Data Fitted Networks using Martingale Posteriors](https://arxiv.org/abs/2505.11325) | —                                                            |
| ICLR 2025              | [Mixture of In-Context Prompters for Tabular PFNs](https://arxiv.org/abs/2405.16156) | —                                                            |
| ICLR 2025              | [KinPFN: Bayesian Approximation of RNA Folding Kinetics using Prior-Data Fitted Networks](https://openreview.net/forum?id=E1m5yGMOiV) | [Code](https://github.com/automl/KinPFN)                     |
| AAAI 2025              | [TimePFN: Effective Multivariate Time Series Forecasting with Synthetic Data](https://arxiv.org/abs/2502.16294) | [Code](https://github.com/egetaga/TimePFN)                   |
| ICLR 2025              | [MotherNet: Fast Training and Inference via Hyper-Network Transformers](https://arxiv.org/abs/2312.08598) | [Code](https://github.com/microsoft/ticl)                    |
| Nature 2025            | [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| OpenReview             | [Attic: A New Architecture for Tabular In-Context Learning Transformers](https://openreview.net/forum?id=DSl9sSuUhp) | [Code](https://openreview.net/attachment?id=DSl9sSuUhp&name=supplementary_material) |
| arXiv 2024             | [LaT-PFN: A Joint Embedding Predictive Architecture for In-context Time-series Forecasting](https://arxiv.org/abs/2405.10093) | [Code](https://github.com/StijnVerdenius/Lat-PFN)            |
| arXiv 2024             | [Fine-tuned In-Context Learning Transformers are Excellent Tabular Data Classifiers](https://arxiv.org/abs/2405.13396) | [Code](https://openreview.net/attachment?id=pE0UM18TQh&name=supplementary_material) |
| arXiv 2024             | [Tokenize Features, Enhancing Tables: The FT-TabPFN Model for Tabular Classification](https://arxiv.org/abs/2406.06891) | [Code](https://github.com/ds-brx/seminar-LLMTab-FTtabpfn)    |
| xAI 2024               | [Interpretable Machine Learning for TabPFN](https://arxiv.org/abs/2403.10923) | [Code](https://github.com/david-rundel/tabpfn_iml)           |
| TSALM @ NeurIPS 2024   | [Mamba4Cast: Efficient Zero-Shot Time Series Forecasting with State Space Models](https://openreview.net/forum?id=YBOQ5HnzI6) | [Code](https://github.com/automl/Mamba4Cast)                 |
| TRL @ NeurIPS 2024     | [GAMformer: Bridging Tabular Foundation Models and Interpretable Machine Learning](https://openreview.net/forum?id=5Taa8ZaZ5o) | —                                                            |
| TRL @ NeurIPS 2024     | [Adapting TabPFN for Zero-Inflated Metagenomic Data](https://openreview.net/forum?id=3I0bVvUj25#discussion) | —                                                            |
| TRL @ NeurIPS 2024     | [Towards Localization via Data Embedding for TabPFN](https://openreview.net/forum?id=LFyQyV5HxQ) | —                                                            |
| TRL @ NeurIPS 2024     | [Exploration of autoregressive models for in-context learning on tabular data](https://openreview.net/forum?id=4dOJ0PRY7R) | —                                                            |
| NeurIPS 2024           | [TuneTables: Context Optimization for Scalable Prior-Data Fitted Networks](https://arxiv.org/abs/2402.11137) | [Code](https://github.com/penfever/TuneTables)               |
| NeurIPS 2024           | [Retrieval & Fine-Tuning for In-Context Tabular Models](https://proceedings.nips.cc/paper_files/paper/2024/hash/c40daf14d7a6469e65116507c21faeb7-Abstract-Conference.html) | [Code](https://github.com/layer6ai-labs/LoCalPFN)            |
| NeurIPS 2024           | [Drift-Resilient TabPFN: In-Context Learning Temporal Distribution Shifts on Tabular Data](https://arxiv.org/abs/2411.10634) | [Code](https://github.com/automl/Drift-Resilient_TabPFN)     |
| NeurIPS 2024           | [TabEBM: A Tabular Data Augmentation Method with Distinct Class-Specific Energy-Based Models](https://arxiv.org/abs/2409.16118) | [Code](https://github.com/andreimargeloiu/TabEBM)            |
| ICL @ ICML 2024        | [TabMDA: Tabular Manifold Data Augmentation for Any Classifier using Transformers with In-context Subsetting](https://arxiv.org/abs/2406.01805) | [Code](https://github.com/AdrianBZG/TabMDA)                  |
| ICML 2024              | [In-Context Freeze-Thaw Bayesian Optimization for Hyperparameter Optimization](https://arxiv.org/abs/2404.16795) | [Code](https://github.com/automl/ifBO)                       |
| ME-FoMo @ ICLR 2024    | [In-Context Data Distillation with TabPFN](https://arxiv.org/abs/2402.06971) | —                                                            |
| Blogposts  @ ICLR 2024 | [What exactly has TabPFN learned to do?](https://arxiv.org/abs/2502.08978) | [Code](https://github.com/calvinmccarter/tabpfn-eval)        |
| TRL @ NeurIPS 2023     | [Scaling TabPFN: Sketching and Feature Selection for Tabular Prior-Data Fitted Networks](https://arxiv.org/abs/2311.10609) | [Code](https://github.com/penfever/TuneTables)               |
| TRL @ NeurIPS 2023     | [Fine-Tuning the Retrieval Mechanism for Tabular Deep Learning](https://arxiv.org/abs/2311.07343) | —                                                            |
| TRL @ NeurIPS 2023     | [TabPFGen -- Tabular Data Generation with TabPFN](https://arxiv.org/abs/2406.05216) | [Code](https://github.com/sebhaan/TabPFGen)                  |
| NeurIPS 2023           | [Efficient Bayesian Learning Curve Extrapolation using Prior-Data Fitted Networks](https://arxiv.org/abs/2310.20447) | [Code](https://github.com/automl/lcpfn)                      |
| NeurIPS 2023           | [ForecastPFN: Synthetically-Trained Zero-Shot Forecasting](https://arxiv.org/abs/2311.01933) | [Code](https://github.com/abacusai/ForecastPFN)              |
| ICML 2023              | [PFNs4BO: In-Context Learning for Bayesian Optimization](https://arxiv.org/abs/2305.17535) | [Code](https://github.com/automl/PFNs4BO)                    |
| ICML 2023              | [Statistical Foundations of Prior-Data Fitted Networks](https://arxiv.org/abs/2305.11097) | [Code](https://gist.github.com/tnagler/62f6ce1f996333c799c81f1aef147e72) |
| ICLR 2023              | [TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second](https://arxiv.org/abs/2207.01848) | [Code](https://github.com/PriorLabs/TabPFN)                  |
| ICLR 2022              | [Transformers Can Do Bayesian Inference](https://arxiv.org/abs/2112.10510) | [Code](https://github.com/automl/TransformersCanDoBayesianInference) |



## GitHub Repositories

| Repository                                                   | Description                                                  |
| :----------------------------------------------------------- | :----------------------------------------------------------- |
| **[`automl/PFNs`](https://github.com/automl/PFNs)**          | Canonical PFN implementation; synthetic task generation, Bayesian inference via transformers. |
| **[`google-research/tabfm`](https://github.com/google-research/tabfm)** | A pretrained tabular foundation model developed by Google Research for tabular data regression and classification. |
| **[`nums-ai/causilo`](https://github.com/nums-ai/causilo)** | Causilo 1.5: open-weight tabular foundation model for zero-shot classification and regression. |
| **[`hachure-ai/Lattice`](https://github.com/hachure-ai/Lattice)** | Lattice family of tabular foundation models for in-context classification, regression, and multi-output prediction. |
| **[`GioOtto/LightPFN`](https://github.com/GioOtto/LightPFN)** | Lightweight synthetic-data tabular foundation models for classification and quantile regression, designed for scalable GPU inference. |
| **[`PriorLabs/TabPFN`](https://github.com/PriorLabs/TabPFN)** | Official Tabular PFN implementation (classification + regression) |
| **[`automl/nanoTabPFN`](https://github.com/automl/nanoTabPFN)** | Lightweight and educational reimplementation of TabPFN       |
| **[`PriorLabs/tabpfn-extensions`](https://github.com/PriorLabs/tabpfn-extensions)** | Extensions: interpretability, more classes, imputation, and analysis tools |
| **[`PriorLabs/awesome-tabpfn`](https://github.com/PriorLabs/awesome-tabpfn)** | Community-curated list of TabPFN applications and papers     |
| **[`PriorLabs/tabpfn-time-series`](https://github.com/PriorLabs/tabpfn-time-series)** | Time-series adaptation of TabPFN                             |
| **[`david-rundel/tabpfn_iml`](https://github.com/david-rundel/tabpfn_iml)** | Interpretability module for TabPFN (SHAP, feature attribution) |
| **[`abacusai/ForecastPFN`](https://github.com/abacusai/ForecastPFN)** | PFN for zero-shot time-series forecasting                    |
| **[`soda-inria/tabicl`](https://github.com/soda-inria/tabicl)** | a more scalable tabular foundation model                     |
| **[`limix-ldm/LimiX`](https://github.com/limix-ldm/LimiX)**  | LimiX: a tabular foundation model generalizing TabPFN        |
| **[`Lexsi-Labs/TabTune`](https://github.com/Lexsi-Labs/TabTune)** | Unified scikit-learn-compatible library for inference and fine-tuning of tabular foundation models (zero-shot, meta-learning, SFT, PEFT) with calibration/fairness evaluation |
| **[`autogluon/tabrepo`](https://github.com/autogluon/tabrepo)** | Living benchmark for tabular ML; includes foundation-model baselines |
| **[`autogluon/autogluon`](https://github.com/autogluon/autogluon)** | End-to-end AutoML framework supporting tabular, time-series, and multimodal data; often used as benchmark in PFN/TabPFN work |



## Contributing

Contributions are welcome!

- Add papers, repos, or tutorials.
- Fix broken links.  
- Suggest new categories.  



## License & Credits

This list aggregates publicly available PFN-related resources. Each work retains its own license and citation requirements. If you use these resources, please cite the corresponding paper and repository.
