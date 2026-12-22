# ML-RU — a machine learning handbook

What is worth knowing, which algorithms and frameworks exist, and where to learn.

- [Fundamentals](#fundamentals)
- [Classical algorithms](#classical-algorithms)
- [Deep learning](#deep-learning)
- [LLMs and generative AI](#llms-and-generative-ai)
- [Production, MLOps and law](#production-mlops-and-law)
- [Frameworks and tools](#frameworks-and-tools)
- [Resources](#resources)
- [Full catalog by language](#full-catalog-by-language)

## Fundamentals

### What machine learning is

The program is not given rules by a person. It fits the parameters of a model to data so that the error goes down. A model is worth its quality on **new** data, not on the data it was trained on.

| Type | What the data has | Example tasks |
|---|---|---|
| Supervised | objects and correct answers | classification, regression, ranking |
| Unsupervised | objects only | clustering, dimensionality reduction, anomaly detection |
| Self-supervised | answers are built from the data itself | predict the next word, restore part of an image |
| Reinforcement | an agent, actions, a reward | games, control, LLM fine-tuning |

**First ask whether you need ML at all.** If a rule, an SQL query or a formula solves the task, use that: it is cheaper, explainable and does not drift.

### Math: the minimum

- **Linear algebra:** vectors, matrices, multiplication, eigenvalues, SVD.
- **Derivatives:** the gradient, the chain rule (backpropagation stands on it).
- **Probability:** conditional probability, Bayes' theorem, common distributions, expectation, variance.
- **Statistics:** estimators, confidence intervals, hypothesis testing, maximum likelihood.
- **Optimization:** gradient descent, stochastic gradient descent, Adam, regularization.

### How to work on a task

1. **State the goal in money or actions.** Which decision changes because of the prediction? Which mistake costs more?
2. **Choose the metric** before training.
3. **Data:** where it comes from, who labelled it, whether you may legally use it, whether the same features will be available at prediction time.
4. **Split** into train / validation / test.
5. **Baseline:** the mean, the most frequent class, logistic regression.
6. **Add complexity** only if it beats the baseline on validation.
7. **Test** once, at the end.
8. **Production and monitoring** — see [Production, MLOps and law](#production-mlops-and-law).

### Splitting and leakage

Leakage is when the model sees during training something it will not know in real use. It is the most common cause of "99% accuracy" that vanishes in production.

- Split time series data **by time**, not at random.
- If one customer or patient has many rows, keep them all in one part (group split).
- Fit normalization, imputation and feature selection **on train only** (in scikit-learn, with `Pipeline`).
- Remove any feature that appears after the event you predict.
- Remove duplicates shared by train and test.
- With little data, use cross-validation.

### Metrics

**Classification.** TP, FP, TN, FN — everything else comes from these.

| Metric | What it shows | When |
|---|---|---|
| Accuracy | share of correct answers | only with balanced classes |
| Precision | how many of the found ones are right | false alarms are costly |
| Recall | how many of the needed ones are found | misses are costly |
| F1 | harmonic mean of the two above | you need one balanced number |
| ROC-AUC | ranking quality | comparing models |
| PR-AUC | the same, focused on the rare class | strong imbalance |
| Log loss, Brier | quality of probabilities | probabilities feed into calculations |

A threshold of 0.5 is not mandatory: pick it on validation by the cost of mistakes.

**Regression:** MAE (robust to outliers), RMSE (penalizes big misses), R², MAPE (breaks near zero).

**Ranking and search:** precision@k, recall@k, NDCG, MRR.

Always look at the metric by slice (regions, groups of people, new and old customers): the average can hide a failure.

### Overfitting and underfitting

- **Underfitting:** bad on both train and validation → a stronger model, better features.
- **Overfitting:** good on train, bad on validation → more data, regularization (L1, L2, dropout), a simpler model, early stopping, augmentation.

### Learning path

1. Python, NumPy, pandas, SQL, git.
2. This section and [classical algorithms](#classical-algorithms) with scikit-learn.
3. One real project, from data to a running service.
4. [Deep learning](#deep-learning) with PyTorch.
5. [LLMs](#llms-and-generative-ai) or another specialization: vision, speech, time series, recommendations.
6. [Production and MLOps](#production-mlops-and-law).

Courses and books are under [resources](#resources).

## Classical algorithms

On tabular data this is still the working tool: gradient-boosted trees often match or beat neural networks, and cost less.

The set of basic topics follows the learning repository [wepe/MachineLearning](https://github.com/wepe/MachineLearning) (NumPy implementations, notes in Chinese, code from 2017), extended with what it lacks. To run things, use [scikit-learn](https://scikit-learn.org/stable/user_guide.html).

### What to choose

| Task | Start with | Then |
|---|---|---|
| Table, class or number | linear / logistic regression | random forest, CatBoost, LightGBM, XGBoost |
| Short texts | TF-IDF + logistic regression | embeddings, a transformer |
| Segmentation without labels | k-means | GMM, HDBSCAN |
| Visualizing many features | PCA | t-SNE, UMAP |
| Anomalies | thresholds and statistics | Isolation Forest |
| Time series | "same as last season" | exponential smoothing, ARIMA, boosting on lags |
| Recommendations | most popular items | matrix factorization, two-tower models |

### Linear regression

`ŷ = w·x + b`, minimizing the mean squared error. Fast and explainable. Sensitive to outliers and correlated features.

- **Ridge (L2)** shrinks the weights and stabilizes the solution.
- **Lasso (L1)** sets some weights to zero, which selects features.

Scale the features before regularizing.

### Logistic regression

`p = σ(w·x + b)`, where `σ(z) = 1 / (1 + e^(−z))`; minimizes log loss. Despite the name, it is a classifier. It gives probabilities; for many classes, use softmax.

### k nearest neighbors (kNN)

The answer is a vote or an average over the k closest objects. There is no training, but prediction is expensive. Scaling is required; in high dimensions distances lose meaning.

### Naive Bayes

Computes `P(class) · ∏ P(feature | class)`, assuming the features are independent. Add logarithms instead of multiplying probabilities, and use Laplace smoothing. Good for text and as a baseline.

### Decision trees

A sequence of questions "is the feature below a threshold?". Splits are chosen by entropy (ID3, C4.5) or the Gini index (CART). No scaling needed and readable by eye, but a single tree overfits easily.

### Ensembles

- **Random forest:** many trees on random subsets of rows and features, answers averaged. Few settings, hard to get wrong.
- **Gradient boosting:** trees are built one after another, each fixing the errors of the previous ones. Usually the best quality on tables; watch the learning rate, the number of trees (early stopping) and the depth.

### Support vector machines (SVM)

Looks for the separating hyperplane with the widest margin. Kernels (RBF, polynomial) give a non-linear boundary. Strong on small and medium data, scales poorly with the number of objects.

### k-means

Repeat: assign each object to the nearest center → recompute the centers. You have to set k (elbow, silhouette); k-means++ initialization is better. Assumes compact clusters of similar size.

### Gaussian mixtures and EM

Soft clustering: each object belongs to clusters with probabilities. EM alternates between estimating memberships (E) and distribution parameters (M).

### PCA and related methods

PCA finds the directions of largest variance (through the SVD of the centered matrix). **LDA** uses labels and finds the directions that separate classes. **t-SNE** and **UMAP** are for pictures: distances between far-apart clusters on them mean little.

### Feature preparation

- Missing values: fill them and add a "was missing" feature.
- Categories: one-hot, target encoding (only inside folds, otherwise it leaks), or CatBoost's built-in handling.
- Dates: day of week, month, time since the last event.
- Class imbalance: class weights and threshold choice; resample train only.

### Explainability

Permutation importance, SHAP, partial dependence. They explain the **model**, not causes in the world: correlation does not become causation.

## Deep learning

### How it works

A neural network is a chain of layers "multiply by a matrix → non-linearity" (ReLU, GELU). Training: forward pass → loss function → backpropagation of gradients → optimizer step (SGD with momentum, AdamW). Repeat over mini-batches.

### Architectures

| Architecture | Where it is used | Idea |
|---|---|---|
| MLP | tables, model "heads" | fully connected layers |
| CNN | images, signals | shared convolutions over neighbouring patches; ResNet added skip connections |
| RNN, LSTM, GRU | sequences (historically) | a hidden state carried step by step |
| Transformer | text, vision, speech, multimodal | attention: every element looks at the others |
| State-space (Mamba and others) | long sequences | cost linear in length |
| Diffusion models | image, video and audio generation | learn to remove noise |
| GNN | graphs, molecules, relations | message passing between nodes |
| Autoencoders, VAE | compression, generation | encode and reconstruct |

### In practice

1. **Do not train from scratch.** Take a pretrained model and fine-tune it (transfer learning).
2. Check that the model can overfit a single batch — this catches bugs in the code.
3. The learning rate is the first parameter to tune; you usually need warmup and a gradual decrease.
4. Watch both loss curves, train and validation.
5. Out of memory: smaller batch with gradient accumulation, mixed precision, gradient checkpointing.
6. Pin the versions of data, code, dependencies and the seed.

### If the loss is NaN or does not go down

Check: data and labels (look at a batch with your own eyes), input normalization, learning rate, `train()` / `eval()` modes, zeroing of gradients, and that the loss function gets logits where it expects them.

### Hardware

- Laptop or CPU: study and small models.
- GPU: everything else; the bottleneck is most often video memory.
- Several GPUs: DDP/FSDP in PyTorch, DeepSpeed, Megatron-LM.
- Apple Silicon: PyTorch (MPS) or MLX.

Frameworks are in a [separate table](#frameworks-and-tools). For new projects, default to PyTorch.

## LLMs and generative AI

Models and their rankings change faster than any handbook, so this section is about principles.

### How it works

Text is cut into **tokens**. A transformer predicts the next token from the previous ones. **Pretraining** on a huge corpus gives knowledge and language; **fine-tuning** on instructions and preferences (SFT, DPO, RL) turns it into an assistant. The **context window** is how many tokens the model sees at once. A model can be confidently wrong (hallucinations): it is not a database of facts.

### Which model to take

| Option | Pros | Cons |
|---|---|---|
| Commercial API (Claude, GPT, Gemini) | quality, no infrastructure of your own | data goes to the provider, price per token, dependency |
| Open weights (Llama, Qwen, DeepSeek, Mistral, Gemma and others) | control, data stays with you | needs GPUs and operations; each model has its own license |

"Open weights" does not mean "open source": read the license of the specific model.

### What to try, and in what order

1. **A good prompt:** task, context, answer format, examples.
2. **Structured output** (JSON by schema) checked by code.
3. **RAG**, if you need your own or fresh facts.
4. **Tools and agents**, if you need actions and not only answers.
5. **Fine-tuning**, if you need a stable style or a narrow task and have hundreds of good examples or more. Fine-tuning is a poor way to add facts.

### RAG

Documents → chunks → embeddings → vector or hybrid search (plus BM25) → reranking → model answer with links to sources. Quality is lost more often in search than in generation: measure search recall separately. Check access rights **at the search step**, so the model never sees other people's documents.

### Agents

An agent is a loop: the model picks a tool, code runs it, the result goes back into the context. [MCP](https://modelcontextprotocol.io) is an open protocol for connecting tools. Start with an ordinary pipeline; you need an agent when the steps are not known in advance. Limit its permissions, number of steps and spending.

### Fine-tuning

- **LoRA / QLoRA:** small add-ons to the weights are trained; cheap on memory.
- **Distillation:** a small model learns from the answers of a big one (check that the terms allow it).
- **Quantization** (8 or 4 bit): less memory, slightly lower quality; measure the loss.

### Evaluation

Build your own set from real requests with the expected result and run it on every change of prompt or model. Check by code everything that code can check. If another model is the judge, compare its scores with human ones. Public benchmarks are good for a first selection, not for a decision.

### Security

- **Prompt injection:** text from an email, web page or document may contain "instructions". Treat it as untrusted data; do not give an agent secrets, outside input and a channel to the outside at the same time.
- Model output is untrusted input too: do not execute it or put it into SQL or HTML without checks.
- Do not send personal data or secrets where the contract and the law do not allow it.
- Threat checklist: [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/).

## Production, MLOps and law

### What a running model must have

- **Reproducibility:** versions of code, data, model and environment.
- **Model registry:** what is running now, who released it, how to roll back.
- **Automated pipeline:** data → checks → training → evaluation → release.
- **The same features** in training and prediction (otherwise training-serving skew).
- **Safe release:** shadow, canary or A/B, and a rollback plan.
- **Monitoring:** latency, errors, cost, distributions of inputs and answers, quality as labels arrive.
- **An owner** who answers when the model starts to get things wrong.

### Drift

The world changes: the input data (data drift) or the link between input and answer (concept drift). Retrain on a schedule or on a monitoring signal, and each time compare with the current model.

### Ways to serve predictions

| Way | When |
|---|---|
| Batch (on a schedule) | the answer is not needed right away — the simplest and cheapest |
| Online (a service) | the answer is needed at request time |
| Streaming | reacting to events |
| On device | no network, privacy, low latency |

### Supply chain security

- `pickle` files run arbitrary code when loaded. Take weights only from trusted sources and prefer [safetensors](https://github.com/huggingface/safetensors).
- Pin versions and checksums of dependencies and models.
- Keep secrets in a secret store, not in code or images.

### Law (EU and Norway)

This is orientation, not legal advice. As of December 2026.

- **GDPR:** a legal basis for processing, data minimization, rights of access and erasure, special rules for automated decisions about people (Art. 22), an impact assessment (DPIA) when the risk is high.
- **EU AI Act** ([Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)): the rules depend on the risk level — prohibited practices, high-risk systems, transparency duties, general-purpose models.
- **Postponement (Digital Omnibus on AI, [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744/oj)):** requirements for high-risk systems in Annex III apply from **2 December 2027**, for those built into regulated products (Annex I) from **2 August 2028**. Transparency duties (Art. 50) were largely not postponed; generative systems placed on the market before 2 August 2026 must comply with Art. 50(2) by **2 December 2026**. The new prohibitions added to Art. 5 also apply from that date.
- **Norway:** the AI Act applies through the EEA and a national law (KI-loven). As of December 2026 it is, according to the secondary sources found, not yet in force; check [regjeringen.no](https://www.regjeringen.no) and [stortinget.no](https://www.stortinget.no).
- **NIS2** covers cybersecurity of essential and important organizations. The **Cyber Resilience Act** covers security of products with digital elements.

### Responsible use

Check quality across groups of people, document the purpose and limits of the model (model card), and give people a way to contest a decision.

Tools are in the [framework table](#frameworks-and-tools), sections "MLOps", "Running models", "Evaluation".

## Frameworks and tools

<!-- frameworks:start -->
Selected by hand. Stars, license, last commit date and activity come from the GitHub API on 2026-12-22. Check the license in the repository itself before using a tool in a product: model weights often have a different license than the code.

### Data and computing

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [NumPy](https://github.com/numpy/numpy) | Arrays and linear algebra, the base of the whole stack | 33.8k | see repo | 2026-12-22 | active |
| [SciPy](https://github.com/scipy/scipy) | Scientific computing: optimization, statistics, sparse matrices | 15.3k | BSD-3-Clause | 2026-12-22 | active |
| [pandas](https://github.com/pandas-dev/pandas) | Tabular data | 50.9k | BSD-3-Clause | 2026-12-22 | active |
| [Polars](https://github.com/pola-rs/polars) | Fast dataframes written in Rust | 40.8k | MIT | 2026-12-22 | active |
| [DuckDB](https://github.com/duckdb/duckdb) | In-process SQL analytics | 44.3k | MIT | 2026-12-22 | active |
| [Apache Arrow](https://github.com/apache/arrow) | Columnar format for data exchange | 17.5k | Apache-2.0 | 2026-12-22 | active |
| [Apache Spark](https://github.com/apache/spark) | Distributed big data processing | 44.9k | Apache-2.0 | 2026-12-22 | active |
| [Dask](https://github.com/dask/dask) | Parallel pandas/NumPy | 14.0k | BSD-3-Clause | 2026-12-12 | active |

### Visualization

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [Matplotlib](https://github.com/matplotlib/matplotlib) | Basic plots | 23.6k | not detected | 2026-12-22 | active |
| [seaborn](https://github.com/mwaskom/seaborn) | Statistical plots | 14.2k | BSD-3-Clause | 2026-10-08 | active |
| [Plotly](https://github.com/plotly/plotly.py) | Interactive plots | 19.0k | MIT | 2026-12-22 | active |

### Classical ML

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | The standard for classical algorithms, start here | 68.7k | BSD-3-Clause | 2026-12-22 | active |
| [XGBoost](https://github.com/dmlc/xgboost) | Gradient boosting | 29.1k | Apache-2.0 | 2026-12-22 | active |
| [LightGBM](https://github.com/lightgbm-org/LightGBM) | Fast boosting for large tables | 19.1k | MIT | 2026-12-21 | active |
| [CatBoost](https://github.com/catboost/catboost) | Boosting that handles categorical features well | 9.3k | Apache-2.0 | 2026-12-22 | active |
| [statsmodels](https://github.com/statsmodels/statsmodels) | Statistical models and tests | 11.8k | BSD-3-Clause | 2026-12-22 | active |
| [cuML](https://github.com/NVIDIA/cuml) | Classical ML on GPU | 5.3k | Apache-2.0 | 2026-12-21 | active |
| [H2O](https://github.com/h2oai/h2o-3) | Distributed ML and AutoML | 7.5k | Apache-2.0 | 2026-11-11 | active |

### AutoML and tuning

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [Optuna](https://github.com/optuna/optuna) | Hyperparameter search | 15.3k | MIT | 2026-12-11 | active |
| [AutoGluon](https://github.com/autogluon/autogluon) | AutoML for tables, text and images | 10.9k | Apache-2.0 | 2026-12-22 | active |
| [FLAML](https://github.com/microsoft/FLAML) | Lightweight AutoML | 4.4k | MIT | 2026-12-22 | active |

### Time series

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [statsforecast](https://github.com/Nixtla/statsforecast) | Fast statistical forecasting | 5.0k | Apache-2.0 | 2026-12-22 | active |
| [sktime](https://github.com/sktime/sktime) | A unified interface for time series | 10.1k | BSD-3-Clause | 2026-12-20 | active |
| [Darts](https://github.com/unit8co/darts) | Forecasting, from ARIMA to neural networks | 9.6k | Apache-2.0 | 2026-12-22 | active |
| [Prophet](https://github.com/meta/prophet) | Forecasting with seasonality | 20.6k | MIT | 2026-12-05 | active |

### Deep learning

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | The main framework for research and production | 106.3k | see repo | 2026-12-22 | active |
| [TensorFlow](https://github.com/tensorflow/tensorflow) | Google's framework, behind many existing production systems | 200.3k | Apache-2.0 | 2026-12-22 | active |
| [Keras](https://github.com/keras-team/keras) | High-level API over JAX, TensorFlow and PyTorch | 64.5k | Apache-2.0 | 2026-12-22 | active |
| [JAX](https://github.com/jax-ml/jax) | Automatic differentiation and compilation through XLA | 36.8k | Apache-2.0 | 2026-12-22 | active |
| [Flax](https://github.com/google/flax) | Neural networks on JAX | 7.4k | Apache-2.0 | 2026-12-22 | active |
| [Lightning](https://github.com/Lightning-AI/pytorch-lightning) | PyTorch training loop without boilerplate | 31.6k | Apache-2.0 | 2026-12-18 | active |
| [Accelerate](https://github.com/huggingface/accelerate) | One codebase for CPU, GPU and multiple nodes | 10.0k | Apache-2.0 | 2026-12-22 | active |
| [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | Distributed training of large models | 43.5k | Apache-2.0 | 2026-12-22 | active |
| [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | Training very large transformers | 18.9k | see repo | 2026-12-22 | active |
| [MLX](https://github.com/ml-explore/mlx) | Arrays and training on Apple Silicon | 29.6k | MIT | 2026-12-22 | active |
| [tinygrad](https://github.com/tinygrad/tinygrad) | A tiny framework, good for learning the internals | 34.3k | MIT | 2026-12-22 | active |
| [Optax](https://github.com/google-deepmind/optax) | Optimizers for JAX | 2.4k | Apache-2.0 | 2026-12-11 | active |

### Computer vision

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [OpenCV](https://github.com/opencv/opencv) | Classical vision and image processing | 92.1k | Apache-2.0 | 2026-12-22 | active |
| [torchvision](https://github.com/pytorch/vision) | Models, datasets and augmentations for PyTorch | 18.1k | BSD-3-Clause | 2026-11-20 | active |
| [timm](https://github.com/huggingface/pytorch-image-models) | Hundreds of pretrained classifiers | 37.4k | Apache-2.0 | 2026-12-22 | active |
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) | Detection and segmentation; AGPL, closed products need a commercial license | 64.5k | AGPL-3.0 | 2026-12-22 | active |
| [Detectron2](https://github.com/facebookresearch/detectron2) | Detection and segmentation | 35.0k | Apache-2.0 | 2026-12-18 | active |
| [SAM 2](https://github.com/facebookresearch/sam2) | Segment anything in images and video | 20.4k | Apache-2.0 | 2024-12-16 | no commits for 2+ years |

### Text and NLP

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [Transformers](https://github.com/huggingface/transformers) | The main library of pretrained models | 170.2k | Apache-2.0 | 2026-12-22 | active |
| [Tokenizers](https://github.com/huggingface/tokenizers) | Fast tokenization | 11.4k | Apache-2.0 | 2026-12-21 | active |
| [Datasets](https://github.com/huggingface/datasets) | Loading and processing datasets | 22.3k | Apache-2.0 | 2026-12-17 | active |
| [spaCy](https://github.com/explosion/spaCy) | Industrial-strength NLP | 34.2k | MIT | 2026-12-09 | active |
| [Sentence Transformers](https://github.com/huggingface/sentence-transformers) | Embeddings and reranking | 19.4k | Apache-2.0 | 2026-12-22 | active |
| [Natasha](https://github.com/natasha/natasha) | NLP for Russian: tokens, morphology, NER | 1.4k | MIT | 2026-10-14 | active |
| [DeepPavlov](https://github.com/deeppavlov/DeepPavlov) | NLP components, including for Russian | 7.0k | Apache-2.0 | 2024-11-26 | no commits for 2+ years |

### Audio and speech

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [Whisper](https://github.com/openai/whisper) | Speech recognition, understands Russian | 115.3k | MIT | 2026-08-31 | active |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Faster Whisper with less memory | 27.7k | MIT | 2026-12-21 | active |
| [NeMo](https://github.com/NVIDIA-NeMo/Speech) | Speech and multimodal models | 18.9k | Apache-2.0 | 2026-12-22 | active |
| [torchaudio](https://github.com/pytorch/audio) | Audio for PyTorch | 3.0k | BSD-2-Clause | 2026-12-11 | active |
| [librosa](https://github.com/librosa/librosa) | Audio signal analysis | 10.3k | ISC | 2026-12-14 | active |

### Generative models

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [Diffusers](https://github.com/huggingface/diffusers) | Diffusion models: images, video, audio | 35.2k | Apache-2.0 | 2026-12-22 | active |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | Node-based interface for generation | 152.5k | GPL-3.0 | 2026-12-22 | active |

### LLM fine-tuning

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [PEFT](https://github.com/huggingface/peft) | LoRA and other economical fine-tuning methods | 22.0k | Apache-2.0 | 2026-12-22 | active |
| [TRL](https://github.com/huggingface/trl) | SFT, DPO and RL fine-tuning | 20.1k | Apache-2.0 | 2026-12-22 | active |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Fine-tuning from a config file | 12.8k | Apache-2.0 | 2026-12-17 | active |
| [Unsloth](https://github.com/unslothai/unsloth) | Fine-tuning with lower memory use | 84.9k | Apache-2.0 | 2026-12-22 | active |
| [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) | Fine-tuning of many models, has a web interface | 76.7k | Apache-2.0 | 2026-12-11 | active |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 8 and 4 bit quantization | 8.6k | MIT | 2026-12-11 | active |

### Running models

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput LLM server | 99.4k | Apache-2.0 | 2026-12-22 | active |
| [SGLang](https://github.com/sgl-project/sglang) | LLM server and structured generation | 40.1k | Apache-2.0 | 2026-12-22 | active |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | Optimized inference on NVIDIA GPUs | 15.3k | see repo | 2026-12-22 | active |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | LLMs on CPU and ordinary hardware, GGUF format | 140.2k | MIT | 2026-12-22 | active |
| [Ollama](https://github.com/ollama/ollama) | Run models locally with one command | 191.1k | MIT | 2026-12-22 | active |
| [TGI](https://github.com/huggingface/text-generation-inference) | Hugging Face server; for new projects look at vLLM or SGLang | 10.9k | Apache-2.0 | 2026-03-21 | archived |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Portable inference | 260 | MIT | 2026-12-22 | active |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | Inference on Intel hardware | 13.9k | Apache-2.0 | 2026-12-22 | active |
| [ONNX](https://github.com/onnx/onnx) | Open model exchange format | 21.9k | Apache-2.0 | 2026-12-22 | active |
| [LiteLLM](https://github.com/BerriAI/litellm) | One API for different LLM providers | 65.5k | see repo | 2026-12-22 | active |

### RAG and agents

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [LangChain](https://github.com/langchain-ai/langchain) | Building blocks for LLM applications | 151.1k | MIT | 2026-12-22 | active |
| [LangGraph](https://github.com/langchain-ai/langgraph) | Agents as a state graph | 46.7k | MIT | 2026-12-22 | active |
| [LlamaIndex](https://github.com/run-llama/llama_index) | Document indexing and RAG | 53.4k | MIT | 2026-12-21 | active |
| [Haystack](https://github.com/deepset-ai/haystack) | Search and RAG pipelines | 27.3k | Apache-2.0 | 2026-12-22 | active |
| [DSPy](https://github.com/stanfordnlp/dspy) | Programming and optimizing prompts | 39.6k | MIT | 2026-12-21 | active |
| [Pydantic AI](https://github.com/pydantic/pydantic-ai) | Typed agents in Python | 21.9k | MIT | 2026-12-22 | active |
| [smolagents](https://github.com/huggingface/smolagents) | Minimalist agents | 30.9k | Apache-2.0 | 2026-12-21 | active |
| [MCP](https://github.com/modelcontextprotocol/modelcontextprotocol) | Open protocol for connecting tools to models | 10.0k | see repo | 2026-12-22 | active |
| [Outlines](https://github.com/dottxt-ai/outlines) | Structured output by schema | 16.1k | Apache-2.0 | 2026-11-25 | active |
| [CrewAI](https://github.com/crewAIInc/crewAI) | Teams of several agents | 62.1k | MIT | 2026-12-22 | active |

### Vector search

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [FAISS](https://github.com/facebookresearch/faiss) | Nearest neighbor search library | 42.2k | MIT | 2026-12-22 | active |
| [pgvector](https://github.com/pgvector/pgvector) | Vectors inside PostgreSQL | 24.1k | see repo | 2026-12-22 | active |
| [Qdrant](https://github.com/qdrant/qdrant) | Vector database | 36.1k | Apache-2.0 | 2026-12-21 | active |
| [Milvus](https://github.com/milvus-io/milvus) | Vector database for large volumes | 46.9k | Apache-2.0 | 2026-12-22 | active |
| [Weaviate](https://github.com/weaviate/weaviate) | Vector database with hybrid search | 17.0k | see repo | 2026-12-22 | active |
| [Chroma](https://github.com/chroma-core/chroma) | Simple vector database for prototypes | 29.9k | Apache-2.0 | 2026-11-28 | active |

### Evaluation

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Benchmarks for language models | 14.7k | MIT | 2026-12-21 | active |
| [Ragas](https://github.com/vibrantlabsai/ragas) | Metrics for RAG | 16.7k | Apache-2.0 | 2026-11-14 | active |
| [DeepEval](https://github.com/confident-ai/deepeval) | Tests for LLM applications | 20.4k | Apache-2.0 | 2026-12-21 | active |
| [promptfoo](https://github.com/promptfoo/promptfoo) | Comparing prompts and models, red teaming | 28.7k | MIT | 2026-12-22 | active |

### Interpretability

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [SHAP](https://github.com/shap/shap) | Feature contributions to a prediction | 25.9k | MIT | 2026-12-13 | active |
| [Captum](https://github.com/meta-pytorch/captum) | Interpreting PyTorch models | 5.7k | BSD-3-Clause | 2026-12-10 | active |

### MLOps

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [MLflow](https://github.com/mlflow/mlflow) | Experiments and model registry | 29.4k | Apache-2.0 | 2026-12-22 | active |
| [Weights & Biases](https://github.com/wandb/wandb) | Experiment tracking; open client, commercial server | 11.4k | MIT | 2026-12-21 | active |
| [DVC](https://github.com/treeverse/dvc) | Versioning of data and models | 16.1k | Apache-2.0 | 2026-12-19 | active |
| [Airflow](https://github.com/apache/airflow) | Pipeline orchestration | 48.0k | Apache-2.0 | 2026-12-22 | active |
| [Prefect](https://github.com/PrefectHQ/prefect) | Orchestration in Python | 24.4k | Apache-2.0 | 2026-12-22 | active |
| [Dagster](https://github.com/dagster-io/dagster) | Data-centric orchestration | 16.6k | Apache-2.0 | 2026-12-21 | active |
| [Kubeflow Pipelines](https://github.com/kubeflow/pipelines) | ML pipelines on Kubernetes | 4.3k | Apache-2.0 | 2026-12-22 | active |
| [Ray](https://github.com/ray-project/ray) | Distributed compute, training and serving | 44.6k | Apache-2.0 | 2026-12-22 | active |
| [BentoML](https://github.com/bentoml/BentoML) | Packaging models into services | 9.0k | Apache-2.0 | 2026-11-17 | active |
| [KServe](https://github.com/kserve/kserve) | Model serving on Kubernetes | 6.3k | Apache-2.0 | 2026-12-22 | active |
| [Feast](https://github.com/feast-dev/feast) | Feature store | 7.4k | Apache-2.0 | 2026-12-22 | active |
| [Evidently](https://github.com/evidentlyai/evidently) | Drift and quality monitoring | 8.2k | Apache-2.0 | 2026-09-10 | active |
| [Langfuse](https://github.com/langfuse/langfuse) | Tracing and observability for LLM applications | 38.9k | see repo | 2026-12-22 | active |
| [Metaflow](https://github.com/Netflix/metaflow) | ML pipelines from laptop to cloud | 10.4k | Apache-2.0 | 2026-12-14 | active |

### Reinforcement learning

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Standard environments | 12.9k | MIT | 2026-12-22 | active |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) | Ready-made RL algorithms | 14.1k | MIT | 2026-12-11 | active |
| [CleanRL](https://github.com/vwxyzjn/cleanrl) | Single-file RL implementations, for learning | 10.8k | see repo | 2026-04-20 | active |

### Graphs and recommendations

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) | Graph neural networks | 24.2k | MIT | 2026-12-18 | active |
| [DGL](https://github.com/dmlc/dgl) | Graph neural networks | 14.3k | Apache-2.0 | 2025-07-31 | active |
| [TorchRec](https://github.com/meta-pytorch/torchrec) | Large recommender systems | 2.6k | BSD-3-Clause | 2026-12-22 | active |
| [Surprise](https://github.com/NicolasHug/Surprise) | Classical collaborative filtering | 6.8k | BSD-3-Clause | 2026-05-30 | active |

### Beyond Python

| Tool | What it is | ⭐ | License | Last commit | Activity |
|---|---|---|---|---|---|
| [ML.NET](https://github.com/dotnet/machinelearning) | ML for .NET | 9.4k | MIT | 2026-12-21 | active |
| [Smile](https://github.com/haifengl/smile) | ML for the JVM | 6.4k | see repo | 2026-12-12 | active |
| [Deeplearning4j](https://github.com/deeplearning4j/deeplearning4j) | Deep learning for the JVM | 14.3k | Apache-2.0 | 2026-02-23 | active |
| [Candle](https://github.com/huggingface/candle) | Inference in Rust | 21.6k | Apache-2.0 | 2026-12-12 | active |
| [Burn](https://github.com/tracel-ai/burn) | Deep learning framework in Rust | 16.5k | Apache-2.0 | 2026-12-22 | active |
| [Flux.jl](https://github.com/FluxML/Flux.jl) | Deep learning in Julia | 4.8k | see repo | 2026-12-22 | active |
| [TensorFlow.js](https://github.com/tensorflow/tfjs) | ML in the browser and Node.js | 19.2k | Apache-2.0 | 2026-12-16 | active |
| [Transformers.js](https://github.com/huggingface/transformers.js) | Hugging Face models in the browser | 16.5k | Apache-2.0 | 2026-12-21 | active |
| [mlpack](https://github.com/mlpack/mlpack) | Fast ML in C++ | 5.7k | see repo | 2026-12-22 | active |
| [tidymodels](https://github.com/tidymodels/tidymodels) | ML in R | 825 | see repo | 2026-09-17 | active |
<!-- frameworks:end -->

## Resources

Primary sources only. Most are in English; Russian is noted where available.

### Courses

- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course): a quick start.
- [Practical Deep Learning for Coders (fast.ai)](https://course.fast.ai): from practice to theory.
- [Stanford CS229](https://cs229.stanford.edu): the math of classical ML.
- [Stanford CS231n](https://cs231n.stanford.edu): computer vision.
- [Stanford CS224n](https://web.stanford.edu/class/cs224n/): NLP and transformers.
- [Neural Networks: Zero to Hero (Andrej Karpathy)](https://karpathy.ai/zero-to-hero.html): networks and GPT from scratch.
- [Hugging Face Learn](https://huggingface.co/learn): LLMs, agents, diffusion, RL; some courses are translated into Russian.
- [ODS open course mlcourse.ai](https://mlcourse.ai): classical ML, with materials in Russian.
- [Yandex School of Data Analysis ML handbook](https://education.yandex.ru/handbook/ml): in Russian.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com): from model to product.

### Books, free online

- [An Introduction to Statistical Learning](https://www.statlearning.com): the best place to start.
- [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/): deeper.
- [Mathematics for Machine Learning](https://mml-book.github.io): the math.
- [Deep Learning, Goodfellow et al.](https://www.deeplearningbook.org): DL theory.
- [Dive into Deep Learning](https://d2l.ai): with code.
- [Probabilistic Machine Learning, Murphy](https://probml.github.io/pml-book/): an encyclopedia.
- [Reinforcement Learning, Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html): RL.
- [Speech and Language Processing, Jurafsky and Martin](https://web.stanford.edu/~jurafsky/slp3/): NLP.
- [Interpretable Machine Learning, Molnar](https://christophm.github.io/interpretable-ml-book/): explainability.

### Data and competitions

- [Kaggle](https://www.kaggle.com)
- [Hugging Face Datasets](https://huggingface.co/datasets)
- [UCI Machine Learning Repository](https://archive.ics.uci.edu)
- [OpenML](https://www.openml.org)

Each dataset has its own license, and data about people falls under GDPR.

### Papers and documentation

- [arXiv cs.LG](https://arxiv.org/list/cs.LG/recent): preprints, not yet peer reviewed.
- [scikit-learn user guide](https://scikit-learn.org/stable/user_guide.html)
- [PyTorch tutorials](https://docs.pytorch.org/tutorials/)
- [Rules of Machine Learning (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml): engineering rules.

### More lists

- [awesome-machine-learning](https://github.com/josephmisiti/awesome-machine-learning).
- [wepe/MachineLearning](https://github.com/wepe/MachineLearning): implementations of classical algorithms (2017, in Chinese, no license: you may read it, you may not copy the code).

## Full catalog by language

<!-- catalog:start -->
Collected 2026-12-22 from [awesome-machine-learning](https://github.com/josephmisiti/awesome-machine-learning) (names and links; descriptions were not copied). Kept 684 of 1252 entries: removed those marked Deprecated, archived or deleted repositories, and those with no commits for over 2 years. ⚠️ means not a GitHub repository, so activity was not checked.

### C

#### General-Purpose Machine Learning

- [libonnx](https://github.com/xboot/libonnx) · ⭐ 659 · MIT
- [notorch](https://github.com/ariannamethod/notorch) · ⭐ 30 · GPL-3.0
- [qsmm](http://qsmm.org) ⚠️
- [qwen3.8-27b-in-c](https://github.com/shyringo/qwen3.8-27b-in-c) · ⭐ 26 · Apache-2.0
- [deepseek-v4-flash-0731-in-c](https://github.com/shyringo/deepseek-v4-flash-0731-in-c) · ⭐ 30 · Apache-2.0

#### Computer Vision

- [CCV](https://github.com/liuliu/ccv) · ⭐ 7.3k · see repo
- [VLFeat](http://www.vlfeat.org/) ⚠️
- [YOLOv8](https://github.com/ultralytics/ultralytics) · ⭐ 64.5k · AGPL-3.0
- [SpecX](https://specx.pro) ⚠️

#### Speech Recognition

- [VoxRT](https://github.com/VoxRT/voxrt-asr-linux) · ⭐ 9 · Apache-2.0

### C++

#### Computer Vision

- [CosmoEdge](https://github.com/cosmo-wander-ai/cosmo-edge) · ⭐ 2.4k · Apache-2.0
- [DLib](http://dlib.net/imaging.html) ⚠️
- [OpenCV](https://opencv.org) ⚠️
- [VIGRA](https://github.com/ukoethe/vigra) · ⭐ 444 · see repo

#### General-Purpose Machine Learning

- [Agentic Context Engine](https://github.com/kayba-ai/agentic-context-engine) · ⭐ 2.6k · Apache-2.0
- [CatBoost](https://github.com/catboost/catboost) · ⭐ 9.3k · Apache-2.0
- [CUDA](https://code.google.com/p/cuda-convnet/) ⚠️
- [DeepDetect](https://github.com/jolibrain/deepdetect) · ⭐ 2.5k · see repo
- [Distributed Machine learning Tool Kit (DMTK)](http://www.dmtk.io/) ⚠️
- [DLib](http://dlib.net/ml.html) ⚠️
- [FlexML](https://github.com/ozguraslank/flexml) · ⭐ 28 · Apache-2.0
- [igraph](http://igraph.org/) ⚠️
- [Intel® oneAPI Data Analytics Library](https://github.com/oneapi-src/oneDAL) · ⭐ 656 · Apache-2.0
- [LightGBM](https://github.com/Microsoft/LightGBM) · ⭐ 19.1k · MIT
- [MCGrad](https://github.com/facebookincubator/MCGrad/) · ⭐ 53 · MIT
- [MiaIA](https://github.com/Agosillo/MiaIA) · ⭐ 1 · MPL-2.0
- [MLDB](https://mldb.ai) ⚠️
- [mlpack](https://www.mlpack.org/) ⚠️
- [oneDNN](https://github.com/oneapi-src/oneDNN) · ⭐ 4.1k · Apache-2.0
- [Opik](https://www.comet.com/site/products/opik/) ⚠️
- [Ombre](https://github.com/pypl0/Ombre) · ⭐ 10 · not detected
- [ParaMonte](https://github.com/cdslaborg/paramonte) · ⭐ 308 · see repo
- [PyCaret](https://github.com/pycaret/pycaret) · ⭐ 9.9k · see repo
- [PyCUDA](https://mathema.tician.de/software/pycuda/) ⚠️
- [ROOT](https://root.cern.ch) ⚠️
- [shark](http://image.diku.dk/shark/sphinx_pages/build/html/index.html) ⚠️
- [sofia-ml](https://code.google.com/archive/p/sofia-ml) ⚠️
- [Stan](http://mc-stan.org/) ⚠️
- [Timbl](https://languagemachines.github.io/timbl/) ⚠️
- [Vowpal Wabbit (VW)](https://github.com/VowpalWabbit/vowpal_wabbit) · ⭐ 8.8k · see repo
- [XGBoost](https://github.com/dmlc/xgboost) · ⭐ 29.1k · Apache-2.0
- [ThunderGBM](https://github.com/Xtra-Computing/thundergbm) · ⭐ 716 · Apache-2.0
- [Feast](https://github.com/gojek/feast) · ⭐ 7.4k · Apache-2.0
- [Hopsworks](https://github.com/logicalclocks/hopsworks) · ⭐ 1.3k · AGPL-3.0
- [Polyaxon](https://github.com/polyaxon/polyaxon) · ⭐ 3.8k · Apache-2.0
- [QuestDB](https://questdb.io/) ⚠️
- [Phoenix](https://phoenix.arize.com) ⚠️
- [XAD](https://github.com/auto-differentiation/XAD) · ⭐ 452 · AGPL-3.0
- [Truss](https://truss.baseten.co) ⚠️
- [nndeploy](https://github.com/nndeploy/nndeploy) · ⭐ 1.9k · Apache-2.0
- [ols-regression-engine](https://github.com/VojtechNovakk/ols-regression-engine) · ⭐ 2 · not detected

#### Natural Language Processing

- [colibri-core](https://github.com/proycon/colibri-core) · ⭐ 136 · GPL-3.0
- [frog](https://github.com/LanguageMachines/frog) · ⭐ 83 · GPL-3.0
- [libfolia](https://github.com/LanguageMachines/libfolia) · ⭐ 18 · GPL-3.0
- [MIT Information Extraction Toolkit](https://github.com/mit-nlp/MITIE) · ⭐ 3.0k · not detected
- [ucto](https://github.com/LanguageMachines/ucto) · ⭐ 72 · GPL-3.0
- [SentencePiece](https://github.com/google/sentencepiece) · ⭐ 12.2k · Apache-2.0

#### Speech Recognition

- [Kaldi](https://github.com/kaldi-asr/kaldi) · ⭐ 15.5k · see repo
- [Vosk](https://github.com/alphacep/vosk-api) · ⭐ 15.3k · Apache-2.0
- [VoxRT](https://github.com/VoxRT/voxrt-asr-linux) · ⭐ 9 · Apache-2.0

#### Reinforcement Learning

- [RLtools](https://github.com/rl-tools/rl-tools) · ⭐ 1.1k · MIT

### Common Lisp

#### General-Purpose Machine Learning

- [mgl](https://github.com/melisgl/mgl/) · ⭐ 654 · MIT
- [cl-online-learning](https://github.com/masatoi/cl-online-learning) · ⭐ 49 · MIT
- [cl-random-forest](https://github.com/masatoi/cl-random-forest) · ⭐ 61 · MIT

### Clojure

#### Natural Language Processing

- [Infections-clj](https://github.com/r0man/inflections-clj) · ⭐ 223 · EPL-1.0

#### General-Purpose Machine Learning

- [clj-boost](https://gitlab.com/alanmarazzi/clj-boost) ⚠️

#### Deep Learning

- [MXNet](https://mxnet.apache.org/versions/1.7.0/api/clojure) ⚠️
- [Deep Diamond](https://github.com/uncomplicate/deep-diamond) · ⭐ 467 · EPL-1.0

#### Data Analysis

- [tech.ml.dataset](https://github.com/techascent/tech.ml.dataset) · ⭐ 764 · EPL-1.0
- [Tablecloth](https://github.com/scicloj/tablecloth) · ⭐ 370 · MIT
- [Incanter](http://incanter.org/) ⚠️
- [Geni](https://github.com/zero-one-group/geni) · ⭐ 300 · Apache-2.0

#### Data Visualization

- [Hanami](https://github.com/jsa-aerial/hanami) · ⭐ 409 · MIT
- [Saite](https://github.com/jsa-aerial/saite) · ⭐ 140 · MIT
- [clojupyter](https://github.com/clojupyter/clojupyter) · ⭐ 869 · MIT

#### Interop

- [Java Interop](https://clojure.org/reference/java_interop) ⚠️
- [JavaScript Interop](https://clojurescript.org/reference/javascript-api) ⚠️
- [Libpython-clj](https://github.com/clj-python/libpython-clj) · ⭐ 1.2k · EPL-2.0
- [ClojisR](https://github.com/scicloj/clojisr) · ⭐ 164 · EPL-2.0

#### Misc

- [Neanderthal](https://neanderthal.uncomplicate.org/) ⚠️
- [kixistats](https://github.com/MastodonC/kixi.stats) · ⭐ 371 · not detected
- [fastmath](https://github.com/generateme/fastmath) · ⭐ 292 · MIT

#### Extra

- [Scicloj](https://scicloj.github.io/pages/libraries/) ⚠️

### CUDA PTX

#### Neurosymbolic AI

- [Knowledge3D (K3D)](https://github.com/danielcamposramos/Knowledge3D) · ⭐ 41 · Apache-2.0

### Elixir

#### General-Purpose Machine Learning

- [emel](https://github.com/mrdimosthenis/emel) · ⭐ 116 · not detected

#### Natural Language Processing

- [Stemmer](https://github.com/fredwu/stemmer) · ⭐ 152 · not detected

### Fortran

#### General-Purpose Machine Learning

- [neural-fortran](https://github.com/modern-fortran/neural-fortran) · ⭐ 481 · MIT

#### Data Analysis / Data Visualization

- [ParaMonte](https://github.com/cdslaborg/paramonte) · ⭐ 308 · see repo

### Go

#### Natural Language Processing

- [snowball](https://github.com/tebeka/snowball) · ⭐ 48 · MIT
- [sentences](https://github.com/neurosnap/sentences) · ⭐ 473 · MIT

#### General-Purpose Machine Learning

- [Spago](https://github.com/nlpodyssey/spago) · ⭐ 1.9k · BSD-2-Clause
- [eaopt](https://github.com/MaxHalford/eaopt) · ⭐ 908 · MIT
- [anneal](https://github.com/georgebuilds/anneal) · ⭐ 37 · AGPL-3.0

#### Spatial analysis and geometry

- [go-geom](https://github.com/twpayne/go-geom) · ⭐ 988 · BSD-2-Clause
- [gogeo](https://github.com/golang/geo) · ⭐ 1.9k · Apache-2.0

#### Data Analysis / Data Visualization

- [gonum/mat](https://godoc.org/gonum.org/v1/gonum/mat) ⚠️
- [gonum/optimize](https://godoc.org/gonum.org/v1/gonum/optimize) ⚠️
- [gonum/plot](https://godoc.org/gonum.org/v1/plot) ⚠️
- [gonum/stat](https://godoc.org/gonum.org/v1/gonum/stat) ⚠️
- [gonum/graph](https://godoc.org/gonum.org/v1/gonum/graph) ⚠️

#### Computer vision

- [GoCV](https://github.com/hybridgroup/gocv) · ⭐ 7.5k · see repo

#### Speech Recognition

- [VoxRT](https://github.com/VoxRT/voxrt-asr-linux) · ⭐ 9 · Apache-2.0

#### Reinforcement learning

- [stable-baselines3](https://github.com/DLR-RM/stable-baselines3) · ⭐ 14.1k · MIT

### Java

#### Natural Language Processing

- [Cortical.io](https://www.cortical.io/) ⚠️
- [CoreNLP](https://nlp.stanford.edu/software/corenlp.shtml) ⚠️
- [Stanford Parser](https://nlp.stanford.edu/software/lex-parser.shtml) ⚠️
- [Stanford POS Tagger](https://nlp.stanford.edu/software/tagger.shtml) ⚠️
- [Stanford Name Entity Recognizer](https://nlp.stanford.edu/software/CRF-NER.shtml) ⚠️
- [Stanford Word Segmenter](https://nlp.stanford.edu/software/segmenter.shtml) ⚠️
- [Tregex, Tsurgeon and Semgrex](https://nlp.stanford.edu/software/tregex.shtml) ⚠️
- [Stanford Phrasal: A Phrase-Based Translation System](https://nlp.stanford.edu/phrasal/) ⚠️
- [Stanford English Tokenizer](https://nlp.stanford.edu/software/tokenizer.shtml) ⚠️
- [Stanford Tokens Regex](https://nlp.stanford.edu/software/tokensregex.shtml) ⚠️
- [Stanford Temporal Tagger](https://nlp.stanford.edu/software/sutime.shtml) ⚠️
- [Stanford SPIED](https://nlp.stanford.edu/software/patternslearning.shtml) ⚠️
- [MALLET](http://mallet.cs.umass.edu/) ⚠️
- [OpenNLP](https://opennlp.apache.org/) ⚠️
- [LingPipe](http://alias-i.com/lingpipe/index.html) ⚠️
- [Apache cTAKES](https://ctakes.apache.org/) ⚠️

#### General-Purpose Machine Learning

- [aerosolve](https://github.com/airbnb/aerosolve) · ⭐ 4.8k · Apache-2.0
- [AMIDST Toolbox](http://www.amidsttoolbox.com/) ⚠️
- [Chips-n-Salsa](https://github.com/cicirello/Chips-n-Salsa) · ⭐ 82 · GPL-3.0
- [ELKI](https://elki-project.github.io/) ⚠️
- [FlinkML in Apache Flink](https://ci.apache.org/projects/flink/flink-docs-master/dev/libs/ml/index.html) ⚠️
- [H2O](https://github.com/h2oai/h2o-3) · ⭐ 7.5k · Apache-2.0
- [jSciPy](https://github.com/hissain/jscipy) · ⭐ 26 · MIT
- [liblinear-java](https://github.com/bwaldvogel/liblinear-java) · ⭐ 310 · BSD-3-Clause
- [Mahout](https://github.com/apache/mahout) · ⭐ 2.3k · Apache-2.0
- [Meka](http://meka.sourceforge.net/) ⚠️
- [MLlib in Apache Spark](https://spark.apache.org/docs/latest/mllib-guide.html) ⚠️
- [Neuroph](http://neuroph.sourceforge.net/) ⚠️
- [Samoa](https://samoa.incubator.apache.org/) ⚠️
- [rapaio](https://github.com/padreati/rapaio) · ⭐ 79 · see repo
- [RapidMiner](https://rapidminer.com) ⚠️
- [Stanford Classifier](https://nlp.stanford.edu/software/classifier.shtml) ⚠️
- [Smile](https://haifengl.github.io/) ⚠️
- [SystemML](https://github.com/apache/systemml) · ⭐ 1.1k · Apache-2.0
- [Tribou](https://tribuo.org) ⚠️
- [Weka](https://www.cs.waikato.ac.nz/ml/weka/) ⚠️

#### Speech Recognition

- [CMU Sphinx](https://cmusphinx.github.io) ⚠️

#### Data Analysis / Data Visualization

- [Flink](https://flink.apache.org/) ⚠️
- [Hadoop](https://github.com/apache/hadoop) · ⭐ 15.7k · Apache-2.0
- [Spark](https://github.com/apache/spark) · ⭐ 44.9k · Apache-2.0
- [Storm](https://storm.apache.org/) ⚠️
- [DataMelt](https://jwork.org/dmelt/) ⚠️

#### Deep Learning

- [Deeplearning4j](https://github.com/deeplearning4j/deeplearning4j) · ⭐ 14.3k · Apache-2.0
- [Keras Beginner Tutorial](https://victorzhou.com/blog/keras-neural-network-tutorial/) ⚠️
- [deepjavalibrary/djl](https://github.com/deepjavalibrary/djl) · ⭐ 4.9k · Apache-2.0

### JavaScript

#### Natural Language Processing

- [natural](https://github.com/NaturalNode/natural) · ⭐ 10.9k · MIT
- [Retext](https://github.com/retextjs/retext) · ⭐ 2.4k · MIT
- [NLP Compromise](https://github.com/spencermountain/compromise) · ⭐ 12.2k · MIT
- [Glyph](https://github.com/Koda-OSS/Glyph) · ⭐ 4 · MPL-2.0

#### Data Analysis / Data Visualization

- [D3.js](https://d3js.org/) ⚠️
- [High Charts](https://www.highcharts.com/) ⚠️
- [NVD3.js](http://nvd3.org/) ⚠️
- [dc.js](https://dc-js.github.io/dc.js/) ⚠️
- [chartjs](https://www.chartjs.org/) ⚠️
- [dimple](http://dimplejs.org/) ⚠️
- [amCharts](https://www.amcharts.com/) ⚠️
- [Sigma.js](http://sigmajs.org/) ⚠️
- [C3.js](https://c3js.org/) ⚠️
- [ZingChart](https://www.zingchart.com/) ⚠️
- [cheminfo](https://www.cheminfo.org/) ⚠️
- [Learn JS Data](http://learnjsdata.com/) ⚠️
- [AnyChart](https://www.anychart.com/) ⚠️
- [FusionCharts](https://www.fusioncharts.com/) ⚠️
- [Nivo](https://nivo.rocks) ⚠️

#### General-Purpose Machine Learning

- [Catniff](https://github.com/nguyenphuminh/catniff) · ⭐ 11 · Apache-2.0
- [Creatify MCP](https://github.com/TSavo/creatify-mcp) · ⭐ 23 · see repo
- [figue](https://code.google.com/archive/p/figue) ⚠️
- [Gaussian Mixture Model](https://github.com/lukapopijac/gaussian-mixture-model) · ⭐ 31 · MIT
- [machinelearn.js](https://github.com/machinelearnjs/machinelearnjs) · ⭐ 540 · MIT
- [mil-tokyo](https://github.com/mil-tokyo) ⚠️
- [Synaptic](https://github.com/cazala/synaptic) · ⭐ 6.9k · see repo
- [TensorFlow.js](https://js.tensorflow.org/) ⚠️
- [Netron](https://github.com/lutzroeder/netron) · ⭐ 33.8k · MIT
- [WebDNN](https://github.com/mil-tokyo/webdnn) · ⭐ 2.0k · see repo
- [WebNN](https://webnn.dev) ⚠️
- [Kandle](https://github.com/final-kk/kandle) · ⭐ 10 · MIT
- [AI on Browser](https://github.com/ai-on-browser/ai-on-browser.github.io) · ⭐ 19 · MIT
- [react-native-learnkit](https://github.com/benjaminharringtonrose/react-native-learnkit) · ⭐ 3 · MIT

#### Speech Recognition

- [VoxRT](https://github.com/VoxRT/voxrt-asr-linux) · ⭐ 9 · Apache-2.0

#### Misc

- [stdlib](https://github.com/stdlib-js/stdlib) · ⭐ 6.1k · Apache-2.0
- [simple-statistics](https://github.com/simple-statistics/simple-statistics) · ⭐ 3.5k · ISC

#### Demos and Scripts

- [NSFWJS](http://nsfwjs.com) ⚠️
- [Rock Paper Scissors](https://rps-tfjs.netlify.com/) ⚠️
- [Heroes Wear Masks](https://heroeswearmasks.fun/) ⚠️

### Julia

#### General-Purpose Machine Learning

- [Local Regression](https://github.com/JuliaStats/Loess.jl) · ⭐ 115 · see repo
- [Mixed Models](https://github.com/dmbates/MixedModels.jl) · ⭐ 455 · MIT
- [Distances](https://github.com/JuliaStats/Distances.jl) · ⭐ 475 · see repo
- [GLM](https://github.com/JuliaStats/GLM.jl) · ⭐ 637 · see repo
- [Gaussian Processes](https://github.com/STOR-i/GaussianProcesses.jl) · ⭐ 321 · see repo
- [GLMNet](https://github.com/simonster/GLMNet.jl) · ⭐ 106 · see repo
- [Clustering](https://github.com/JuliaStats/Clustering.jl) · ⭐ 378 · see repo
- [Kernel Density](https://github.com/JuliaStats/KernelDensity.jl) · ⭐ 213 · see repo
- [MultivariateStats](https://github.com/JuliaStats/MultivariateStats.jl) · ⭐ 387 · see repo
- [NMF](https://github.com/JuliaStats/NMF.jl) · ⭐ 100 · see repo
- [XGBoost](https://github.com/dmlc/XGBoost.jl) · ⭐ 310 · see repo
- [GaussianMixtures](https://github.com/davidavdav/GaussianMixtures.jl) · ⭐ 108 · see repo
- [ScikitLearn](https://github.com/cstjean/ScikitLearn.jl) · ⭐ 561 · see repo
- [Flux](https://fluxml.ai/) ⚠️
- [MLJ](https://github.com/alan-turing-institute/MLJ.jl) · ⭐ 1.9k · see repo

#### Natural Language Processing

- [Text Analysis](https://github.com/JuliaText/TextAnalysis.jl) · ⭐ 387 · see repo
- [Word Tokenizers](https://github.com/JuliaText/WordTokenizers.jl) · ⭐ 100 · see repo
- [Languages](https://github.com/JuliaText/Languages.jl) · ⭐ 58 · see repo

#### Data Analysis / Data Visualization

- [Data Frames Meta](https://github.com/JuliaData/DataFramesMeta.jl) · ⭐ 495 · see repo
- [Data Read](https://github.com/queryverse/ReadStat.jl) · ⭐ 79 · MIT
- [Hypothesis Tests](https://github.com/JuliaStats/HypothesisTests.jl) · ⭐ 327 · MIT
- [Gadfly](https://github.com/GiovineItalia/Gadfly.jl) · ⭐ 1.9k · see repo
- [RDataSets](https://github.com/johnmyleswhite/RDatasets.jl) · ⭐ 168 · GPL-3.0
- [DataFrames](https://github.com/JuliaData/DataFrames.jl) · ⭐ 1.8k · see repo
- [Distributions](https://github.com/JuliaStats/Distributions.jl) · ⭐ 1.2k · see repo
- [Time Series](https://github.com/JuliaStats/TimeSeries.jl) · ⭐ 369 · see repo

#### Misc Stuff / Presentations

- [DSP](https://github.com/JuliaDSP/DSP.jl) · ⭐ 426 · MIT
- [SignalProcessing](https://github.com/JuliaDSP/DSP.jl) · ⭐ 426 · MIT
- [Images](https://github.com/JuliaImages/Images.jl) · ⭐ 550 · see repo
- [DataDeps](https://github.com/oxinabox/DataDeps.jl) · ⭐ 160 · see repo

### Kotlin

#### Speech Recognition

- [VoxRT](https://github.com/VoxRT/voxrt-asr-android) · ⭐ 23 · Apache-2.0
- [Voz](https://desertant.com/models/voz/) ⚠️

### Lua

#### General-Purpose Machine Learning

- [Torch7](http://torch.ch/) ⚠️
- [wav2letter](https://github.com/facebookresearch/wav2letter) · ⭐ 6.4k · see repo
- [Numeric Lua](http://numlua.luaforge.net/) ⚠️
- [Lunatic Python](https://labix.org/lunatic-python) ⚠️
- [SciLua](http://scilua.org/) ⚠️

### Matlab

#### Computer Vision

- [Contourlets](http://www.ifp.illinois.edu/~minhdo/software/contourlet_toolbox.tar) ⚠️
- [Shearlets](https://www3.math.tu-berlin.de/numerik/www.shearlab.org/software) ⚠️
- [Curvelets](http://www.curvelet.org/software.html) ⚠️
- [Bandlets](http://www.cmap.polytechnique.fr/~peyre/download/) ⚠️
- [mexopencv](https://kyamagu.github.io/mexopencv/) ⚠️

#### Natural Language Processing

- [NLP](https://amplab.cs.berkeley.edu/an-nlp-library-for-matlab/) ⚠️

#### General-Purpose Machine Learning

- [Convolutional-Recursive Deep Learning for 3D Object Classification](https://www.socher.org/index.php/Main/Convolutional-RecursiveDeepLearningFor3DObjectClassification) ⚠️
- [Spider](https://people.kyb.tuebingen.mpg.de/spider/) ⚠️
- [LibSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/#matlab) ⚠️
- [LibLinear](https://www.csie.ntu.edu.tw/~cjlin/liblinear/#download) ⚠️
- [Pattern Recognition Toolbox](https://github.com/covartech/PRT) · ⭐ 146 · MIT
- [Optunity](https://optunity.readthedocs.io/en/latest/) ⚠️
- [Machine Learning in MatLab/Octave](https://github.com/trekhleb/machine-learning-octave) · ⭐ 902 · MIT

#### Data Analysis / Data Visualization

- [ParaMonte](https://github.com/cdslaborg/paramonte) · ⭐ 308 · see repo
- [matlab_bgl](https://www.cs.purdue.edu/homes/dgleich/packages/matlab_bgl/) ⚠️
- [gaimc](https://www.mathworks.com/matlabcentral/fileexchange/24134-gaimc---graph-algorithms-in-matlab-code) ⚠️

### .NET

#### Computer Vision

- [OpenCVDotNet](https://code.google.com/archive/p/opencvdotnet) ⚠️
- [Emgu CV](http://www.emgu.com/wiki/index.php/Main_Page) ⚠️
- [AForge.NET](http://www.aforgenet.com/framework/) ⚠️
- [Accord.NET](http://accord-framework.net) ⚠️

#### Natural Language Processing

- [Fuuga](https://bitbucket.org/thorium/fuuga) ⚠️

#### General-Purpose Machine Learning

- [Accord-Framework](http://accord-framework.net/) ⚠️
- [Accord.MachineLearning](https://www.nuget.org/packages/Accord.MachineLearning/) ⚠️
- [DiffSharp](https://diffsharp.github.io/DiffSharp/) ⚠️
- [Encog](https://www.nuget.org/packages/encog-dotnet-core/) ⚠️
- [GeneticSharp](https://github.com/giacomelli/GeneticSharp) · ⭐ 1.4k · MIT
- [Infer.NET](https://dotnet.github.io/infer/) ⚠️
- [ML.NET](https://github.com/dotnet/machinelearning) · ⭐ 9.4k · MIT
- [Neural Network Designer](https://sourceforge.net/projects/nnd/) ⚠️

#### Data Analysis / Data Visualization

- [numl](https://www.nuget.org/packages/numl/) ⚠️
- [Math.NET Numerics](https://www.nuget.org/packages/MathNet.Numerics/) ⚠️
- [Sho](https://www.microsoft.com/en-us/research/project/sho-the-net-playground-for-data/) ⚠️

### OCaml

#### General-Purpose Machine Learning

- [GPR](https://mmottl.github.io/gpr/) ⚠️
- [Libra-Tk](https://libra.cs.uoregon.edu) ⚠️

### OpenCV

#### OpenSource-Computer-Vision

- [OpenCV](https://github.com/opencv/opencv) · ⭐ 92.1k · Apache-2.0

### Perl

#### Data Analysis / Data Visualization

- [Perl Data Language](https://metacpan.org/pod/Paws::MachineLearning) ⚠️

#### General-Purpose Machine Learning

- [Perl Data Language](https://metacpan.org/pod/Paws::MachineLearning) ⚠️
- [Algorithm::SVMLight](https://metacpan.org/pod/Algorithm::SVMLight) ⚠️

### Perl 6

- [Support Vector Machines](https://github.com/titsuki/p6-Algorithm-LibSVM) · ⭐ 8 · MIT

#### Data Analysis / Data Visualization

- [Perl Data Language](https://metacpan.org/pod/Paws::MachineLearning) ⚠️

### PHP

#### Natural Language Processing

- [jieba-php](https://github.com/fukuball/jieba-php) · ⭐ 1.4k · MIT

#### General-Purpose Machine Learning

- [PHP-ML](https://gitlab.com/php-ai/php-ml) ⚠️
- [Rubix ML](https://github.com/RubixML) ⚠️
- [19 Questions](https://github.com/fulldecent/19-questions) · ⭐ 16 · MIT

### Python

#### Computer Vision

- [LightlyTrain](https://github.com/lightly-ai/lightly-train) · ⭐ 1.8k · AGPL-3.0
- [Scikit-Image](https://github.com/scikit-image/scikit-image) · ⭐ 6.7k · see repo
- [Scikit-Opt](https://github.com/guofei9987/scikit-opt) · ⭐ 6.7k · MIT
- [SimpleCV](http://simplecv.org/) ⚠️
- [Vigranumpy](https://github.com/ukoethe/vigra) · ⭐ 444 · see repo
- [OpenFace](https://cmusatyalab.github.io/openface/) ⚠️
- [face_recognition](https://github.com/ageitgey/face_recognition) · ⭐ 56.9k · MIT
- [deepface](https://github.com/serengil/deepface) · ⭐ 23.8k · MIT
- [retinaface](https://github.com/serengil/retinaface) · ⭐ 2.1k · MIT
- [detectron2](https://github.com/facebookresearch/detectron2) · ⭐ 35.0k · Apache-2.0
- [pytessarct](https://github.com/madmaze/pytesseract) · ⭐ 6.4k · Apache-2.0
- [joliGEN](https://github.com/jolibrain/joliGEN) · ⭐ 292 · see repo
- [Gempix2](https://gempix2.site) ⚠️
- [Self-supervised learning](https://pytorch-lightning-bolts.readthedocs.io/en/latest/self_supervised_models.html) ⚠️
- [Lucent](https://github.com/greentfrapp/lucent) · ⭐ 670 · Apache-2.0
- [lightly](https://github.com/lightly-ai/lightly) · ⭐ 3.8k · MIT
- [Learnergy](https://github.com/gugarosa/learnergy) · ⭐ 74 · Apache-2.0
- [OpenVisionAPI](https://github.com/openvisionapi) ⚠️
- [timm](https://github.com/rwightman/pytorch-image-models) · ⭐ 37.4k · Apache-2.0
- [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch) · ⭐ 11.9k · MIT
- [MLX](https://github.com/ml-explore/mlx) · ⭐ 29.6k · MIT
- [YOLO Annotator](https://github.com/ILYAGRISH/yolo-annotator) · ⭐ 2 · GPL-3.0

#### Natural Language Processing

- [NLTK](https://www.nltk.org/) ⚠️
- [Pattern](https://github.com/clips/pattern) · ⭐ 8.9k · BSD-3-Clause
- [TextBlob](http://textblob.readthedocs.io/en/dev/) ⚠️
- [KoNLPy](http://konlpy.org) ⚠️
- [PySS3](https://github.com/sergioburdisso/pyss3) · ⭐ 351 · MIT
- [python-ucto](https://github.com/proycon/python-ucto) · ⭐ 31 · not detected
- [python-frog](https://github.com/proycon/python-frog) · ⭐ 49 · GPL-3.0
- [colibri-core](https://github.com/proycon/colibri-core) · ⭐ 136 · GPL-3.0
- [spaCy](https://github.com/explosion/spaCy) · ⭐ 34.2k · MIT
- [Neofuzz](https://github.com/x-tabdeveloping/neofuzz) · ⭐ 52 · MIT
- [jellyfish](https://github.com/jamesturk/jellyfish) · ⭐ 2.2k · MIT
- [editdistance](https://pypi.org/project/editdistance/) ⚠️
- [CLTK](https://github.com/cltk/cltk) · ⭐ 932 · MIT
- [Rasa](https://github.com/RasaHQ/rasa) · ⭐ 21.4k · Apache-2.0
- [Dedupe](https://github.com/dedupeio/dedupe) · ⭐ 4.5k · MIT
- [NALP](https://github.com/gugarosa/nalp) · ⭐ 25 · Apache-2.0
- [Haystack](https://github.com/deepset-ai/haystack) · ⭐ 27.3k · Apache-2.0
- [CometLLM](https://github.com/comet-ml/comet-llm) · ⭐ 23.7k · Apache-2.0
- [NobodyWho](https://github.com/nobodywho-ooo/nobodywho) · ⭐ 1.7k · EUPL-1.2
- [Transformers](https://github.com/huggingface/transformers) · ⭐ 170.2k · Apache-2.0
- [VeritasGraph](https://github.com/bibinprathap/VeritasGraph) · ⭐ 327 · MIT
- [yasbd-lib](https://github.com/speedyk-005/yasbd-lib) · ⭐ 40 · MPL-2.0
- [SlopTotal](https://github.com/pablocaeg/sloptotal) · ⭐ 302 · MIT
- [Lipi](https://github.com/A35-777/lipi) · ⭐ 5 · MIT
- [autofit2](https://github.com/neospe/autofit2) · ⭐ 17 · MIT

#### General-Purpose Machine Learning

- [ray3.run](https://ray3.run) ⚠️
- [Aim](https://github.com/aimhubio/aim) · ⭐ 6.3k · Apache-2.0
- [TopFreePrompts by LucyBrain](https://topfreeprompts.com) ⚠️
- [Microsoft ML for Apache Spark](https://github.com/Azure/mmlspark) · ⭐ 5.3k · MIT
- [Shapley](https://github.com/benedekrozemberczki/shapley) · ⭐ 228 · MIT
- [igel](https://github.com/nidhaloff/igel) · ⭐ 3.1k · MIT
- [PyTorch Frame](https://github.com/pyg-team/pytorch-frame) · ⭐ 801 · MIT
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric) · ⭐ 24.2k · MIT
- [PyTorch Geometric Temporal](https://github.com/benedekrozemberczki/pytorch_geometric_temporal) · ⭐ 3.0k · MIT
- [Little Ball of Fur](https://github.com/benedekrozemberczki/littleballoffur) · ⭐ 715 · GPL-3.0
- [Auto_ViML](https://github.com/AutoViML/Auto_ViML) · ⭐ 549 · Apache-2.0
- [PyOD](https://github.com/yzhao062/pyod) · ⭐ 10.1k · BSD-2-Clause
- [mojolearn](https://github.com/mojolearn/mojolearn) · ⭐ 12 · Apache-2.0
- [Couler](https://github.com/couler-proj/couler) · ⭐ 944 · Apache-2.0
- [dtaidistance](https://github.com/wannesm/dtaidistance) · ⭐ 1.2k · see repo
- [einops](https://github.com/arogozhnikov/einops) · ⭐ 9.7k · MIT
- [XGBoost](https://github.com/dmlc/xgboost) · ⭐ 29.1k · Apache-2.0
- [InterpretML](https://github.com/interpretml/interpret) · ⭐ 7.0k · MIT
- [pyinterpret](https://github.com/mowne67/pyinterpret) · ⭐ 1 · MIT
- [ChefBoost](https://github.com/serengil/chefboost) · ⭐ 489 · MIT
- [Apache SINGA](https://singa.apache.org) ⚠️
- [MLlib in Apache Spark](http://spark.apache.org/docs/latest/mllib-guide.html) ⚠️
- [Towhee](https://towhee.io) ⚠️
- [scikit-learn](https://scikit-learn.org/) ⚠️
- [metric-learn](https://github.com/metric-learn/metric-learn) · ⭐ 1.4k · MIT
- [MCP Memory Service](https://github.com/doobidoo/mcp-memory-service) · ⭐ 2.2k · Apache-2.0
- [OpenMetricLearning](https://github.com/OML-Team/open-metric-learning) · ⭐ 999 · Apache-2.0
- [Intel(R) Extension for Scikit-learn](https://github.com/intel/scikit-learn-intelex) · ⭐ 1.4k · Apache-2.0
- [SimpleAI](https://github.com/simpleai-team/simpleai) · ⭐ 999 · MIT
- [astroML](https://www.astroml.org/) ⚠️
- [graphlab-create](https://turi.com/products/create/docs/) ⚠️
- [BigML](https://bigml.com) ⚠️
- [pattern](https://github.com/clips/pattern) · ⭐ 8.9k · BSD-3-Clause
- [Neurolink](https://github.com/juspay/neurolink) · ⭐ 185 · MIT
- [keras](https://github.com/keras-team/keras) · ⭐ 64.5k · Apache-2.0
- [prophet](https://facebook.github.io/prophet/) ⚠️
- [skforecast](https://github.com/skforecast/skforecast) · ⭐ 1.6k · BSD-3-Clause
- [Feature-engine](https://github.com/feature-engine/feature_engine) · ⭐ 2.3k · BSD-3-Clause
- [PhilanthroPy](https://github.com/PhilanthroPy-Project/PhilanthroPy) · ⭐ 16 · MIT
- [gensim](https://github.com/RaRe-Technologies/gensim) · ⭐ 16.5k · LGPL-2.1
- [Gower Express](https://github.com/momonga-ml/gower-express.git) · ⭐ 15 · MIT
- [tweetopic](https://centre-for-humanities-computing.github.io/tweetopic/) ⚠️
- [topicwizard](https://github.com/x-tabdeveloping/topic-wizard) · ⭐ 147 · MIT
- [Surprise](https://surpriselib.com) ⚠️
- [implicit](https://implicit.readthedocs.io/en/latest/quickstart.html) ⚠️
- [LightFM](https://making.lyst.com/lightfm/docs/home.html) ⚠️
- [thinking bayes](https://github.com/AllenDowney/ThinkBayes) · ⭐ 1.7k · not detected
- [nilearn](https://github.com/nilearn/nilearn) · ⭐ 1.5k · BSD-3-Clause
- [neuropredict](https://github.com/raamana/neuropredict) · ⭐ 105 · Apache-2.0
- [imbalanced-learn](https://imbalanced-learn.org/stable/) ⚠️
- [imbalanced-ensemble](https://github.com/ZhiningLiu1998/imbalanced-ensemble) · ⭐ 428 · MIT
- [pyhsmm](https://github.com/mattjj/pyhsmm) · ⭐ 577 · MIT
- [SKLL](https://github.com/EducationalTestingService/skll) · ⭐ 561 · see repo
- [TensorFlow](https://github.com/tensorflow/tensorflow/) · ⭐ 200.3k · Apache-2.0
- [pomegranate](https://github.com/jmschrei/pomegranate) · ⭐ 3.5k · MIT
- [python-timbl](https://github.com/proycon/python-timbl) · ⭐ 19 · GPL-3.0
- [deap](https://github.com/deap/deap) · ⭐ 6.5k · LGPL-3.0
- [mlxtend](https://github.com/rasbt/mlxtend) · ⭐ 5.2k · see repo
- [Optunity](https://optunity.readthedocs.io/en/latest/) ⚠️
- [Neural Networks and Deep Learning](https://github.com/mnielsen/neural-networks-and-deep-learning) · ⭐ 18.1k · not detected
- [Annoy](https://github.com/spotify/annoy) · ⭐ 14.4k · Apache-2.0
- [TPOT](https://github.com/EpistasisLab/tpot) · ⭐ 10.1k · LGPL-3.0
- [pgmpy](https://github.com/pgmpy/pgmpy) · ⭐ 3.4k · MIT
- [Orange](https://orange.biolab.si/) ⚠️
- [fuku-ml](https://github.com/fukuball/fuku-ml) · ⭐ 286 · MIT
- [PyTorch](https://github.com/pytorch/pytorch) · ⭐ 106.3k · see repo
- [PyTorch Lightning](https://github.com/PyTorchLightning/pytorch-lightning) · ⭐ 31.6k · Apache-2.0
- [skorch](https://github.com/skorch-dev/skorch) · ⭐ 6.2k · BSD-3-Clause
- [Edward](http://edwardlib.org/) ⚠️
- [CatBoost](https://github.com/catboost/catboost) · ⭐ 9.3k · Apache-2.0
- [Parris](https://github.com/jgreenemi/Parris) · ⭐ 316 · see repo
- [MindsDB](https://github.com/mindsdb/mindsdb) · ⭐ 39.9k · MIT
- [Microsoft Recommenders](https://github.com/Microsoft/Recommenders) · ⭐ 22.0k · MIT
- [BentoML](https://github.com/bentoml/bentoml) · ⭐ 9.0k · Apache-2.0
- [Cornac](https://github.com/PreferredAI/cornac) · ⭐ 1.1k · Apache-2.0
- [JAX](https://github.com/google/jax) · ⭐ 36.8k · Apache-2.0
- [Fastai](https://github.com/fastai/fastai) · ⭐ 28.3k · Apache-2.0
- [Lightwood](https://github.com/mindsdb/lightwood) · ⭐ 515 · GPL-3.0
- [bayeso](https://github.com/jungtaekkim/bayeso) · ⭐ 97 · MIT
- [mljar-supervised](https://github.com/mljar/mljar-supervised) · ⭐ 3.3k · MIT
- [Determined](https://github.com/determined-ai/determined) · ⭐ 3.2k · Apache-2.0
- [PySyft](https://github.com/OpenMined/PySyft) · ⭐ 10.1k · Apache-2.0
- [sktime](https://github.com/alan-turing-institute/sktime) · ⭐ 10.1k · BSD-3-Clause
- [OPFython](https://github.com/gugarosa/opfython) · ⭐ 38 · Apache-2.0
- [Opytimizer](https://github.com/gugarosa/opytimizer) · ⭐ 632 · Apache-2.0
- [Gradio](https://github.com/gradio-app/gradio) · ⭐ 44.4k · Apache-2.0
- [Hub](https://github.com/activeloopai/Hub) · ⭐ 9.3k · Apache-2.0
- [River](https://github.com/online-ml/river) · ⭐ 6.2k · BSD-3-Clause
- [FEDOT](https://github.com/nccr-itmo/FEDOT) · ⭐ 716 · BSD-3-Clause
- [Sklearn-genetic-opt](https://github.com/rodrigo-arenas/Sklearn-genetic-opt) · ⭐ 398 · MIT
- [Evidently](https://github.com/evidentlyai/evidently) · ⭐ 8.2k · Apache-2.0
- [Streamlit](https://github.com/streamlit/streamlit) · ⭐ 46.9k · Apache-2.0
- [Optuna](https://github.com/optuna/optuna) · ⭐ 15.3k · MIT
- [SKSurrogate](https://github.com/mghasemi/sksurrogate) · ⭐ 2 · MIT
- [Deepchecks](https://github.com/deepchecks/deepchecks) · ⭐ 4.1k · see repo
- [Shapash](https://github.com/MAIF/shapash) · ⭐ 3.3k · Apache-2.0
- [Eurybia](https://github.com/MAIF/eurybia) · ⭐ 224 · Apache-2.0
- [Colossal-AI](https://github.com/hpcaitech/ColossalAI) · ⭐ 41.4k · Apache-2.0
- [skrub](https://github.com/skrub-data/skrub) · ⭐ 1.7k · BSD-3-Clause
- [scikit-link](https://github.com/rodrigo-arenas/scikit-link) · ⭐ 2 · MIT
- [Upgini](https://github.com/upgini/upgini) · ⭐ 362 · BSD-3-Clause
- [SKBEL](https://github.com/robinthibaut/skbel) · ⭐ 30 · BSD-3-Clause
- [NannyML](https://bit.ly/nannyml-github-machinelearning) ⚠️
- [cleanlab](https://github.com/cleanlab/cleanlab) · ⭐ 11.8k · Apache-2.0
- [AutoGluon](https://github.com/awslabs/autogluon) · ⭐ 10.9k · Apache-2.0
- [PyBroker](https://github.com/edtechre/pybroker) · ⭐ 3.8k · see repo
- [Frouros](https://github.com/IFCA/frouros) · ⭐ 263 · BSD-3-Clause
- [Adaptive Reliability Layer](https://github.com/pberlizov/adaptive-reliability-layer) · ⭐ 6 · see repo
- [CometML](https://github.com/comet-ml/comet-examples) · ⭐ 177 · Apache-2.0
- [ClearML](https://github.com/clearml/clearml) · ⭐ 7.0k · Apache-2.0
- [Opik](https://github.com/comet-ml/opik) · ⭐ 23.7k · Apache-2.0
- [pyclugen](https://github.com/clugen/pyclugen) · ⭐ 10 · MIT
- [mlforgex](https://github.com/dhgefergfefruiwefhjhcduc/ML_Forgex) · ⭐ 1 · MIT
- [autobatcher](https://github.com/doublewordai/autobatcher) · ⭐ 24 · MIT
- [Future AGI](https://github.com/future-agi/future-agi) · ⭐ 3.8k · Apache-2.0
- [GNN Fraud Ring Detection](https://github.com/RishabhPande/GNN-fraud-ring-detection) · ⭐ 1 · MIT
- [eigenkit](https://github.com/eigenorbit/eigenkit) · ⭐ 44 · Apache-2.0
- [aidflow](https://github.com/aigensys-labs/aidflow) · ⭐ 8 · see repo
- [dashAI](https://github.com/DashAISoftware/dashAI) · ⭐ 517 · MIT
- [splytters](https://github.com/gxlarson/splytters) · ⭐ 4 · MIT

#### Data Analysis / Data Visualization

- [DataComPy](https://github.com/capitalone/datacompy) · ⭐ 677 · Apache-2.0
- [Cartopy](https://scitools.org.uk/cartopy/docs/latest/) ⚠️
- [SciPy](https://www.scipy.org/) ⚠️
- [NumPy](https://www.numpy.org/) ⚠️
- [Numba](https://numba.pydata.org/) ⚠️
- [NetworkX](https://networkx.github.io/) ⚠️
- [igraph](https://igraph.org/python/) ⚠️
- [Pandas](https://pandas.pydata.org/) ⚠️
- [ParaMonte](https://github.com/cdslaborg/paramonte) · ⭐ 308 · see repo
- [Vaex](https://github.com/vaexio/vaex) · ⭐ 8.5k · MIT
- [PyMC](https://github.com/pymc-devs/pymc) · ⭐ 9.9k · see repo
- [PyDy](https://www.pydy.org/) ⚠️
- [SymPy](https://github.com/sympy/sympy) · ⭐ 15.2k · see repo
- [statsmodels](https://github.com/statsmodels/statsmodels) · ⭐ 11.8k · BSD-3-Clause
- [astropy](https://www.astropy.org/) ⚠️
- [matplotlib](https://matplotlib.org/) ⚠️
- [bokeh](https://github.com/bokeh/bokeh) · ⭐ 20.5k · BSD-3-Clause
- [plotly](https://plot.ly/python/) ⚠️
- [altair](https://github.com/altair-viz/altair) · ⭐ 10.5k · BSD-3-Clause
- [ggfortify](https://github.com/sinhrks/ggfortify) · ⭐ 541 · see repo
- [pygal](http://pygal.org/en/stable/) ⚠️
- [PyQtGraph](https://github.com/pyqtgraph/pyqtgraph) · ⭐ 4.5k · see repo
- [emcee](https://github.com/dfm/emcee) · ⭐ 1.6k · MIT
- [vispy](https://github.com/vispy/vispy) · ⭐ 3.6k · see repo
- [Seaborn](https://seaborn.pydata.org/) ⚠️
- [bqplot](https://github.com/bloomberg/bqplot) · ⭐ 3.7k · Apache-2.0
- [Superset](https://github.com/apache/incubator-superset) · ⭐ 76.1k · Apache-2.0
- [Dora](https://github.com/nathanepstein/dora) · ⭐ 648 · not detected
- [Ruffus](http://www.ruffus.org.uk) ⚠️
- [somoclu](https://github.com/peterwittek/somoclu) · ⭐ 278 · MIT
- [PyCM](https://github.com/sepandhaghighi/pycm) · ⭐ 1.5k · MIT
- [Dash](https://github.com/plotly/dash) · ⭐ 24.6k · MIT
- [TensorWatch](https://github.com/microsoft/tensorwatch) · ⭐ 3.5k · MIT
- [Flama](https://github.com/vortico/flama) · ⭐ 307 · Apache-2.0

#### Misc Scripts / iPython Notebooks / Codebases

- [minidiff](https://github.com/ahoynodnarb/minidiff) · ⭐ 3 · not detected
- [handsonml](https://github.com/ageron/handson-ml) · ⭐ 25.6k · Apache-2.0
- [hyperopt](https://github.com/hyperopt/hyperopt-sklearn) · ⭐ 1.6k · see repo
- [A gallery of interesting IPython notebooks](https://github.com/jupyter/jupyter/wiki/A-gallery-of-interesting-Jupyter-Notebooks) · ⭐ 15.4k · BSD-3-Clause
- [ipython-notebooks](https://github.com/ogrisel/notebooks) · ⭐ 576 · not detected
- [Allen Downey’s Think Bayes Code](https://github.com/AllenDowney/ThinkBayes) · ⭐ 1.7k · not detected
- [Allen Downey’s Think Complexity Code](https://github.com/AllenDowney/ThinkComplexity) · ⭐ 119 · not detected
- [Python Programming for the Humanities](https://www.karsdorp.io/python-course/) ⚠️
- [Optunity examples](http://optunity.readthedocs.io/en/latest/notebooks/index.html) ⚠️
- [Practical XGBoost in Python](https://parrotprediction.teachable.com/p/practical-xgboost-in-python) ⚠️
- [Pydata book](https://github.com/wesm/pydata-book) · ⭐ 25.2k · see repo
- [Homemade Machine Learning](https://github.com/trekhleb/homemade-machine-learning) · ⭐ 24.9k · MIT
- [the-elements-of-statistical-learning](https://github.com/maitbayev/the-elements-of-statistical-learning) · ⭐ 431 · MIT
- [Keras Tuner](https://github.com/keras-team/keras-tuner) · ⭐ 2.9k · Apache-2.0

#### Neural Networks

- [fenn](https://github.com/pyfenn/fenn) · ⭐ 89 · MIT
- [Kinho](https://github.com/kinhosz/Neural) · ⭐ 40 · MIT
- [Machine Learning, Data Science and Deep Learning with Python](https://www.manning.com/livevideo/machine-learning-data-science-and-deep-learning-with-python) ⚠️
- [Jina AI](https://jina.ai/) ⚠️
- [ANEE](https://github.com/abkmystery/ANEE) · ⭐ 2 · Apache-2.0
- [zij](https://github.com/junaidaliop/zij) · ⭐ 25 · Apache-2.0
- [HypercubeESN](https://github.com/dliptak001/HypercubeESN) · ⭐ 1 · Apache-2.0
- [HypercubeWTF](https://github.com/dliptak001/HypercubeWTF) · ⭐ 1 · Apache-2.0
- [HypercubeCascade](https://github.com/dliptak001/HypercubeCascade) · ⭐ 1 · Apache-2.0
- [HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield) · ⭐ 1 · Apache-2.0

#### Spiking Neural Networks

- [Rockpool](https://github.com/synsense/rockpool) · ⭐ 94 · AGPL-3.0
- [Sinabs](https://github.com/synsense/sinabs) · ⭐ 127 · Apache-2.0
- [Tonic](https://github.com/neuromorphs/tonic) · ⭐ 304 · GPL-3.0

#### Python Survival Analysis

- [lifelines](https://github.com/CamDavidsonPilon/lifelines) · ⭐ 2.6k · MIT
- [Scikit-Survival](https://github.com/sebp/scikit-survival) · ⭐ 1.3k · GPL-3.0

#### Federated Learning

- [Flower](https://flower.dev/) ⚠️
- [PySyft](https://github.com/OpenMined/PySyft) · ⭐ 10.1k · Apache-2.0
- [Tensorflow-Federated](https://www.tensorflow.org/federated) ⚠️

#### Reinforcement Learning

- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) · ⭐ 12.9k · MIT
- [ViZDoom](https://github.com/mwydmuch/ViZDoom) · ⭐ 2.1k · not detected
- [SLM Lab](https://github.com/kengz/SLM-Lab) · ⭐ 1.4k · MIT
- [metaworld](https://github.com/rlworkgroup/metaworld) · ⭐ 1.9k · MIT
- [acme](https://deepmind.com/research/publications/Acme) ⚠️
- [Spinning Up](https://spinningup.openai.com) ⚠️
- [Maze](https://github.com/enlite-ai/maze) · ⭐ 295 · see repo
- [RLlib](https://github.com/ray-project/ray) · ⭐ 44.6k · Apache-2.0
- [DI-engine](https://github.com/opendilab/DI-engine) · ⭐ 3.6k · Apache-2.0
- [Gym4ReaL](https://github.com/Daveonwave/gym4ReaL) · ⭐ 48 · Apache-2.0

#### Speech Recognition

- [EspNet](https://github.com/espnet/espnet) · ⭐ 10.0k · Apache-2.0
- [VoxRT](https://github.com/VoxRT/voxrt-asr-linux) · ⭐ 9 · Apache-2.0
- [tiny-audio](https://github.com/alexkroman/tiny-audio) · ⭐ 180 · MIT

#### Development Tools

- [CodeFlash.AI](https://www.codeflash.ai/) ⚠️

### Ruby

#### Natural Language Processing

- [Treat](https://github.com/louismullie/treat) · ⭐ 1.4k · see repo
- [UEA Stemmer](https://github.com/ealdent/uea-stemmer) · ⭐ 55 · Apache-2.0

#### General-Purpose Machine Learning

- [Awesome Machine Learning with Ruby](https://github.com/arbox/machine-learning-with-ruby) · ⭐ 2.2k · CC0-1.0
- [CardMagic-Classifier](https://github.com/cardmagic/classifier) · ⭐ 749 · see repo
- [rumale](https://github.com/yoshoku/rumale) · ⭐ 925 · BSD-3-Clause

#### Data Analysis / Data Visualization

- [SciRuby](http://sciruby.com/) ⚠️
- [Bioruby](https://github.com/bioruby/bioruby) · ⭐ 382 · see repo

### Rust

#### General-Purpose Machine Learning

- [smartcore](https://github.com/smartcorelib/smartcore) · ⭐ 987 · Apache-2.0
- [linfa](https://github.com/rust-ml/linfa) · ⭐ 4.8k · Apache-2.0
- [candle](https://github.com/huggingface/candle) · ⭐ 21.6k · Apache-2.0
- [linfa](https://github.com/rust-ml/linfa) · ⭐ 4.8k · Apache-2.0
- [delta](https://github.com/delta-rs/delta) · ⭐ 417 · BSD-3-Clause

#### Deep Learning

- [tch-rs](https://github.com/LaurentMazare/tch-rs) · ⭐ 5.5k · Apache-2.0
- [burn](https://github.com/tracel-ai/burn) · ⭐ 16.5k · Apache-2.0

#### Natural Language Processing

- [huggingface/tokenizers](https://github.com/huggingface/tokenizers) · ⭐ 11.4k · Apache-2.0
- [rust-bert](https://github.com/guillaume-be/rust-bert) · ⭐ 3.1k · Apache-2.0
- [shimmy](https://github.com/Michael-A-Kuykendall/shimmy) · ⭐ 6.1k · Apache-2.0
- [shimmytok](https://github.com/Michael-A-Kuykendall/shimmytok) · ⭐ 28 · Apache-2.0

### R

#### General-Purpose Machine Learning

- [arules](https://cran.r-project.org/web/packages/arules/index.html) ⚠️
- [biglasso](https://cran.r-project.org/web/packages/biglasso/index.html) ⚠️
- [bmrm](https://cran.r-project.org/web/packages/bmrm/index.html) ⚠️
- [Boruta](https://cran.r-project.org/web/packages/Boruta/index.html) ⚠️
- [bst](https://cran.r-project.org/web/packages/bst/index.html) ⚠️
- [C50](https://cran.r-project.org/web/packages/C50/index.html) ⚠️
- [caret](https://topepo.github.io/caret/index.html) ⚠️
- [CatBoost](https://github.com/catboost/catboost) · ⭐ 9.3k · Apache-2.0
- [Clever Algorithms For Machine Learning](https://machinelearningmastery.com/) ⚠️
- [CORElearn](https://cran.r-project.org/web/packages/CORElearn/index.html) ⚠️
- [Cubist](https://cran.r-project.org/web/packages/Cubist/index.html) ⚠️
- [e1071](https://cran.r-project.org/web/packages/e1071/index.html) ⚠️
- [earth](https://cran.r-project.org/web/packages/earth/index.html) ⚠️
- [elasticnet](https://cran.r-project.org/web/packages/elasticnet/index.html) ⚠️
- [ElemStatLearn](https://cran.r-project.org/web/packages/ElemStatLearn/index.html) ⚠️
- [evtree](https://cran.r-project.org/web/packages/evtree/index.html) ⚠️
- [forecast](https://cran.r-project.org/web/packages/forecast/index.html) ⚠️
- [forecastHybrid](https://cran.r-project.org/web/packages/forecastHybrid/index.html) ⚠️
- [fpc](https://cran.r-project.org/web/packages/fpc/index.html) ⚠️
- [gamboostLSS](https://cran.r-project.org/web/packages/gamboostLSS/index.html) ⚠️
- [gbm](https://cran.r-project.org/web/packages/gbm/index.html) ⚠️
- [glmnet](https://cran.r-project.org/web/packages/glmnet/index.html) ⚠️
- [glmpath](https://cran.r-project.org/web/packages/glmpath/index.html) ⚠️
- [grplasso](https://cran.r-project.org/web/packages/grplasso/index.html) ⚠️
- [grpreg](https://cran.r-project.org/web/packages/grpreg/index.html) ⚠️
- [h2o](https://cran.r-project.org/web/packages/h2o/index.html) ⚠️
- [Introduction to Statistical Learning](https://www-bcf.usc.edu/~gareth/ISL/) ⚠️
- [ipred](https://cran.r-project.org/web/packages/ipred/index.html) ⚠️
- [kernlab](https://cran.r-project.org/web/packages/kernlab/index.html) ⚠️
- [klaR](https://cran.r-project.org/web/packages/klaR/index.html) ⚠️
- [L0Learn](https://cran.r-project.org/web/packages/L0Learn/index.html) ⚠️
- [lasso2](https://cran.r-project.org/web/packages/lasso2/index.html) ⚠️
- [LiblineaR](https://cran.r-project.org/web/packages/LiblineaR/index.html) ⚠️
- [LogicReg](https://cran.r-project.org/web/packages/LogicReg/index.html) ⚠️
- [mboost](https://cran.r-project.org/web/packages/mboost/index.html) ⚠️
- [medley](https://www.kaggle.com/general/3661) ⚠️
- [mlr](https://cran.r-project.org/web/packages/mlr/index.html) ⚠️
- [ncvreg](https://cran.r-project.org/web/packages/ncvreg/index.html) ⚠️
- [party](https://cran.r-project.org/web/packages/party/index.html) ⚠️
- [partykit](https://cran.r-project.org/web/packages/partykit/index.html) ⚠️
- [penalized](https://cran.r-project.org/web/packages/penalized/index.html) ⚠️
- [penalizedSVM](https://cran.r-project.org/web/packages/penalizedSVM/index.html) ⚠️
- [quantregForest](https://cran.r-project.org/web/packages/quantregForest/index.html) ⚠️
- [randomForest](https://cran.r-project.org/web/packages/randomForest/index.html) ⚠️
- [randomForestSRC](https://cran.r-project.org/web/packages/randomForestSRC/index.html) ⚠️
- [rattle](https://cran.r-project.org/web/packages/rattle/index.html) ⚠️
- [rda](https://cran.r-project.org/web/packages/rda/index.html) ⚠️
- [rgenoud](https://cran.r-project.org/web/packages/rgenoud/index.html) ⚠️
- [Rmalschains](https://cran.r-project.org/web/packages/Rmalschains/index.html) ⚠️
- [rpart](https://cran.r-project.org/web/packages/rpart/index.html) ⚠️
- [RPMM](https://cran.r-project.org/web/packages/RPMM/index.html) ⚠️
- [RSNNS](https://cran.r-project.org/web/packages/RSNNS/index.html) ⚠️
- [RWeka](https://cran.r-project.org/web/packages/RWeka/index.html) ⚠️
- [RXshrink](https://cran.r-project.org/web/packages/RXshrink/index.html) ⚠️
- [spectralGraphTopology](https://cran.r-project.org/web/packages/spectralGraphTopology/index.html) ⚠️
- [SuperLearner](https://github.com/ecpolley/SuperLearner) · ⭐ 296 · not detected
- [tree](https://cran.r-project.org/web/packages/tree/index.html) ⚠️
- [varSelRF](https://cran.r-project.org/web/packages/varSelRF/index.html) ⚠️
- [Optunity](https://optunity.readthedocs.io/en/latest/) ⚠️
- [igraph](https://igraph.org/r/) ⚠️
- [clugenr](https://github.com/clugen/clugenr/) · ⭐ 5 · see repo

#### Data Manipulation | Data Analysis | Data Visualization

- [data.table](https://rdatatable.gitlab.io/data.table/) ⚠️
- [dplyr](https://www.rdocumentation.org/packages/dplyr/versions/0.7.8) ⚠️
- [ggplot2](https://ggplot2.tidyverse.org/) ⚠️
- [tmap](https://cran.r-project.org/web/packages/tmap/vignettes/tmap-getstarted.html) ⚠️
- [tm](https://www.rdocumentation.org/packages/tm/) ⚠️
- [shiny](https://shiny.rstudio.com/) ⚠️

### SAS

#### General-Purpose Machine Learning

- [Visual Data Mining and Machine Learning](https://www.sas.com/en_us/software/visual-data-mining-machine-learning.html) ⚠️
- [Enterprise Miner](https://www.sas.com/en_us/software/enterprise-miner.html) ⚠️
- [Factory Miner](https://www.sas.com/en_us/software/factory-miner.html) ⚠️

#### Data Analysis / Data Visualization

- [SAS/STAT](https://www.sas.com/en_us/software/stat.html) ⚠️
- [University Edition](https://www.sas.com/en_us/software/university-edition.html) ⚠️

#### Natural Language Processing

- [Contextual Analysis](https://www.sas.com/en_us/software/contextual-analysis.html) ⚠️
- [Sentiment Analysis](https://www.sas.com/en_us/software/sentiment-analysis.html) ⚠️
- [Text Miner](https://www.sas.com/en_us/software/text-miner.html) ⚠️

### Scala

#### Natural Language Processing

- [ScalaNLP](http://www.scalanlp.org/) ⚠️
- [Breeze](https://github.com/scalanlp/breeze) · ⭐ 3.5k · Apache-2.0
- [Spark NLP](https://github.com/JohnSnowLabs/spark-nlp) · ⭐ 4.2k · Apache-2.0

#### Data Analysis / Data Visualization

- [NDScala](https://github.com/SciScala/NDScala) · ⭐ 48 · AGPL-3.0
- [MLlib in Apache Spark](https://spark.apache.org/docs/latest/mllib-guide.html) ⚠️
- [Flink](https://flink.apache.org/) ⚠️
- [Spark Notebook](http://spark-notebook.io) ⚠️

#### General-Purpose Machine Learning

- [Microsoft ML for Apache Spark](https://github.com/Azure/mmlspark) · ⭐ 5.3k · MIT
- [ONNX-Scala](https://github.com/EmergentOrder/onnx-scala) · ⭐ 151 · AGPL-3.0
- [DeepLearning.scala](https://deeplearning.thoughtworks.school/) ⚠️
- [adam](https://github.com/bigdatagenomics/adam) · ⭐ 1.1k · Apache-2.0
- [bioscala](https://github.com/bioscala/bioscala) · ⭐ 115 · see repo
- [H2O Sparkling Water](https://github.com/h2oai/sparkling-water) · ⭐ 982 · Apache-2.0
- [FlinkML in Apache Flink](https://ci.apache.org/projects/flink/flink-docs-master/dev/libs/ml/index.html) ⚠️
- [SwiftLearner](https://github.com/valdanylchuk/swiftlearner/) · ⭐ 41 · BSD-2-Clause
- [Smile](https://haifengl.github.io/) ⚠️
- [isolation-forest](https://github.com/linkedin/isolation-forest) · ⭐ 268 · see repo

### Swift

#### General-Purpose Machine Learning

- [PredictionBuilder](https://github.com/denissimon/prediction-builder-swift) · ⭐ 13 · MIT
- [Awesome Core ML Models](https://github.com/likedan/Awesome-CoreML-Models) · ⭐ 7.1k · MIT

#### Speech Recognition

- [VoxRT](https://github.com/VoxRT/voxrt-asr-ios) · ⭐ 17 · Apache-2.0
- [Voz](https://desertant.com/models/voz/) ⚠️

### TensorFlow

#### General-Purpose Machine Learning

- [Awesome TensorFlow](https://github.com/jtoy/awesome-tensorflow) · ⭐ 17.5k · CC0-1.0
- [Golden TensorFlow](https://golden.com/wiki/TensorFlow) ⚠️

### Tools

#### Educational Tools

- [NN Visual](https://nn-visual.com) ⚠️
- [QuiddityML](https://quiddityml.com/?utm_source=github&utm_medium=awesome&utm_campaign=awesome-machine-learning) ⚠️

#### Neural Networks

- [BESSER Neural Network Editor](https://editor.besser-pearl.org) ⚠️

#### Misc

- [Wallaroo.AI](https://wallaroo.ai/) ⚠️
- [Infinity](https://github.com/infiniflow/infinity) · ⭐ 4.8k · Apache-2.0
- [Synthical](https://synthical.com) ⚠️
- [Humanloop](https://humanloop.com) ⚠️
- [Qdrant](https://qdrant.tech) ⚠️
- [Localforge](https://localforge.dev/) ⚠️
- [milvus](https://milvus.io) ⚠️
- [Weaviate](https://www.semi.technology/developers/weaviate/current/) ⚠️
- [txtai](https://github.com/neuml/txtai) · ⭐ 13.9k · Apache-2.0
- [MLReef](https://about.mlreef.com/) ⚠️
- [Chroma](https://www.trychroma.com/) ⚠️
- [Pinecone](https://www.pinecone.io/) ⚠️
- [CatalyzeX](https://chrome.google.com/webstore/detail/code-finder-for-research/aikkeehnlfpamidigaffhfmgbkdeheil) ⚠️
- [Notebooks](https://github.com/rlan/notebooks) · ⭐ 35 · MIT
- [Deepnote](https://github.com/deepnote/deepnote) · ⭐ 3.0k · Apache-2.0
- [DVC](https://github.com/iterative/dvc) · ⭐ 16.1k · Apache-2.0
- [DVClive](https://github.com/iterative/dvclive) · ⭐ 195 · Apache-2.0
- [VDP](https://github.com/instill-ai/vdp) · ⭐ 2.3k · see repo
- [Kedro](https://github.com/quantumblacklabs/kedro/) · ⭐ 11.1k · see repo
- [Hamilton](https://github.com/dagworks-inc/hamilton) · ⭐ 2.7k · Apache-2.0
- [guild.ai](https://guild.ai/) ⚠️
- [Sacred](https://github.com/IDSIA/sacred) · ⭐ 4.4k · MIT
- [Comet](https://www.comet.com/) ⚠️
- [MLFlow](https://mlflow.org/) ⚠️
- [Weights & Biases](https://www.wandb.com/) ⚠️
- [Arize AI](https://www.arize.com) ⚠️
- [MachineLearningWithTensorFlow2ed](https://www.manning.com/books/machine-learning-with-tensorflow-second-edition) ⚠️
- [Pythonizr](https://pythonizr.com) ⚠️
- [Flyte](https://flyte.org/) ⚠️
- [GPU Per Hour](https://gpuperhour.com) ⚠️
- [DockerDL](https://github.com/matifali/dockerdl) · ⭐ 86 · MIT
- [Fiddler AI](https://www.fiddler.ai) ⚠️
- [Maxim AI](https://getmaxim.ai) ⚠️
- [promptfoo](https://github.com/promptfoo/promptfoo) · ⭐ 28.7k · MIT
- [Agentic Radar](https://github.com/splx-ai/agentic-radar) · ⭐ 1.1k · Apache-2.0
- [ClawMoat](https://github.com/darfaz/clawmoat) · ⭐ 46 · MIT
- [Agentic Signal](https://github.com/code-forge-temple/agentic-signal) · ⭐ 184 · see repo
- [Agentfield](https://github.com/Agent-Field/agentfield) · ⭐ 2.7k · Apache-2.0
- [ScribePal](https://github.com/code-forge-temple/scribe-pal) · ⭐ 22 · GPL-3.0
- [Local LLM NPC](https://github.com/code-forge-temple/local-llm-npc) · ⭐ 55 · CC-BY-4.0
- [Awesome RAG Production](https://github.com/Yigtwxx/Awesome-RAG-Production) · ⭐ 308 · CC0-1.0
- [PraisonAI](https://github.com/MervinPraison/PraisonAI) · ⭐ 10.6k · MIT
- [RunAnywhere](https://github.com/RunanywhereAI/runanywhere-sdks) · ⭐ 10.4k · see repo
- [HyperAgency](https://github.com/vuics/h9y) · ⭐ 38 · see repo
- [Bread Dataset Viewer](https://github.com/Bread-Technologies/mle_vscode_extension) · ⭐ 7 · MIT
- [Bread WandB Viewer](https://github.com/Bread-Technologies/bread_wandb_viewer_extension) · ⭐ 9 · MIT
- [Cortexa](https://automata-index.vercel.app) ⚠️
- [LightlyStudio](https://github.com/lightly-ai/lightly-studio) · ⭐ 918 · Apache-2.0
- [SpontAlign-Autoresearch](https://github.com/GitsSaikat/SpontAlign-Autoresearch) · ⭐ 7 · MIT
- [Agnost AI](https://agnost.ai/) ⚠️
<!-- catalog:end -->

## Sources and rights

- [josephmisiti/awesome-machine-learning](https://github.com/josephmisiti/awesome-machine-learning): the names and links of the catalog come from it. Its `LICENSE` file currently contains no license text, so the descriptions were not copied.
- [wepe/MachineLearning](https://github.com/wepe/MachineLearning): its set of topics was taken into account. It has no license, so neither code nor text was copied.
- Stars, licenses and commit dates come from the GitHub API on the build date.

The chapters are written in our own words. This is an overview, not a textbook and not legal advice.

## Updating the lists

The "Frameworks and tools" and "Full catalog by language" sections are generated between HTML markers; do not edit them by hand. The selected tools are listed in `data/frameworks.tsv`.

```sh
python3 tools/build_catalog.py   # needs an authenticated gh
```
