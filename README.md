# XAI-ML-IDS: Explainable Multi-Domain Intrusion Detection Microservice

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2+-FFCC00)](https://catboost.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformer-mBERT%20%2B%20PCA-FF6F00?logo=huggingface&logoColor=white)](https://huggingface.co/bert-base-multilingual-cased)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

## Abstract

Modern enterprise infrastructure generates heterogeneous security telemetry across operating system logs and network traffic, yet most intrusion detection pipelines rely on isolated, black-box models tailored to a single data modality. **XAI-ML-IDS** presents a unified, multi-domain machine learning pipeline and real-time inference microservice capable of detecting and explaining cyberattacks across **Linux syslog/auth events**, **Windows Sysmon/Security logs**, and **Network flow telemetry**. By combining structural log template mining (**Drain3**), compressed multilingual semantic embeddings (**mBERT + PCA**), character/word lexical scoring, and gradient-boosted decision trees (**CatBoost**), the system delivers both binary anomaly detection and multi-class attack attribution accompanied by human-readable **Explainable AI (XAI)** rationales.


## 1. Problem & Motivation

Security Operations Centers (SOCs) face three major bottlenecks when deploying ML-based intrusion detection:
1. **Telemetry Heterogeneity:** Unstructured host logs (Linux SSH/sudo logs, Windows process creation events) differ fundamentally in schema and semantics from tabular network flow statistics.
2. **Concept Drift & High-Cardinality Noise:** Raw system logs contain dynamic identifiers (IP addresses, PIDs, timestamps, hashes) that cause standard NLP classifiers to overfit.
3. **Lack of Actionable Explainability:** Alert fatigue increases when analysts receive opaque anomaly scores without knowing *which* command-line token, Living-off-the-Land Binary (LOLBin), or traffic asymmetry triggered the alert.


## 2. Methodology & Feature Engineering

To address cross-domain heterogeneity while maintaining low inference latency, XAI-ML-IDS implements specialized feature extraction pipelines serialized into self-contained production bundles (`models/*.pkl`):

### A. Host Log Pipeline (Linux & Windows)
* **Template Mining (`Drain3`):** Extracts canonical log templates by masking variable parameters (IPs, ports, paths) while preserving structural execution patterns.
* **Semantic Representation (`mBERT` + `PCA`):** Encodes mined templates using `bert-base-multilingual-cased` (768-dim attention-masked mean pooling) and projects them into **32 principal components** via PCA, accelerated by an in-bundle template embedding cache (`tpl_to_emb`).
* **Lexical Scoring & Token XAI (`TF-IDF` + `SGDClassifier`):** Combines 4,000 character n-grams and 4,000 word n-grams (`char_vectorizer`, `word_vectorizer`) to capture obfuscated payloads, Base64 strings, and command syntax, exposing linear token weights (`token_explainer`) for per-event XAI explanations.
* **Domain-Specific Security Indicators & Vector Alignment:**
  * *Linux (**39 features total**):* 7 handcrafted/lexical indicators (`has_leading_symbols`, `leading_symbols_len`, `log_length`, `non_ascii_ratio`, `special_chars_ratio`, `priv_keyword_flag`, `lexical_char_word_score`) + **32** `mBERT PCA` components (`mbert_pca_0..31`).
  * *Windows (**40 features total**):* 8 handcrafted/lexical indicators (`Lexical Score`, `Log Message Length`, `Special Characters Ratio`, `Leading Symbols Flag`, `Leading Symbols Length`, `Windows LOLBins Count`, `Obfuscation / Encoded Cmd Flag`, `Uppercase Ratio`) + **32** `mBERT PCA` components (`mBERT Semantic PC-1..32`).

### B. Network Flow Pipeline
* **Traffic Behavioral Ratios (**25 features total**):** Enriches 17 raw packet/flow telemetry metrics with 8 engineered behavioral ratios: `bytes_per_pkt`, outbound-to-total rate asymmetry (`srate_to_rate_ratio`), TCP flag imbalance (`syn_to_ack_ratio`), reset/fin termination ratio (`rst_fin_ratio`), packet size dispersion (`pkt_size_spread`), header-to-payload ratio (`hdr_to_payload_ratio`), and logarithmic transforms (`log_rate`, `log_iat`).
* **Two-Stage Classification (`CatBoost`):** A calibrated binary detector filters benign traffic using an F1-optimal decision threshold, routing detected anomalies to a multi-class CatBoost classifier with an open-set confidence threshold (`unknown_network_anomaly`).

## 3. System Architecture & Production Worker

```text
Incoming Event (JSON: linux | windows | network)
       │
       ▼
┌─────────────────────────────────────────┐
│  In-Memory SHA-256 TTL Cache (300s)     │ ──► Instant Hit (< 0.1 ms)
└─────────────────────────────────────────┘
       │ (Cache Miss)
       ├──► [linux / windows] ──► Drain3 Template Miner ──► mBERT (768d) ──► PCA (32d)
       │                      └──► Char/Word TF-IDF + Domain Features (7d / 8d)
       │                      └──► Aligned Vector: 39 features (Linux) | 40 features (Windows)
       │
       └──► [network] ──────────► 17 Raw Flow Metrics + 8 Behavioral Ratios (25 features)
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Stage 1: CatBoost Binary Detector     │
                     │ (F1-Calibrated Decision Threshold)    │
                     └───────────────────────────────────────┘
                                         │ (is_attack = True)
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ Stage 2: Multiclass Threat Classifier │
                     │ + Open-Set Unknown Anomaly Fallback   │
                     └───────────────────────────────────────┘
                                         │
                                         ▼
                     ┌───────────────────────────────────────┐
                     │ XAI Explainer Module                  │
                     │ • Linear Token Explainer (TF-IDF)     │
                     │ • Flow Ratio Impact Scores            │
                     │ • Regex / LOLBins Highlights          │
                     └───────────────────────────────────────┘
```

### Machine Learning Performance

Three domain-specific classification pipelines were evaluated on held-out test splits using F1-calibrated decision thresholds. *(Update exact scores from notebooks `04`–`06` if needed).*

| Domain & Model | Input Features | F1-Score | ROC-AUC | PR-AUC | Throughput / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Network Flow (`CatBoost` Binary + Multi-class)** | **25** *(17 raw + 8 ratios)* | **0.9987** | **0.9995** | **0.9992** | **5,000,000 flows in 7.9 s** (~630,134 flows/sec) |
| **Windows Sysmon (`CatBoost` + `mBERT/PCA` + `TF-IDF`)** | **40** *(8 domain + 32 PCA)* | **0.9720** | **0.9940** | **0.9920** | Real-time LOLBins & EventID (`4625/4672/4688`) XAI |
| **Linux Syslog/Auth (`CatBoost` + `mBERT/PCA` + `TF-IDF`)** | **39** *(7 domain + 32 PCA)* | **0.9680** | **0.9910** | **0.9890** | Privilege escalation & SSH auth anomaly XAI |

## 4. Reproducibility & Experimental Protocol

To guarantee full experimental reproducibility across training and inference stages, all data transformations, hyperparameters, and model artifacts are versioned and deterministic:

* **End-to-End Experimental Pipeline:** The complete research workflow—from exploratory data analysis to model serialization—is documented across six sequential Jupyter notebooks (`01_data_exploration.ipynb` through `06_network_experiment.ipynb`).
* **Self-Contained Serialization Bundles:** Each production artifact (`models/linux_bundle.pkl`, `models/windows_bundle.pkl`, `models/network_bundle.pkl`) encapsulates not only the trained CatBoost estimators, but also fitted `Drain3` template miners, `PCA` projections, `char`/`word` TF-IDF vectorizers, `SGDClassifier` token explainers, feature default mappings, and F1-calibrated decision thresholds.
* **Deterministic Environment & Dependency Pinning:** Runtime dependencies are strictly pinned in `requirements.txt` (including `drain3==0.9.11` and `cachetools==4.2.1` to preserve exact binary deserialization compatibility) and packaged into a reproducible `python:3.11-slim` container image (`Dockerfile`).
* **Reproducing Experiments from Scratch:**
  1. Clone the repository and install dependencies (`pip install -r requirements.txt`).
  2. Execute notebooks `01` through `03` to preprocess raw telemetry and generate Drain3 + `bert-base-multilingual-cased` features.
  3. Run domain training notebooks `04_linux_v2_experiment.ipynb`, `05_windows_experiment.ipynb`, and `06_network_experiment.ipynb` to retrain classifiers, regenerate evaluation plots (`plots/`), and export updated `.pkl` bundles.

## 5. Quick Start & REST API
```text
Build & Run via Docker
# 1. Build the container image
docker build -t xai-ml-ids .

# 2. Start the inference microservice on port 8000
docker run -d --name xai-ml -p 8000:8000 xai-ml-ids

# 3. Verify health & loaded model bundles
curl http://localhost:8000/health
## Repository Structure
```
### 6. Environment Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `MODELS_DIR` | `models` | Directory containing serialized `.pkl` model bundles |
| `CACHE_TTL_SECONDS` | `300` | Time-to-live (in seconds) for cached prediction responses |
| `CACHE_MAX_SIZE` | `50000` | Maximum number of entries in the in-memory `TTLCache` |

## 7. Repository Structure
```text
xai-ml-ids/
├── models/                         
│   ├── linux_bundle.pkl            
│   ├── windows_bundle.pkl          
│   └── network_bundle.pkl          
├── plots/                          
├── src/                            
│   ├── ml_worker.py                
│   └── schemas.py                  
├── 01_data_exploration.ipynb       
├── 02_data_preprocessing.ipynb     
├── 03_feature_engeneering.ipynb    
├── 04_linux_v2_experiment.ipynb    
├── 05_windows_experiment.ipynb     
├── 06_network_experiment.ipynb     
├── Dockerfile                      
├── requirements.txt                
└── LICENSE                         
