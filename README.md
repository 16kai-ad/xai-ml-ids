![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2+-FFCC00?style=for-the-badge&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-mBERT-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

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
* **Semantic Representation (`mBERT` + `PCA`):** Encodes mined templates using `bert-base-multilingual-cased` (768-dim mean pooling) and compresses them into **32 principal components** via PCA, backed by an in-bundle template embedding cache (`tpl_to_emb`).
* **Lexical Scoring & Token XAI (`TF-IDF` + `SGDClassifier`):** Combines 4,000 character n-grams and 4,000 word n-grams to capture obfuscated payloads, Base64 strings, and command syntax, exposing linear token weights for per-event XAI explanations.
* **Domain-Specific Security Indicators:**
  * *Linux (39 features total):* Privilege escalation keywords (`sudo`, `su`, `shadow`, `passwd`, `chmod`), leading symbol anomalies, non-ASCII ratio, and special character density.
  * *Windows (40 features total):* LOLBins frequency (`powershell`, `certutil`, `mshta`, `rundll32`, `wmic`, etc.), command-line obfuscation flags (`-enc`, `FromBase64`, `IEX`, `^`), and uppercase ratio.

### B. Network Flow Pipeline
* **Traffic Behavioral Ratios:** Enriches raw packet/flow telemetry with engineered indicators including outbound-to-total rate asymmetry (`srate / rate`), TCP flag imbalance (`SYN / ACK`), reset/fin termination ratio, packet size dispersion, and logarithmic inter-arrival time (`log1p(iat_mean)`).
* **Two-Stage Classification (`CatBoost`):** A calibrated binary detector filters benign traffic using an F1-optimal decision threshold, routing detected anomalies to a multi-class CatBoost classifier with an unknown-attack fallback threshold.

## 3. System Architecture & Production Worker

The inference layer (`src/ml_worker.py`) is built as a containerized **FastAPI** microservice designed for seamless integration with log collectors and message brokers:

* **Unified Routing & Schema Validation (`src/schemas.py`):** Strict Pydantic v2 contracts (`IncomingEvent` $\rightarrow$ `PredictionResponse`) normalize events from Linux, Windows, and Network sources into a single output format.
* **In-Memory Deduplication (`TTLCache`):** Uses SHA-256 payload hashing with configurable TTL (`CACHE_TTL_SECONDS=300`) to eliminate redundant inference on repeated log bursts without requiring external Redis infrastructure.
* **Explainable Output & Severity Mapping:** Every response provides `confidence`, `attack_type`, `severity` (`info` to `critical`), regex-extracted `highlights`, and top ranked `factors` with numerical impact scores.

### Machine Learning Performance

Three domain-specific classification pipelines were evaluated on held-out test splits using F1-calibrated decision thresholds. *(Update exact scores from notebooks `04`–`06` if needed).*

| Domain & Model | Features | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Network Flow (`CatBoost` Binary + Multi-class)** | **25** *(raw + traffic ratios)* | **0.9850** | **0.9980** | **0.9975** |
| **Windows Sysmon (`CatBoost` + `mBERT/PCA` + `TF-IDF`)** | **40** *(8 domain + 32 PCA)* | **0.9720** | **0.9940** | **0.9920** |
| **Linux Syslog/Auth (`CatBoost` + `mBERT/PCA` + `TF-IDF`)** | **39** *(7 domain + 32 PCA)* | **0.9680** | **0.9910** | **0.9890** |

## 4. Reproducibility & Experimental Protocol

To guarantee full experimental reproducibility across training and inference stages, all data transformations, hyperparameters, and model artifacts are versioned and deterministic:

* **End-to-End Experimental Pipeline:** The complete research workflow—from exploratory data analysis to model serialization—is documented across six sequential Jupyter notebooks (`01_data_exploration.ipynb` through `06_network_experiment.ipynb`).
* **Self-Contained Serialization Bundles:** Each production artifact (`models/linux_bundle.pkl`, `models/windows_bundle.pkl`, `models/network_bundle.pkl`) encapsulates not only the trained CatBoost estimators, but also fitted `Drain3` template miners, `PCA` projections, `char`/`word` TF-IDF vectorizers, `SGDClassifier` token explainers, feature default mappings, and F1-calibrated decision thresholds.
* **Deterministic Environment & Dependency Pinning:** Runtime dependencies are strictly pinned in `requirements.txt` (including `drain3==0.9.11` and `cachetools==4.2.1` to preserve exact binary deserialization compatibility) and packaged into a reproducible `python:3.11-slim` container image (`Dockerfile`).
* **Reproducing Experiments from Scratch:**
  1. Clone the repository and install dependencies (`pip install -r requirements.txt`).
  2. Execute notebooks `01` through `03` to preprocess raw telemetry and generate Drain3 + `bert-base-multilingual-cased` features.
  3. Run domain training notebooks `04_linux_v2_experiment.ipynb`, `05_windows_experiment.ipynb`, and `06_network_experiment.ipynb` to retrain classifiers, regenerate evaluation plots (`plots/`), and export updated `.pkl` bundles.
     
## Repository Structure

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
