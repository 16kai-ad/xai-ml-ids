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

## Repository Structure

```text
xai-ml-ids/
├── models/                         # Serialized production model bundles
│   ├── linux_bundle.pkl            # Drain3 + PCA + TF-IDF + CatBoost (Linux)
│   ├── windows_bundle.pkl          # Drain3 + PCA + TF-IDF + CatBoost (Windows)
│   └── network_bundle.pkl          # Feature scaler/defaults + Binary & Multi-class CatBoost
├── plots/                          # Evaluation metrics, ROC/PR curves, and XAI visualizations
├── src/                            # FastAPI inference microservice
│   ├── ml_worker.py                # Main inference router, XAI extractors, and TTL cache
│   └── schemas.py                  # Pydantic request/response contracts
├── 01_data_exploration.ipynb       # Exploratory data analysis across telemetry sources
├── 02_data_preprocessing.ipynb     # Cleaning, normalization, and label harmonization
├── 03_feature_engeneering.ipynb    # Feature extraction (Drain3, mBERT, TF-IDF, flow ratios)
├── 04_linux_v2_experiment.ipynb    # Linux model training, threshold tuning, and XAI evaluation
├── 05_windows_experiment.ipynb     # Windows model training and LOLBins feature validation
├── 06_network_experiment.ipynb     # Network flow classification and multi-class evaluation
├── Dockerfile                      # Container build specification
├── requirements.txt                # Pinned Python dependencies
└── LICENSE                         # MIT License
