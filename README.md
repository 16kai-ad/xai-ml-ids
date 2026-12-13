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

# Explainable Multi-Domain Intrusion Detection System

Unified machine learning inference service for explainable anomaly and attack detection across heterogeneous telemetry sources: **Linux syslog/auth logs**, **Windows Sysmon/Event logs**, and **Network flow metrics**.

## Key Capabilities
- **Multi-Domain Detection Pipeline:**
  - **Linux & Windows Host Logs:** Drain3 log template mining + multilingual BERT (`bert-base-multilingual-cased`) embeddings compressed via PCA + lexical char/word TF-IDF scoring (`SGDClassifier`) + domain-specific indicators (privilege escalation flags, LOLBins count, command obfuscation).
  - **Network Flows:** Raw flow telemetry enriched with engineered traffic ratios (SYN/ACK asymmetry, outbound rate ratio, log inter-arrival time) + binary and multi-class CatBoost classifiers.
- **Explainable AI (XAI):** Returns human-readable attack `highlights` (LOLBins, suspicious CLI flags, anomalous flow rates) and ranked feature contribution `factors` for every prediction.
- **Production-Ready Inference Worker:** Built with FastAPI and Pydantic v2, featuring an in-memory `TTLCache` (SHA-256 event deduplication) and unified severity scoring (`info`, `low`, `medium`, `high`, `critical`).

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
