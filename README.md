# PrivacyGuard FL: Privacy-Preserving Cyber Threat Detection Using Federated Learning Across a Bank, Call Center, and College

A complete, full-stack, modular software application built for final-year B.Tech Computer Science projects and cybersecurity research. Demonstrates collaborative machine learning across three distinct enterprise sectors without centralizing or sharing private raw telemetry.

Hosted locally at: **[http://localhost:8000/](http://localhost:8000/)**  
REST API Documentation: **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## 🏛️ Participating Organizations (3 Silos)

1. **SecureBank (Financial Services):**
   - **Target Threat:** Financial transaction fraud, credential-stuffing account takeovers, and wire anomalies.
   - **Real Online Dataset:** Kaggle Financial Fraud / European Cardholders Benchmark (17,090 real records).
   - **Key Features:** Transaction amount, frequency, failed logins, source IP risk, unusual time indicators.

2. **ContactShield (Call Center Operations):**
   - **Target Threat:** Brute-force employee/agent logins, CRM support-system intrusions, and session anomalies.
   - **Real Online Dataset:** UNB / Kaggle CICIDS2017 Network Intrusion Benchmark (17,343 real records).
   - **Key Features:** Session duration, forward/backward packet counts, flow byte volume, port risk scores.

3. **CampusShield (Higher Education & Research):**
   - **Target Threat:** Student/staff portal intrusions, unauthorized access to academic records, and campus network botnets.
   - **Real Online Dataset:** UNB / Kaggle CSE-CIC-IDS2018 Academic Telemetry Benchmark (15,553 real records).
   - **Key Features:** Portal resource entropy, flow duration, anomalous access timestamps, student agent shifts.

Total consortium training records: **49,986 real online records** (39,988 train / 9,998 test).

---

## 🛡️ Core Capabilities & Privacy Guarantees

- **Strict Data Locality:** Raw customer logs and packet captures never leave on-premises directories (`data/organizations/`). Only model parameter updates ($\Delta w, \Delta b$) or cryptographic masks are exchanged.
- **Section 13 Online Dataset Manager:** Integrated downloader, SHA-256 verifier, cached previewer, and silo assigner supporting official benchmarks.
- **ML Model Laboratory (Category A vs. Category B):**
  - *Category A (Federated):* Logistic Regression, Multi-Layer Perceptron (MLP), Deep Autoencoder.
  - *Category B (Local Benchmarks):* Decision Tree, Random Forest, KNN, Naive Bayes, Isolation Forest, SVM, K-Means.
- **Differential Privacy (DP-SGD):** $L_2$ norm update clipping ($C=1.0$), Gaussian perturbation ($\sigma = \frac{z \cdot C}{K}$), and Rényi DP composition accountant ($\epsilon \le 2.45, \delta = 10^{-4}$).
- **Bonawitz Secure Aggregation:** Pairwise random zero-sum cancellation masks ($\sum_i m_i = 0$), mathematically concealing individual client gradients from the coordinator.
- **Byzantine Robustness:** Krum, Trimmed Mean, and Coordinate Median aggregators rejecting malicious sign-flipping or poisoned updates.
- **Interactive Threat Scanner:** Live simulator evaluating 10 telemetry indicators with probability risk gauge and feature attribution.

---

## 🚀 Quickstart Guide

### 1. Requirements
- Python 3.10+ (tested on Python 3.12)
- Windows, macOS, or Linux

### 2. Installation
```bash
# Create and activate a virtual environment
python -m venv .venv

# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Launch Application
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open your browser and navigate to **[http://localhost:8000/](http://localhost:8000/)**.

### 4. Running Automated Tests
```bash
pytest tests/test_privacyguard.py -v
```

---

## 📁 Repository Structure

```
├── app/
│   ├── api/                  # FastAPI REST routes (orgs, datasets, models, training, privacy, reports)
│   ├── core/                 # Security, hashing, exception handlers, logging
│   ├── database/             # SQLite repository and Pydantic schemas
│   ├── federated/            # Central FedAvg coordinator and communication round logic
│   ├── ml/                   # Category A (FedAvg) and Category B (Local baselines) models
│   ├── organizations/        # Adapters and preprocessing for Bank, Call Center, and College
│   ├── privacy/              # Differential privacy, Rényi accountant, SecAgg, Krum aggregator
│   └── services/             # Online Dataset Manager (Section 13) and experiment orchestrator
├── data/
│   ├── cache/                # Cached Kaggle & UNB dataset CSVs
│   └── organizations/        # Isolated local train/test splits for the 3 silos
├── frontend/
│   ├── css/style.css         # Responsive cybersecurity UI (Dark & Light themes)
│   ├── js/main.js            # Frontend JavaScript client & Chart.js visualizer
│   └── index.html            # Main SPA dashboard
├── scripts/
│   └── finalize_10k_online_datasets.py # Script for downloading and ingesting 10,000+ real records
├── tests/
│   └── test_privacyguard.py  # Comprehensive test suite covering all 9 subsystems
├── requirements.txt
└── README.md
```

---

## 📜 Academic Integrity & Licensing
This software was created as an academic B.Tech Computer Science capstone implementation. All public datasets are used strictly under their respective educational and open-research licenses (CC BY-SA 4.0, Apache-2.0, UNB Academic License).
