# PhishGuard — Static Phishing URL Detector

A FastAPI web app and machine learning pipeline that scores suspicious URLs and explains **why** they look risky — using **pure static analysis** (it never visits or fetches submitted links, avoiding SSRF/malware exposure).

---

## Key Engineering Story: Catching Fake 99.3% Accuracy

This project started with real phishing URLs (**OpenPhish** + **Phishing.Database**) vs. **Tranco** top domains and **UNB CIC** benign URLs (10,000 total rows, split **grouped by domain** via `GroupShuffleSplit` so two links from the same domain never leak between train and test).

| Iteration | Dataset / Features | Model | Test F1 | `github.com/login` | `google.com/search` |
|---|---|---|---:|---:|---:|
| v1 | Tranco bare homepages vs. phishing (all 18 features) | Random Forest | 0.9932 *(shortcut!)* | 95.8% PHISHING | 99.5% PHISHING |
| v2 | Added UNB 2016 deep benign URLs (all 18 features) | Random Forest | 0.9827 *(2016 vs. 2026!)* | 94.6% PHISHING | 97.2% PHISHING |
| **v3 (current)** | **Clean host-focused features (`www.` stripped)** | **Logistic Regression** | **0.9146** | **8.1% SAFE** | **7.3% SAFE** |

**What went wrong in v1 & v2?**
- In v1, Tranco safe URLs had `path_length = 0` and `is_https = 1`, so the model cheated by guessing *"has a `/` or `http://` = phishing."*
- In v2, UNB benign URLs were from 2016 (avg length `115`, only `6%` HTTPS!), so the model acted like a 2016-vs-2026 detector.
- Inspecting each source side-by-side exposed the **consistent** real phishing signals: `hostname_length`, `num_subdomains`, `digit_ratio_host`, and `hostname_entropy`.
- On those clean features, **Logistic Regression beat Random Forest** (`0.9146` vs. `0.8927` F1; `0.9588` vs. `0.9529` ROC-AUC), while catching all 5 test phishing URLs (`99.8%–100.0%`).

---

## Current Results (Held-Out Domain-Grouped Test Set: 2,177 URLs)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** *(shipped)* | **0.9164** | **0.9420** | 0.8888 | **0.9146** | **0.9588** |
| Random Forest | 0.8893 | 0.8728 | **0.9134** | 0.8927 | 0.9529 |

### Known Limitation
Because the training safe list consists mostly of root domains, legitimate URLs with subdomains (e.g., `en.wikipedia.org`, `canvas.gatech.edu`) can fall into the **Suspicious** (`35%–65%`) zone. Next steps include adding modern benign subdomain URLs and a **DistilBERT** email/SMS text classifier endpoint (`POST /predict/email`).

---

## Architecture

```text
phishguard/
├── src/
│   ├── fetch_data.py        # Downloads OpenPhish, Phishing.Database, UNB, Tranco + bias check
│   ├── features.py          # 10 host-focused ML clues + plain-English explanations
│   └── train.py             # Domain-grouped split, compares LogReg vs. Random Forest
├── api/
│   └── main.py              # FastAPI: GET /, GET /health, POST /predict/url
├── web/
│   └── index.html           # XSS-safe single-page UI with risk bar & clue breakdown
├── models/
│   └── url_model.joblib     # Trained Logistic Regression pipeline (~2.2 KB)
├── tests/
│   ├── test_features.py     # Unit tests for URL parsing & red-flag detectors
│   └── test_api.py          # FastAPI TestClient integration tests
├── .github/workflows/ci.yml # Automated ruff lint + pytest on every push/PR
└── Dockerfile
```

---

## Quickstart

### Run locally
```bash
pip install -r requirements.txt
uvicorn api.main:app --reload
```
Open `http://127.0.0.1:8000` (interactive API docs at `http://127.0.0.1:8000/docs`).

### Retrain from scratch
```bash
python src/fetch_data.py
python src/train.py
```

### Run tests
```bash
pytest -v
```

### Run with Docker
```bash
docker build -t phishguard .
docker run -p 8000:8000 phishguard
```

---

## Roadmap
- Add modern legitimate subdomain URLs to reduce false positives on `en.*` / `canvas.*` / `docs.*`.
- Add `POST /predict/email` powered by a fine-tuned **DistilBERT** classifier (checkpointed on validation loss with calibrated probabilities).
- Deploy live (Render / Hugging Face Spaces) and add an optional Chrome extension calling `/predict/url`.
