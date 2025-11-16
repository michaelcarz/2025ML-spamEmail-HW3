# SMS Spam Classification (NCHU IoT HW3)

Baseline SMS spam classifier with TF-IDF (n-grams (1,2)) and scikit-learn models, plus a Streamlit demo. Managed with OpenSpec for change proposals.

## Quickstart

### 1) Setup Python Env (venv `iot`)

```bash
python -m venv iot
./iot/Scripts/activate    # Windows PowerShell
# source iot/bin/activate # macOS/Linux

pip install --upgrade pip
pip install scikit-learn streamlit matplotlib seaborn joblib
# Optional: NLTK if you plan to use its resources
# pip install nltk
```

### 2) Data

- Place dataset at `data/sms_spam_no_header.csv` (no header; col0=label, col1=text). It is already present in this repo.

### 3) Train Models

```bash
python src/train.py
# Options:
#   --data data/sms_spam_no_header.csv
#   --outputs outputs
#   --models logreg mnb linsvm
```

Artifacts created:
- Models: `outputs/model_<name>.joblib`
- Metrics: `outputs/metrics_<name>.json`

### 4) Evaluate (Confusion Matrices)

```bash
python src/eval.py
# Reads outputs/metrics_*.json and writes outputs/cm_<name>.png
```

### 5) Run Streamlit App

```bash
streamlit run app.py
```

Select a model and enter text to classify as ham/spam. Shows probability (if available) or decision score.

## Conventions
- Source code: `src/`
- Data: `data/`
- Artifacts: `outputs/`
- Vectorization: TF-IDF (1,2)
- Models: Logistic Regression, Multinomial NB, Linear SVM

## Notes
- Reproducibility: fixed random seeds where applicable.
- Privacy: do not commit raw SMS beyond the provided dataset and avoid logging full messages.
- If seaborn is not installed, evaluation uses matplotlib fallback.

