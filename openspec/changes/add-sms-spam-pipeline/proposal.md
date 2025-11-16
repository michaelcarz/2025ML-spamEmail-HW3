## Why
NCHU IoT HW3 requires an SMS spam classifier with a reproducible training/evaluation pipeline and a simple UI for inference. We need a minimal, dependable implementation using scikit-learn, TF-IDF, and Streamlit, aligned with the project conventions in `openspec/project.md`.

## What Changes
- Add `src/train.py` to train baseline models (Logistic Regression, Multinomial Naive Bayes, Linear SVM) using TF-IDF (n-grams (1,2)), reading `data/sms_spam_no_header.csv` (no header; col0=label, col1=text).
- Persist each trained model as a scikit-learn `Pipeline` to `outputs/model_<name>.joblib` and write metrics to `outputs/metrics_<name>.json` (includes accuracy, precision, recall, f1, support, and confusion_matrix counts).
- Add `src/eval.py` to read `metrics_*.json` and render `outputs/cm_<name>.png` confusion matrices.
- Add `app.py` Streamlit UI to select a trained model and predict ham/spam for user-entered text.

## Impact
- Establishes a standard pipeline for classification tasks, ensuring outputs and artifacts follow conventions (`data/`, `outputs/`).
- Enables quick, explainable baselines for the HW with saved metrics and visualizations.
- Streamlit demo provides a simple way to validate model behavior interactively.

## Out of Scope
- Deep learning models or embeddings.
- Hyperparameter search beyond sensible defaults.
- Dataset augmentation or external data sources.

## Risks / Trade-offs
- NLTK resource availability (stopwords) may require a one-time download or a fallback path.
- Class imbalance may bias accuracy; we mitigate with precision/recall/F1 reporting.

## Rollout / Validation
- Run `python src/train.py` to produce models and metrics.
- Run `python src/eval.py` to generate confusion matrix images from metrics JSON.
- Run `streamlit run app.py` to validate predictions interactively.
