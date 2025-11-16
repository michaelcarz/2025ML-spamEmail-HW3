# Project Context

## Purpose
- SMS spam classification for NCHU IoT HW3.
- Build a reproducible pipeline for data loading, preprocessing, feature extraction, model training/evaluation, and a Streamlit demo for interactive exploration and inference.

## Tech Stack
- Python 3.x (venv name: `iot`)
- scikit-learn (modeling, metrics, pipelines)
- NLTK (tokenization/stopwords; optional stemming/lemmatization)
- Streamlit (demo UI)
- matplotlib / seaborn (charts and EDA)

## Project Conventions

### Code Style
- Pythonic style with type hints where practical.
- Black-compatible formatting (4-space indent), flake8/ruff-friendly naming.
- One responsibility per module; functions small and testable.
- File names: snake_case; modules under `src/`.

### Architecture Patterns
- Simplicity first: single script per concern; factor common utilities under `src/`.
- Data and artifacts kept out of source tree roots:
  - Source code: `src/`
  - Dataset(s): `data/`
  - Outputs (models, metrics, charts): `outputs/`
- Follow OpenSpec three-stage workflow for non-trivial changes (proposal → implement → archive).

### Vectorization & Models
- Text features: TF-IDF with n-grams (1,2). Consider min_df to reduce noise.
- Baseline models: Logistic Regression, Multinomial Naive Bayes, Linear SVM (LinearSVC).
- Track metrics: accuracy, precision/recall/F1 (macro/weighted), confusion matrix. Save under `outputs/`.

### Testing Strategy
- Prefer `pytest` or Python `unittest` for unit tests on preprocessing, vectorization, and model interfaces.
- Add quick-smoke checks for data loading and TF-IDF vocabulary size.
- Determinism: set `random_state` where applicable.

### Git Workflow
- Trunk-based with short-lived branches.
- Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`.
- Reference OpenSpec change IDs in commit bodies when relevant (e.g., `Refs: add-streamlit-app`).

## Domain Context
- Task: binary classification of SMS texts into spam vs. ham for NCHU IoT HW3.
- Dataset: `data/sms_spam_no_header.csv` (no header). Ensure correct encoding (UTF-8), trim whitespace, normalize case/punctuation as needed.
- If class imbalance exists, consider class weights or threshold tuning in reports.

## Important Constraints
- Privacy: do not commit raw SMS samples beyond the provided dataset; avoid logging full messages in outputs.
- Reproducibility: document exact preprocessing steps and random seeds; persist vectorizer and model artifacts.
- Efficiency: keep dependencies minimal; run locally without network access.
- Environment: use Python venv named `iot`.

## Deliverables
- OpenSpec workflow files (proposals/specs as needed).
- Working Streamlit demo: `app.py` at repo root or under `src/` with an entry point.
- README with setup (venv `iot`) and usage instructions.
- Saved metrics, confusion matrices, and charts under `outputs/`.
- Persisted models/vectorizers (e.g., `.joblib`) in `outputs/`.

## External Dependencies
- Python packages: scikit-learn, NLTK, Streamlit, matplotlib, seaborn (pin versions in `requirements.txt` or `pyproject.toml`).
- No external runtime APIs required.
