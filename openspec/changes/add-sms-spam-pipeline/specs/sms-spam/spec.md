## ADDED Requirements

### Requirement: Training Pipeline
The system MUST train baseline SMS spam classifiers from the dataset.

#### Details
- Input dataset: `data/sms_spam_no_header.csv` with no header; column 0 = label, column 1 = text.
- Train/test split: stratified, `test_size=0.2`, `random_state=42`.
- Vectorization: TF-IDF with `ngram_range=(1,2)`; text is minimally normalized (trimmed) and lowercased by the vectorizer.
- Models: Logistic Regression, Multinomial Naive Bayes, Linear SVM (LinearSVC).
- Persisted artifacts:
  - Model pipelines saved to `outputs/model_<name>.joblib` where `<name>` is one of `logreg`, `mnb`, `linsvm`.
  - Metrics saved to `outputs/metrics_<name>.json` containing: accuracy, precision_macro, recall_macro, f1_macro, f1_weighted, support_per_class, labels (`["ham","spam"]`), and `confusion_matrix` (2x2 integer array).

#### Scenario: Successful training produces artifacts
- WHEN `python src/train.py` runs with the default dataset present
- THEN files exist: `outputs/model_logreg.joblib`, `outputs/model_mnb.joblib`, `outputs/model_linsvm.joblib`
- AND files exist: `outputs/metrics_logreg.json`, `outputs/metrics_mnb.json`, `outputs/metrics_linsvm.json`
- AND each metrics JSON includes a `confusion_matrix` field with a 2x2 array.

#### Scenario: Missing dataset produces clear error
- GIVEN `data/sms_spam_no_header.csv` is missing
- WHEN `python src/train.py` runs
- THEN the process exits with a non-zero status and prints a helpful message explaining the expected dataset path and format.

### Requirement: Evaluation Artifacts
The system MUST render confusion matrix images from metrics JSON files.

#### Details
- Input: `outputs/metrics_<name>.json` containing a `confusion_matrix` 2x2 array and `labels`.
- Output: `outputs/cm_<name>.png` visualizing the confusion matrix with class labels `ham` and `spam`.

#### Scenario: Confusion matrix image is generated
- GIVEN `outputs/metrics_logreg.json` exists and includes a 2x2 `confusion_matrix`
- WHEN `python src/eval.py` runs (default to all available metrics files)
- THEN it saves `outputs/cm_logreg.png` (and corresponding images for other models if present).

### Requirement: Streamlit Inference UI
The system MUST provide a Streamlit app for interactive inference.

#### Details
- App path: `app.py`; runnable with `streamlit run app.py`.
- Model selection: enumerates `outputs/model_*.joblib` and allows selecting one model.
- Prediction: user enters SMS text; app displays predicted label (ham/spam) and probability/score.
- Robustness: handles "no models found" by showing instructions to train first.

#### Scenario: Predict spam via UI
- GIVEN at least one trained model exists in `outputs/`
- WHEN the user selects a model and enters "Win cash now!"
- THEN the app displays a prediction of `spam` with a non-trivial confidence score.

