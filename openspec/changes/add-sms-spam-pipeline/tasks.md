## 1. Implementation
- [ ] 1.1 Create `src/train.py`
  - [ ] Read `data/sms_spam_no_header.csv` (no header; col0=label, col1=text)
  - [ ] Split train/test (stratified, test_size=0.2, random_state=42)
  - [ ] Vectorize with TF-IDF (ngram_range=(1,2))
  - [ ] Train models: Logistic Regression, Multinomial Naive Bayes, Linear SVM
  - [ ] Save pipelines to `outputs/model_<name>.joblib`
  - [ ] Compute metrics (accuracy, precision, recall, f1 macro/weighted)
  - [ ] Compute confusion_matrix counts and include in metrics JSON
  - [ ] Save `outputs/metrics_<name>.json`

- [ ] 1.2 Create `src/eval.py`
  - [ ] Load `outputs/metrics_<name>.json`
  - [ ] Draw confusion matrix heatmap with labels [ham, spam]
  - [ ] Save `outputs/cm_<name>.png`

- [ ] 1.3 Create `app.py` (Streamlit)
  - [ ] Enumerate available `outputs/model_*.joblib`
  - [ ] Select a model and load pipeline
  - [ ] Input textbox; predict ham/spam; show probability/score
  - [ ] Optional: display metrics summary and confusion matrix image if present

## 2. Quality
- [ ] 2.1 Set fixed seeds for reproducibility
- [ ] 2.2 Basic unit tests or smoke checks for preprocessing
- [ ] 2.3 Handle missing files and provide helpful errors

## 3. Docs & Ops
- [ ] 3.1 Update `README.md` with setup (venv `iot`), run instructions
- [ ] 3.2 Note NLTK stopwords download instructions (if used)
- [ ] 3.3 Ensure `.gitignore` excludes `outputs/` artifacts and caches

## 4. OpenSpec
- [ ] 4.1 Validate change with `openspec validate add-sms-spam-pipeline --strict`
