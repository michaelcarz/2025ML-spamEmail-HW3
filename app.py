import os
import re
import glob
import json
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from sklearn.metrics import (
        confusion_matrix,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
        precision_score,
        recall_score,
        f1_score,
        PrecisionRecallDisplay,
        auc,
    )
    from sklearn.model_selection import train_test_split
    import joblib
except Exception as e:
    raise RuntimeError("Required packages not installed. See README for setup.") from e


st.set_page_config(page_title="Spam Classifier", page_icon="📧", layout="wide")
st.title("Spam/Ham Classifier — Visualizations")
st.caption("Interactive dashboard for data distribution, token patterns, and model performance")

# ---------------------------
# Preprocessing Logic (from professor's script)
# ---------------------------

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\-\s]{7,}\d)\b")

@st.cache_data(show_spinner="Preprocessing dataset...")
def preprocess_dataframe(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """
    Applies the full preprocessing pipeline from the professor's script
    and returns a new DataFrame with all intermediate columns.
    """
    df_processed = df.copy()
    
    # Ensure the base text column is string type
    base_text = df_processed[text_col].astype(str)

    # --- Define preprocessing steps ---
    def step_lower(s: str) -> str:
        return str(s).lower()

    def step_mask_contacts(s: str) -> str:
        s2 = URL_RE.sub("<URL>", s)
        s2 = EMAIL_RE.sub("<EMAIL>", s2)
        s2 = PHONE_RE.sub("<PHONE>", s2)
        return s2

    def step_numbers(s: str) -> str:
        return re.sub(r"\d+", "<NUM>", s)

    def step_strip_punct(s: str) -> str:
        return re.sub(r"[^\w\s<>]", " ", s)

    def step_whitespace(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    # --- Apply steps and store intermediate results ---
    steps = {}
    steps["text_lower"] = base_text.apply(step_lower)
    steps["text_contacts_masked"] = steps["text_lower"].apply(step_mask_contacts)
    steps["text_numbers"] = steps["text_contacts_masked"].apply(step_numbers)
    steps["text_stripped"] = steps["text_numbers"].apply(step_strip_punct)
    steps["text_whitespace"] = steps["text_stripped"].apply(step_whitespace)
    
    # Final cleaned text column
    cleaned_col_name = "text_clean"
    df_processed[cleaned_col_name] = steps["text_whitespace"]

    # Add all intermediate steps as new columns to the DataFrame
    for name, series in steps.items():
        if name not in df_processed.columns:
            df_processed[name] = series
            
    return df_processed

# Normalization for live inference, matches preprocessing steps
def normalize_text_live(text: str) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    t = text.lower()
    t = URL_RE.sub("<URL>", t)
    t = EMAIL_RE.sub("<EMAIL>", t)
    t = PHONE_RE.sub("<PHONE>", t)
    t = re.sub(r"\d+", "<NUM>", t)
    t = re.sub(r"[^\w\s<>]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# ---------------------------
# Utilities
# ---------------------------

@st.cache_data(show_spinner="Loading CSV...")
def load_csv_any(path_or_buffer):
    """
    Tries to load a CSV with UTF-8 then cp950.
    Uses header=None if 'no_header' is in the filename.
    """
    # Heuristic to decide if there's a header
    header_arg = 0  # Default: assume header is on row 0
    if isinstance(path_or_buffer, str) and "no_header" in os.path.basename(path_or_buffer).lower():
        header_arg = None

    try:
        return pd.read_csv(path_or_buffer, header=header_arg)
    except Exception:
        try:
            return pd.read_csv(path_or_buffer, encoding="cp950", header=header_arg)
        except Exception as e:
            st.error(f"Failed to load CSV with both UTF-8 and cp950 encodings: {e}")
            return None

@st.cache_data(show_spinner=False)
def list_datasets() -> List[str]:
    """Lists available CSV files in common data directories."""
    paths: List[str] = []
    for root in ("data", "datasets", os.path.join("datasets", "processed")):
        if os.path.isdir(root):
            for name in os.listdir(root):
                p = os.path.join(root, name)
                if name.lower().endswith(".csv") and os.path.isfile(p):
                    paths.append(p)
    return sorted(list(set(paths)))


def infer_initial_cols(df: pd.DataFrame) -> Tuple[str, str]:
    """Infers the best initial label and text columns."""
    cols = [str(c) for c in df.columns]
    # Prefer specific columns for defaults, then fall back to position
    label_candidates = ["label", "target", "y", "class", "spam", "is_spam", "col_0"]
    text_candidates = ["text", "message", "sms", "content", "col_1"]
    
    label_col = next((c for c in label_candidates if c in cols), cols[0] if cols else None)
    text_col = next((c for c in text_candidates if c in cols), cols[1] if len(cols) > 1 else cols[0])
    
    return label_col, text_col

@st.cache_data
def get_top_tokens(series: pd.Series, topn: int) -> List[Tuple[str, int]]:
    """Calculates top N tokens from a text series."""
    counter: Counter = Counter()
    for text in series.astype(str):
        counter.update(text.split())
    return counter.most_common(topn)


# ---------------------------
# Artifact loading
# ---------------------------

@st.cache_resource(show_spinner="Loading models...")
def load_artifacts(models_dir: str):
    """
    Loads model artifacts. Handles two formats:
    1. Professor's format: Separate vectorizer and classifier files.
    2. Pipeline format: A single joblib file containing a scikit-learn Pipeline.
    """
    # --- Case 1: Try loading professor's separate files ---
    vec_path = os.path.join(models_dir, "spam_tfidf_vectorizer.joblib")
    clf_path = os.path.join(models_dir, "spam_logreg_model.joblib")
    
    if os.path.exists(vec_path) and os.path.exists(clf_path):
        st.sidebar.info("Loaded separate vectorizer & classifier.")
        vec = joblib.load(vec_path)
        clf = joblib.load(clf_path)
    else:
        # --- Case 2: Try loading a single pipeline file (more robustly) ---
        pipeline_paths = glob.glob(os.path.join(models_dir, "model_*.joblib"))
        if pipeline_paths:
            pipeline_path = pipeline_paths[0] # Load the first one found
            st.sidebar.info(f"Loaded pipeline: {os.path.basename(pipeline_path)}")
            try:
                pipeline = joblib.load(pipeline_path)
                vec = pipeline.steps[0][1]
                clf = pipeline.steps[1][1]
            except Exception as e:
                st.error(f"Failed to load or parse pipeline: {e}")
                return None, None, "spam", "ham"
        else:
            # --- Failure Case ---
            return None, None, "spam", "ham"

    # --- Load label metadata if it exists ---
    pos, neg = "spam", "ham"
    meta_path = os.path.join(models_dir, "spam_label_mapping.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
                pos = meta.get("positive", pos)
                neg = meta.get("negative", neg)
        except Exception:
            pass
            
    return vec, clf, pos, neg

def label_to_int(series: pd.Series, pos_label: str = "spam") -> np.ndarray:
    """Converts a label series to binary (0 or 1)."""
    s = series.astype(str).str.lower()
    return (s == pos_label.lower()).astype(int).values


# ---------------------------
# Main App Logic
# ---------------------------

# --- Sidebar: Dataset Selection ---
with st.sidebar:
    st.header("Inputs")
    datasets = list_datasets()
    # Try to find the professor's recommended clean dataset first, then the raw one
    default_ds_options = ["datasets/processed/sms_spam_clean.csv", "data/sms_spam_no_header.csv"]
    default_idx = 0
    for i, p in enumerate(default_ds_options):
        if p in datasets:
            default_idx = datasets.index(p)
            break
            
    ds_path = st.selectbox("Dataset CSV", datasets, index=default_idx)
    df_raw = load_csv_any(ds_path)

    if df_raw is None:
        st.error("Failed to load dataset. Please check the file path and format.")
        st.stop()

    # If the CSV has no header, assign positional names
    if all(isinstance(c, int) for c in df_raw.columns):
        df_raw.columns = [f"col_{i}" for i in range(len(df_raw.columns))]

    # --- Preprocess the DataFrame ---
    base_label_col, base_text_col = infer_initial_cols(df_raw)
    df_processed = preprocess_dataframe(df_raw, base_text_col)

    # --- Sidebar: Column and Model Selection ---
    label_col = st.selectbox("Label column", options=list(df_processed.columns), index=list(df_processed.columns).index(base_label_col))
    
    # Default to 'text_clean' if it exists, otherwise fall back
    text_col_default = "text_clean" if "text_clean" in df_processed.columns else base_text_col
    text_col = st.selectbox("Text column", options=list(df_processed.columns), index=list(df_processed.columns).index(text_col_default))

    if label_col == text_col:
        st.warning("Label and Text columns cannot be the same.")
        st.stop()

    models_dir = st.text_input("Models dir", value="models")
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    seed = st.number_input("Seed", 0, 10000, 42)
    threshold = st.slider("Decision threshold", 0.1, 0.9, 0.5, 0.01)

# --- Data Overview Section ---
st.subheader("Data Overview")
c1, c2 = st.columns(2)
with c1:
    st.write("Class distribution")
    counts = df_processed[label_col].value_counts().sort_index()
    st.bar_chart(counts)
with c2:
    st.write("Token replacements in cleaned text (approximate)")
    sample = df_processed[text_col].astype(str)
    repl = {
        "<URL>": sample.str.count(r"<URL>").sum(),
        "<EMAIL>": sample.str.count(r"<EMAIL>").sum(),
        "<PHONE>": sample.str.count(r"<PHONE>").sum(),
        "<NUM>": sample.str.count(r"<NUM>").sum(),
    }
    st.table(pd.DataFrame.from_dict(repl, orient="index", columns=["count"]))

# --- Top Tokens Section ---
st.subheader("Top Tokens by Class")
topn = st.slider("Top-N tokens", 10, 40, 20, 5)
col_a, col_b = st.columns(2)
unique_labels = df_processed[label_col].unique()
label1 = unique_labels[0] if len(unique_labels) > 0 else None
label2 = unique_labels[1] if len(unique_labels) > 1 else None

for label, col in [(label1, col_a), (label2, col_b)]:
    if label is None: continue
    with col:
        st.write(f"Class: {label}")
        top_tokens = get_top_tokens(df_processed.loc[df_processed[label_col] == label, text_col], topn)
        if top_tokens:
            toks, freqs = zip(*top_tokens)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(x=list(freqs), y=list(toks), ax=ax, palette="viridis")
            ax.set_xlabel("frequency"); ax.set_ylabel("token")
            st.pyplot(fig)
        else:
            st.info("No tokens found for this class.")

# --- Model Performance Section ---
st.subheader("Model Performance (on Test Set)")
vec, clf, pos_label, neg_label = load_artifacts(models_dir)

if vec is None or clf is None:
    st.info("Model artifacts not found in 'models/'. Train a model or check the 'Models dir' path to see performance metrics.")
else:
    X = df_processed[text_col].astype(str).fillna("")
    y = label_to_int(df_processed[label_col], pos_label=pos_label)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    
    X_test_vec = vec.transform(X_test)
    
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_test_vec)[:, 1]
    elif hasattr(clf, "decision_function"):
        st.info("Model does not have `predict_proba`. Using `decision_function` scores transformed by a sigmoid function to estimate probabilities.")
        scores = clf.decision_function(X_test_vec)
        proba = 1 / (1 + np.exp(-scores)) # Sigmoid function
    else:
        st.error("The loaded classifier does not support `predict_proba` or `decision_function`.")
        st.stop()
        
    pred = (proba >= threshold).astype(int)

    # --- Metrics & Confusion Matrix ---
    st.write("Metrics at current threshold")
    p_score = precision_score(y_test, pred, zero_division=0)
    r_score = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Precision", f"{p_score:.3f}")
    m2.metric("Recall", f"{r_score:.3f}")
    m3.metric("F1-Score", f"{f1:.3f}")

    cm = confusion_matrix(y_test, pred)
    cm_df = pd.DataFrame(cm, index=[f"True: {neg_label}", f"True: {pos_label}"], columns=[f"Pred: {neg_label}", f"Pred: {pos_label}"])
    st.write("Confusion Matrix")
    st.dataframe(cm_df)

    # --- ROC and PR Curves ---
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    prec, rec, thresholds_pr = precision_recall_curve(y_test, proba)
    
    fig_curves, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 4))
    ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_roc.set_title("ROC Curve")
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend()
    
    PrecisionRecallDisplay(precision=prec, recall=rec).plot(ax=ax_pr)
    ax_pr.set_title("Precision-Recall Curve")
    st.pyplot(fig_curves)

    # --- Threshold Sweep Plot ---
    st.write("Threshold Sweep")
    # Calculate F1 score for each threshold, avoiding division by zero
    f1_scores = [2 * p * r / (p + r) if (p + r) > 0 else 0 for p, r in zip(prec, rec)]
    
    fig_thresh, ax_thresh = plt.subplots(figsize=(8, 4))
    ax_thresh.plot(thresholds_pr, prec[:-1], label="Precision", drawstyle="steps-post")
    ax_thresh.plot(thresholds_pr, rec[:-1], label="Recall", drawstyle="steps-post")
    ax_thresh.plot(thresholds_pr, f1_scores[:-1], label="F1-Score", drawstyle="steps-post", linewidth=2)
    ax_thresh.axvline(threshold, color="red", linestyle="--", label=f"Current: {threshold:.2f}")
    ax_thresh.set_xlabel("Decision Threshold")
    ax_thresh.set_ylabel("Score")
    ax_thresh.set_title("Precision, Recall, and F1-Score vs. Threshold")
    ax_thresh.legend()
    ax_thresh.grid(True, axis='x', linestyle='--', alpha=0.6)
    st.pyplot(fig_thresh)


    # --- Live Inference Section ---
    st.subheader("Live Inference")
    ex_spam = "Free entry in 2 a wkly comp to win cash now! Call +44 906-170-1461 to claim prize"
    ex_ham = "Ok, I'll see you at 7 pm for dinner. Thanks!"
    c_ex1, c_ex2 = st.columns(2)
    if c_ex1.button("Use spam example"): st.session_state["input_text"] = ex_spam
    if c_ex2.button("Use ham example"): st.session_state["input_text"] = ex_ham

    user_text = st.text_area("Enter a message to classify", key="input_text", value=st.session_state.get("input_text", ""))

    if st.button("Predict"):
        if user_text.strip():
            cleaned_text = normalize_text_live(user_text)
            with st.expander("Show normalized text", expanded=False):
                st.code(cleaned_text)
            
            X_single_vec = vec.transform([cleaned_text])
            
            if hasattr(clf, "predict_proba"):
                prob_single = float(clf.predict_proba(X_single_vec)[:, 1][0])
            elif hasattr(clf, "decision_function"):
                score_single = clf.decision_function(X_single_vec)[0]
                prob_single = float(1 / (1 + np.exp(-score_single))) # Sigmoid
            else:
                st.error("The loaded classifier does not support probability prediction.")
                st.stop()

            pred_label_single = pos_label if prob_single >= threshold else neg_label
            
            st.success(f"Prediction: **{pred_label_single}** | Spam Probability: **{prob_single:.4f}** (Threshold: {threshold:.2f})")

            # Probability bar
            fig_bar, ax_bar = plt.subplots(figsize=(6, 0.6))
            color = "#d62728" if pred_label_single == pos_label else "#1f77b4"
            ax_bar.barh([0], [prob_single], color=color)
            ax_bar.axvline(threshold, color="black", linestyle="--", linewidth=1)
            ax_bar.set_xlim(0, 1)
            ax_bar.set_yticks([])
            ax_bar.set_xlabel("Spam Probability")
            ax_bar.text(min(prob_single + 0.02, 0.98), 0, f"{prob_single:.2f}", va="center", ha="left")
            st.pyplot(fig_bar)
        else:
            st.info("Please enter a message to classify.")
