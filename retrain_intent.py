#!/usr/bin/env python3
# retrain_intent.py

"""
Robust retrain script for intent classification.

Features:
- CLI options for model path, min examples, seed, oversample, hyperparam search
- Arabic-aware preprocessing hook
- Stratified train/test split with safety checks
- Optional RandomizedSearchCV for hyperparameter tuning
- Save model atomically with compression + metadata + reports + confusion matrix
- Optional incremental training mode (HashingVectorizer + SGDClassifier)

Requirements:
    pip install scikit-learn joblib matplotlib numpy
Optional (for oversampling):
    pip install imbalanced-learn
"""

import argparse
import json
import logging
import os
from pathlib import Path
import datetime
from collections import Counter, defaultdict

import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib

# Try to import optional imblearn
try:
    from imblearn.over_sampling import RandomOverSampler
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

from utils import LOG_FILE

# Defaults
DEFAULT_MANUAL = "data/manual_labels.jsonl"
DEFAULT_OUT = "intent_model.joblib"
DEFAULT_MIN_EXAMPLES = 200
DEFAULT_SEED = 42
REPORT_DIR = Path("retrain_reports")
REPORT_DIR.mkdir(exist_ok=True)


# ---------- Text normalization (Arabic-friendly) ----------
import re
import unicodedata

ARABIC_DIACRITICS_RE = re.compile(r'[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED]')

def normalize_arabic_text(text: str) -> str:
    """
    Lightweight Arabic normalization:
    - Normalize Alef variants to 'ا'
    - Normalize ya/teh variants
    - Remove tatweel and diacritics
    - Convert Arabic-Indic digits to Latin
    - NFKC normalization
    """
    if not isinstance(text, str):
        return ""
    s = text.strip()
    s = unicodedata.normalize("NFKC", s)
    s = ARABIC_DIACRITICS_RE.sub("", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = s.replace("ى", "ي").replace("ئ", "ي").replace("ؤ", "و")
    s = s.replace("ـ", "")
    # digits
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    # collapse whitespace
    s = re.sub(r'\s+', ' ', s)
    return s.lower()


# ---------- Data loading ----------
def load_examples(log_file: str, manual_file: str, logger=None):
    texts = []
    labels = []
    bad_lines = []

    def process_line(line, src):
        try:
            obj = json.loads(line)
        except Exception as e:
            bad_lines.append({"src": src, "line": line.strip()[:200], "error": str(e)})
            return
        # prefer manual labels' 'text' key, fallback to user_text
        txt = obj.get("text") or obj.get("user_text") or obj.get("utterance") or ""
        intent = obj.get("intent") or obj.get("label")
        if not txt or not intent:
            # skip but log
            bad_lines.append({"src": src, "line": line.strip()[:200], "error": "missing text/intent"})
            return
        texts.append(normalize_arabic_text(txt))
        labels.append(intent)

    if Path(log_file).exists():
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                process_line(line, log_file)

    if Path(manual_file).exists():
        with open(manual_file, "r", encoding="utf-8") as f:
            for line in f:
                process_line(line, manual_file)

    if logger and bad_lines:
        logger.warning(f"Skipped {len(bad_lines)} invalid lines while loading examples. See report file for details.")

    return texts, labels, bad_lines


# ---------- Utilities ----------
def ensure_min_examples(texts, labels, min_examples, logger=None):
    n = len(texts)
    if n < min_examples:
        if logger:
            logger.warning(f"Only {n} total examples found; MIN_EXAMPLES={min_examples}. Consider collecting more labeled examples.")
        return False
    return True

def safe_str(x):
    try:
        return str(x)
    except Exception:
        return ""

# ---------- Main training routine ----------
def train_and_save(
    log_file: str,
    manual_file: str,
    model_out: str,
    min_examples: int,
    seed: int,
    oversample: bool,
    do_search: bool,
    search_iter: int,
    incremental: bool,
    cv_folds: int,
    logger=None
):
    texts, labels, bad_lines = load_examples(log_file, manual_file, logger=logger)

    # Save raw load report
    meta_report = {
        "loaded_at": datetime.datetime.utcnow().isoformat(),
        "n_examples": len(texts),
        "min_examples": min_examples,
        "bad_lines_count": len(bad_lines)
    }
    report_base = REPORT_DIR / f"retrain_report_{datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    (REPORT_DIR / "bad_lines.json").write_text(json.dumps(bad_lines, ensure_ascii=False, indent=2), encoding="utf-8")

    if not ensure_min_examples(texts, labels, min_examples, logger=logger):
        print(f"Insufficient examples ({len(texts)}). Required: {min_examples}. Exiting.")
        return

    # class distribution
    cls_counts = Counter(labels)
    meta_report["class_counts"] = cls_counts
    if logger:
        logger.info(f"Class distribution: {cls_counts}")

    # Handle extremely rare classes
    rare_threshold = 2
    rare = [c for c, cnt in cls_counts.items() if cnt < rare_threshold]
    if rare:
        # Option: drop rare classes or merge — here we log and drop
        if logger:
            logger.warning(f"Dropping {len(rare)} classes with <{rare_threshold} examples: {rare}")
        keep_mask = [lbl not in rare for lbl in labels]
        texts = [t for keep, t in zip(keep_mask, texts) if keep]
        labels = [l for keep, l in zip(keep_mask, labels) if keep]
        cls_counts = Counter(labels)
        meta_report["class_counts_after_drop"] = cls_counts

    # train/test split with stratify (safe check)
    unique_labels = set(labels)
    min_labels_for_stratify = len({l for l in labels if labels.count(l) >= 2})
    if min_labels_for_stratify < 2:
        # fallback: simple split without stratify
        if logger:
            logger.warning("Not enough class counts for stratified split; using random split without stratify.")
        X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.15, random_state=seed)
    else:
        X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.15, random_state=seed, stratify=labels)

    meta_report["n_train"] = len(X_train)
    meta_report["n_test"] = len(X_test)

    # Optional oversampling on training set
    if oversample:
        if not IMBLEARN_AVAILABLE:
            if logger:
                logger.warning("imblearn not available; skipping oversampling.")
        else:
            ros = RandomOverSampler(random_state=seed)
            X_train_np = np.array(X_train)
            y_train_np = np.array(y_train)
            X_train_res, y_train_res = ros.fit_resample(X_train_np.reshape(-1,1), y_train_np)
            X_train = list(X_train_res.reshape(-1))
            y_train = list(y_train_res)
            meta_report["n_train_after_oversample"] = len(X_train)
            if logger:
                logger.info("Applied RandomOverSampler to training set.")

    # ---------- Choose model pipeline ----------
    if incremental:
        # incremental training: HashingVectorizer + SGDClassifier
        vect = HashingVectorizer(n_features=2**18, alternate_sign=False, norm='l2')
        clf = SGDClassifier(random_state=seed, max_iter=1000, tol=1e-3)
        pipeline = make_pipeline(vect, clf)
        if logger:
            logger.info("Selected incremental pipeline: HashingVectorizer + SGDClassifier")
        # partial fit loop (simple)
        classes = np.unique(labels)
        # vectorize in batches
        batch_size = 1000
        from sklearn.utils import shuffle
        X_shuf, y_shuf = shuffle(X_train, y_train, random_state=seed)
        for i in range(0, len(X_shuf), batch_size):
            xb = X_shuf[i:i+batch_size]
            yb = y_shuf[i:i+batch_size]
            # HashingVectorizer works with raw text
            Xb = xb
            # partial_fit accepts array-like features; use pipeline.named_steps['sgdclassifier'].partial_fit after transform
            Xb_trans = pipeline.named_steps['hashingvectorizer'].transform(Xb)
            if i == 0:
                pipeline.named_steps['sgdclassifier'].partial_fit(Xb_trans, yb, classes=classes)
            else:
                pipeline.named_steps['sgdclassifier'].partial_fit(Xb_trans, yb)
        # evaluate
        X_test_trans = pipeline.named_steps['hashingvectorizer'].transform(X_test)
        y_pred = pipeline.named_steps['sgdclassifier'].predict(X_test_trans)
    else:
        # Classic pipeline: TfidfVectorizer + LogisticRegression
        # Use our normalization as preprocessor via lambda or pass analyzer/tokenizer;
        # TfidfVectorizer has a 'preprocessor' argument that accepts a callable
        vect = TfidfVectorizer(ngram_range=(1,2), max_features=20000, preprocessor=normalize_arabic_text)
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=seed)
        pipeline = make_pipeline(vect, clf)
        if logger:
            logger.info("Selected pipeline: TfidfVectorizer + LogisticRegression")

        # Hyperparameter search (optional)
        if do_search:
            # Define parameter space
            param_dist = {
                'tfidfvectorizer__max_features': [10000, 20000, None],
                'tfidfvectorizer__ngram_range': [(1,1),(1,2)],
                'logisticregression__C': [0.01, 0.1, 1, 10],
            }
            rs = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=search_iter,
                                    cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
                                    scoring='f1_macro', random_state=seed, n_jobs=-1, verbose=1)
            rs.fit(X_train, y_train)
            pipeline = rs.best_estimator_
            best_params = getattr(rs, "best_params_", None)
            meta_report["search_best_params"] = {safe_str(k): safe_str(v) for k,v in (best_params or {}).items()}
            if logger:
                logger.info(f"RandomizedSearchCV best params: {best_params}")
        else:
            pipeline.fit(X_train, y_train)

        # evaluate
        y_pred = pipeline.predict(X_test)

    # ---------- Metrics and reports ----------
    report_text = classification_report(y_test, y_pred, digits=4, output_dict=False)
    report_dict = classification_report(y_test, y_pred, digits=4, output_dict=True)

    # Print and save classification report
    print("=== Classification report ===")
    print(report_text)
    (REPORT_DIR / "classification_report.txt").write_text(report_text, encoding="utf-8")
    (REPORT_DIR / "classification_report.json").write_text(json.dumps(report_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    # Confusion matrix
    labels_order = sorted(list(set(y_test) | set(y_pred)))
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_order)
    fig, ax = plt.subplots(figsize=(8,8))
    disp.plot(ax=ax, xticks_rotation='vertical', cmap='Blues')
    fig.tight_layout()
    cm_path = REPORT_DIR / "confusion_matrix.png"
    fig.savefig(cm_path)
    plt.close(fig)
    meta_report["report_paths"] = {
        "classification_text": str((REPORT_DIR / "classification_report.txt").resolve()),
        "classification_json": str((REPORT_DIR / "classification_report.json").resolve()),
        "confusion_matrix": str(cm_path.resolve())
    }

    # Save pipeline model atomically with metadata
    timestamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    model_tmp = model_out + f".{timestamp}.tmp"
    model_final = model_out  # overwrite default path; consider versioning
    # metadata
    meta_report.update({
        "model_out": str(Path(model_final).resolve()),
        "trained_at": timestamp,
        "seed": seed,
        "pipeline_steps": [type(s).__name__ for s in (pipeline.steps if hasattr(pipeline, "steps") else [])],
        "labels": sorted(list(set(labels))),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "do_search": bool(do_search)
    })
    meta_path = REPORT_DIR / f"model_metadata_{timestamp}.json"
    meta_path.write_text(json.dumps(meta_report, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        joblib.dump(pipeline, model_tmp, compress=3)
        os.replace(model_tmp, model_final)
        if logger:
            logger.info(f"Saved model to {model_final}")
    except Exception as e:
        if logger:
            logger.exception(f"Failed to save model: {e}")
        raise

    # Save metadata adjacent to model
    meta_file_for_model = Path(model_final).with_suffix(".metadata.json")
    meta_file_for_model.write_text(json.dumps(meta_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save predictions CSV
    import csv
    preds_csv = REPORT_DIR / f"predictions_{timestamp}.csv"
    with preds_csv.open("w", encoding="utf-8", newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(["text", "true_label", "predicted_label"])
        for t, yt, yp in zip(X_test, y_test, y_pred):
            writer.writerow([t, yt, yp])
    meta_report["predictions_csv"] = str(preds_csv.resolve())

    print(f"Saved evaluation artifacts to {REPORT_DIR}. Model saved to {model_final}. Metadata saved.")

    return meta_report


# ---------- CLI ----------
def main_cli():
    parser = argparse.ArgumentParser(description="Retrain intent classifier from JSONL logs and manual labels.")
    parser.add_argument("--log-file", default=LOG_FILE, help="Conversations logfile (JSONL).")
    parser.add_argument("--manual-file", default=DEFAULT_MANUAL, help="Manual labels JSONL.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output model path.")
    parser.add_argument("--min-examples", type=int, default=DEFAULT_MIN_EXAMPLES, help="Minimum examples to proceed.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--oversample", action="store_true", help="Apply RandomOverSampler to training set (requires imbalanced-learn).")
    parser.add_argument("--search", action="store_true", help="Run randomized hyperparameter search.")
    parser.add_argument("--search-iter", type=int, default=10, help="Iterations for randomized search.")
    parser.add_argument("--incremental", action="store_true", help="Use incremental training (HashingVectorizer + SGDClassifier).")
    parser.add_argument("--cv", type=int, default=5, help="Number of CV folds for search.")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    # setup logging
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger("retrain")

    logger.info("Starting retrain_intent.py")
    meta = train_and_save(
        log_file=args.log_file,
        manual_file=args.manual_file,
        model_out=args.out,
        min_examples=args.min_examples,
        seed=args.seed,
        oversample=args.oversample,
        do_search=args.search,
        search_iter=args.search_iter,
        incremental=args.incremental,
        cv_folds=args.cv,
        logger=logger
    )
    logger.info("Retrain finished.")
    if meta:
        logger.info(f"Report saved: {meta.get('report_paths', {})}")

if __name__ == "__main__":
    main_cli()
