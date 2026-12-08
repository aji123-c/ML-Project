import csv
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


DATASET_PATH = Path(__file__).resolve().with_name("campus_complaints.csv")


@lru_cache(maxsize=1)
def _load_model_bundle():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        required_columns = {"Complaint_Description", "Category"}
        if not required_columns.issubset(reader.fieldnames or ()):
            raise ValueError(
                "Training dataset must contain Complaint_Description and Category columns."
            )
        rows = [
            (row["Complaint_Description"].strip(), row["Category"].strip())
            for row in reader
            if row["Complaint_Description"]
            and row["Category"]
            and row["Complaint_Description"].strip()
            and row["Category"].strip()
        ]

    if not rows:
        raise ValueError("Training dataset contains no usable complaints.")

    complaints, categories = zip(*rows)
    labels = sorted(set(categories))
    class_counts = {
        label: categories.count(label)
        for label in labels
    }
    baseline = make_pipeline(TfidfVectorizer(), MultinomialNB())
    candidate = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )

    def evaluate(estimator, folds):
        predictions = cross_val_predict(estimator, complaints, categories, cv=folds)
        precision, recall, f1, support = precision_recall_fscore_support(
            categories,
            predictions,
            labels=labels,
            zero_division=0,
        )
        return {
            "accuracy": float(accuracy_score(categories, predictions)),
            "macro_f1": float(f1_score(
                categories,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )),
            "per_class": [
                {
                    "category": label,
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                    "support": int(support[index]),
                }
                for index, label in enumerate(labels)
            ],
            "confusion_matrix": confusion_matrix(
                categories,
                predictions,
                labels=labels,
            ).tolist(),
        }

    evaluation_available = len(labels) >= 2 and min(class_counts.values()) >= 2
    baseline_metrics = None
    candidate_metrics = None
    selected_name = "TF-IDF + Naive Bayes"
    selected_model = baseline

    if evaluation_available:
        folds = StratifiedKFold(
            n_splits=min(5, min(class_counts.values())),
            shuffle=True,
            random_state=42,
        )
        baseline_metrics = evaluate(baseline, folds)
        candidate_metrics = evaluate(candidate, folds)
        if candidate_metrics["macro_f1"] > baseline_metrics["macro_f1"]:
            selected_name = "TF-IDF word n-grams + Logistic Regression"
            selected_model = candidate

    selected_model.fit(complaints, categories)
    report = {
        "dataset_size": len(rows),
        "class_counts": class_counts,
        "classes": labels,
        "evaluation_available": evaluation_available,
        "folds": min(5, min(class_counts.values())) if evaluation_available else 0,
        "selected_model": selected_name,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "selected_metrics": (
            candidate_metrics
            if selected_model is candidate
            else baseline_metrics
        ),
    }
    return selected_model, report


def predict_category(new_complaint):
    if not isinstance(new_complaint, str) or not new_complaint.strip():
        raise ValueError("Complaint description cannot be empty.")

    model, _ = _load_model_bundle()
    return model.predict([new_complaint.strip()])[0]


def get_model_report():
    _, report = _load_model_bundle()
    return report

