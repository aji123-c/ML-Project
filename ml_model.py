
import csv
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


DATASET_PATH = Path(__file__).resolve().with_name("campus_complaints.csv")



@lru_cache(maxsize=1)
def _load_model_bundle():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(
        encoding="utf-8-sig",
        newline=""
    ) as dataset_file:
        reader = csv.DictReader(dataset_file)

        required_columns = {
            "Complaint_Description",
            "Category"
        }

        if not required_columns.issubset(reader.fieldnames or ()):
            raise ValueError(
                "Training dataset must contain "
                "Complaint_Description and Category columns."
            )

        rows = [
            (
                row["Complaint_Description"].strip(),
                row["Category"].strip()
            )
            for row in reader
            if row["Complaint_Description"]
            and row["Category"]
            and row["Complaint_Description"].strip()
            and row["Category"].strip()
        ]

    if not rows:
        raise ValueError(
            "Training dataset contains no usable complaints."
        )

    complaints, categories = zip(*rows)

    labels = sorted(set(categories))

    class_counts = {
        label: categories.count(label)
        for label in labels
    }

    model = make_pipeline(
        TfidfVectorizer(),
        MultinomialNB()
    )

    model.fit(complaints, categories)

    report = {
        "dataset_size": len(rows),
        "class_counts": class_counts,
        "classes": labels,
        "evaluation_available": False,
        "folds": 0,
        "selected_model": "TF-IDF + Naive Bayes",
        "baseline_metrics": None,
        "candidate_metrics": None,
        "selected_metrics": None,
    }

    return model, report


def predict_category(new_complaint):
    if not isinstance(new_complaint, str) or not new_complaint.strip():
        raise ValueError(
            "Complaint description cannot be empty."
        )

    model, _ = _load_model_bundle()

    return model.predict([new_complaint.strip()])[0]


def get_model_report():
    _, report = _load_model_bundle()
    return report
