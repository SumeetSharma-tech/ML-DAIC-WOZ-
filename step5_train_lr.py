import os
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


def train_logistic_regression(dataset_path):

    dataset = pd.read_csv(dataset_path)

    X_text = dataset["Clean_Text"]

    y = dataset["PHQ8_Binary"]

    vectorizer = TfidfVectorizer(

        lowercase=False,

        max_features=10000,

        ngram_range=(1, 2),

        min_df=2,

        max_df=0.95,

        sublinear_tf=True

    )

    X = vectorizer.fit_transform(X_text)

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    print("=" * 60)
    print("Training Class Distribution")
    print("=" * 60)
    print(y_train.value_counts())

    print("\n")

    print("=" * 60)
    print("Testing Class Distribution")
    print("=" * 60)
    print(y_test.value_counts())

    model = LogisticRegression(

        max_iter=1000,

        random_state=42

    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    confusion = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    print("=" * 60)
    print("Accuracy")
    print("=" * 60)
    print(accuracy)

    print("\n")

    print("=" * 60)
    print("Precision")
    print("=" * 60)
    print(precision)

    print("\n")

    print("=" * 60)
    print("Recall")
    print("=" * 60)
    print(recall)

    print("\n")

    print("=" * 60)
    print("F1 Score")
    print("=" * 60)
    print(f1)

    print("\n")

    print("=" * 60)
    print("ROC AUC")
    print("=" * 60)
    print(roc_auc)

    print("\n")

    print("=" * 60)
    print("Confusion Matrix")
    print("=" * 60)
    print(confusion)

    print("\n")

    print("=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(report)

    os.makedirs("../models", exist_ok=True)

    os.makedirs("../results", exist_ok=True)

    joblib.dump(

        model,

        "../models/logistic_regression.pkl"

    )

    joblib.dump(

        vectorizer,

        "../models/tfidf_vectorizer.pkl"

    )

    prediction_dataframe = pd.DataFrame({

        "Actual": y_test.values,

        "Predicted": y_pred,

        "Probability": y_prob

    })

    prediction_dataframe.to_csv(

        "../results/lr_predictions.csv",

        index=False

    )

    metrics_dataframe = pd.DataFrame({

        "Metric": [

            "Accuracy",

            "Precision",

            "Recall",

            "F1 Score",

            "ROC AUC"

        ],

        "Value": [

            accuracy,

            precision,

            recall,

            f1,

            roc_auc

        ]

    })

    metrics_dataframe.to_csv(

        "../results/lr_metrics.csv",

        index=False

    )

    with open(

        "../results/classification_report.txt",

        "w"

    ) as file:

        file.write(report)

    print("\n")

    print("Model Saved Successfully!")

    print("Metrics Saved Successfully!")

    print("Predictions Saved Successfully!")

    print("Classification Report Saved Successfully!")


if __name__ == "__main__":

    train_logistic_regression(

        "../data/clean_text_dataset.csv"

    )