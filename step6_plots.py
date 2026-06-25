import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


dataset = pd.read_csv("../data/clean_text_dataset.csv")

X_text = dataset["Clean_Text"]

y = dataset["PHQ8_Binary"]

vectorizer = TfidfVectorizer(

    lowercase=False,

    max_features=10000,

    ngram_range=(1,2),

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

model = joblib.load("../models/logistic_regression.pkl")

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

os.makedirs("../results",exist_ok=True)

############################################################
# Confusion Matrix
############################################################

cm = confusion_matrix(y_test,y_pred)

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["Non-Depressed","Depressed"]

)

disp.plot()

plt.title("Confusion Matrix")

plt.savefig("../results/confusion_matrix.png",dpi=300)

plt.close()

############################################################
# ROC Curve
############################################################

fpr,tpr,_ = roc_curve(y_test,y_prob)

roc_auc = auc(fpr,tpr)

plt.figure(figsize=(6,6))

plt.plot(

    fpr,

    tpr,

    label=f"AUC = {roc_auc:.3f}"

)

plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.savefig("../results/roc_curve.png",dpi=300)

plt.close()

print("Plots Saved Successfully!")