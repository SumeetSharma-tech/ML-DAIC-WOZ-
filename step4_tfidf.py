import joblib
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_features(dataset_path):

    dataset = pd.read_csv(dataset_path)

    vectorizer = TfidfVectorizer(

        lowercase=False,

        max_features=10000,

        ngram_range=(1,2),

        min_df=2,

        max_df=0.95,

        sublinear_tf=True

    )

    X = vectorizer.fit_transform(dataset["Clean_Text"])

    y = dataset["PHQ8_Binary"]

    feature_names = vectorizer.get_feature_names_out()

    feature_dataframe = pd.DataFrame(
        X.toarray(),
        columns=feature_names
        )

    print("\n")
    print("="*60)
    print("First 10 TF-IDF Features")
    print("="*60)

    print(feature_dataframe.iloc[:5, :10])

    print("="*60)
    print("TF-IDF Matrix Shape")
    print("="*60)
    print(X.shape)

    print("\n")

    print("="*60)
    print("Vocabulary Size")
    print("="*60)
    print(len(vectorizer.vocabulary_))

    print("\n")

    print("="*60)
    print("First 30 Features")
    print("="*60)

    feature_names = vectorizer.get_feature_names_out()

    print(feature_names[:30])

    joblib.dump(
        vectorizer,
        "../models/tfidf_vectorizer.pkl"
    )

    print("\nVectorizer Saved Successfully!")

    return X, y, vectorizer


if __name__ == "__main__":

    X, y, vectorizer = create_tfidf_features(
        "../data/clean_text_dataset.csv"
    )