import pandas as pd


def load_labels(file_path):
    """
    Load the DAIC-WOZ labels file.
    """

    labels = pd.read_csv(file_path)

    print("=" * 60)
    print("Dataset Shape")
    print("=" * 60)
    print(labels.shape)

    print("\n")

    print("=" * 60)
    print("Column Names")
    print("=" * 60)
    print(labels.columns.tolist())

    print("\n")

    print("=" * 60)
    print("First Five Rows")
    print("=" * 60)
    print(labels.head())

    print("\n")

    labels = labels[
        [
            "Participant_ID",
            "PHQ8_Binary",
            "PHQ8_Score",
            "Gender"
        ]
    ]

    print("=" * 60)
    print("Selected Columns")
    print("=" * 60)
    print(labels.head())

    print("\n")

    print("=" * 60)
    print("Missing Values")
    print("=" * 60)
    print(labels.isnull().sum())

    print("\n")

    print("=" * 60)
    print("Class Distribution")
    print("=" * 60)
    print(labels["PHQ8_Binary"].value_counts())

    print("\n")

    print("=" * 60)
    print("Gender Distribution")
    print("=" * 60)
    print(labels["Gender"].value_counts())

    print("\n")

    print("=" * 60)
    print("PHQ8 Score Statistics")
    print("=" * 60)
    print(labels["PHQ8_Score"].describe())

    return labels


if __name__ == "__main__":

    labels = load_labels("../data/train_split_Depression_AVEC2017.csv")