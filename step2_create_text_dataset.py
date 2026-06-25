import os
import pandas as pd


def load_labels(label_path):
    """
    Load the label file.
    """

    labels = pd.read_csv(label_path)

    labels = labels[
        [
            "Participant_ID",
            "PHQ8_Binary",
            "PHQ8_Score",
            "Gender"
        ]
    ]

    labels = labels[labels["Participant_ID"] <= 335]

    return labels


def create_text_dataset(data_directory, labels):

    dataset = []


    for _, row in labels.iterrows() :

        participant_id = row["Participant_ID"]

        transcript_file = os.path.join(
            data_directory,
            f"{participant_id}_P",
            f"{participant_id}_TRANSCRIPT.csv"
        )

        if not os.path.exists(transcript_file):

            print(f"Transcript not found: {participant_id}")
            continue

        transcript = pd.read_csv(
            transcript_file,
            sep="\t"
        )

        participant_speech = transcript[
            transcript["speaker"] == "Participant"
        ]

        complete_text = " ".join(
    participant_speech["value"]
    .fillna("")
    .astype(str)
    .tolist()
)

        dataset.append(
            {
                "Participant_ID": participant_id,
                "Text": complete_text,
                "PHQ8_Binary": row["PHQ8_Binary"],
                "PHQ8_Score": row["PHQ8_Score"],
                "Gender": row["Gender"]
            }
        )

    dataset = pd.DataFrame(dataset)

    return dataset


if __name__ == "__main__":

    DATA_DIRECTORY = "../data"

    LABEL_FILE = "../data/train_split_Depression_AVEC2017.csv"

    labels = load_labels(LABEL_FILE)

    dataset = create_text_dataset(
    DATA_DIRECTORY,
    labels
    )

    print("\nDataset Shape")
    print(dataset.shape)

    print("\nParticipant IDs")
    print(dataset["Participant_ID"].tolist())

    print("\nClass Distribution")
    print(dataset["PHQ8_Binary"].value_counts())


    dataset.to_csv(
        "../data/text_dataset.csv",
        index=False
    )

    print("\nSaved as:")
    print("../data/text_dataset.csv")