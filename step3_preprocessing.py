import re
import pandas as pd
import contractions

def clean_text(text):

    if pd.isna(text):
        return ""

    text = text.lower()

    contractions = {
        "it's": "it is",
        "i'm": "i am",
        "don't": "do not",
        "can't": "cannot",
        "won't": "will not",
        "there's": "there is",
        "that's": "that is",
        "what's": "what is",
        "who's": "who is",
        "where's": "where is",
        "when's": "when is",
        "how's": "how is",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "haven't": "have not",
        "hasn't": "has not",
        "hadn't": "had not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "couldn't": "could not",
        "didn't": "did not",
        "doesn't": "does not",
        "wanna": "want to",
        "'cause": "because",
        "'bout": "about"
    }

    for old, new in contractions.items():
        text = text.replace(old, new)

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"\d+", " ", text)

    text = re.sub(r"[^\w\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

if __name__ == "__main__":

    dataset = pd.read_csv("../data/text_dataset.csv")


    dataset["Clean_Text"] = dataset["Text"].apply(clean_text)


    print("=" * 60)
    print("Original Text\n")
    print(dataset.loc[0, "Text"][:500])

    print("\n")

    print("=" * 60)
    print("Cleaned Text\n")
    print(dataset.loc[0, "Clean_Text"][:500])

    dataset.to_csv(
        "../data/clean_text_dataset.csv",
        index=False
    )

    print("\nSaved Successfully!")