import os
import re
import json
import pickle
import requests
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Constants
DATA_DIR = "data"
MODELS_DIR = "models"
TRAIN_URL = "https://raw.githubusercontent.com/Arafath-MSM/Codsoft_MOVIE-GENRE-CLASSIFICATION/master/train_data.txt"
TEST_URL = "https://raw.githubusercontent.com/Arafath-MSM/Codsoft_MOVIE-GENRE-CLASSIFICATION/master/test_data_solution.txt"

def download_file(url, dest_path):
    print(f"Downloading {url} to {dest_path}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Finished downloading {dest_path}")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove punctuation & numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    # 1. Setup folders
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    train_path = os.path.join(DATA_DIR, "train_data.txt")
    test_path = os.path.join(DATA_DIR, "test_data_solution.txt")

    # Download files if they do not exist
    if not os.path.exists(train_path):
        download_file(TRAIN_URL, train_path)
    else:
        print("Train dataset already exists.")

    if not os.path.exists(test_path):
        download_file(TEST_URL, test_path)
    else:
        print("Test solution dataset already exists.")

    # 2. Load Dataset
    print("Loading datasets...")
    # Delimiter is ' ::: '
    train_df = pd.read_csv(
        train_path,
        sep=" ::: ",
        names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
        engine="python"
    )
    test_df = pd.read_csv(
        test_path,
        sep=" ::: ",
        names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
        engine="python"
    )

    print(f"Train dataset size: {train_df.shape[0]} rows")
    print(f"Test dataset size: {test_df.shape[0]} rows")

    # Handle missing values
    train_df.dropna(subset=["DESCRIPTION", "GENRE"], inplace=True)
    test_df.dropna(subset=["DESCRIPTION", "GENRE"], inplace=True)

    # 3. Clean Plot Descriptions
    print("Cleaning plot descriptions...")
    train_df["CLEAN_DESCRIPTION"] = train_df["DESCRIPTION"].apply(clean_text)
    test_df["CLEAN_DESCRIPTION"] = test_df["DESCRIPTION"].apply(clean_text)

    # 4. Feature Extraction (TF-IDF)
    print("Extracting features using TF-IDF...")
    # Limiting features to 15,000 for efficiency and fast load time
    vectorizer = TfidfVectorizer(max_features=15000, stop_words="english")
    X_train = vectorizer.fit_transform(train_df["CLEAN_DESCRIPTION"])
    y_train = train_df["GENRE"]

    X_test = vectorizer.transform(test_df["CLEAN_DESCRIPTION"])
    y_test = test_df["GENRE"]

    # Save Vectorizer
    vectorizer_path = os.path.join(MODELS_DIR, "vectorizer.pkl")
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
    print("Vectorizer saved.")

    # 5. Train and Evaluate Models
    models = {
        "lr": {
            "name": "Logistic Regression",
            "clf": LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        },
        "nb": {
            "name": "Multinomial Naive Bayes",
            "clf": MultinomialNB(alpha=0.1)
        },
        "svm": {
            "name": "Linear SVM",
            "clf": LinearSVC(random_state=42, C=0.5, dual=False)
        }
    }

    stats = {
        "dataset": {
            "train_samples": int(train_df.shape[0]),
            "test_samples": int(test_df.shape[0]),
            "genres": list(train_df["GENRE"].unique()),
            "genre_counts": train_df["GENRE"].value_counts().to_dict()
        },
        "models": {}
    }

    for model_key, model_info in models.items():
        print(f"Training {model_info['name']}...")
        clf = model_info["clf"]
        clf.fit(X_train, y_train)

        # Predict
        print(f"Evaluating {model_info['name']}...")
        y_pred = clf.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average="macro", zero_division=0
        )

        print(f"{model_info['name']} Results - Accuracy: {acc:.4f}, Macro-F1: {f1:.4f}")

        # Save stats
        stats["models"][model_key] = {
            "name": model_info["name"],
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        }

        # Save model
        model_path = os.path.join(MODELS_DIR, f"model_{model_key}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(clf, f)
        print(f"Model saved to {model_path}")

    # Write stats to JSON
    stats_path = os.path.join(MODELS_DIR, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"Stats written to {stats_path}")

    print("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
