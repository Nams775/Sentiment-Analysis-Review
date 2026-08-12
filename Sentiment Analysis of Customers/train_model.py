import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


print("Starting Sentiment Analysis Model Training...")


# -----------------------------------
# 1. Load Datasets
# -----------------------------------

files = [
    "dataset/amazon_cells_labelled.txt",
    "dataset/imdb_labelled.txt",
    "dataset/yelp_labelled.txt"
]

dataframes = []

for file in files:

    data = pd.read_csv(
        file,
        sep="\t",
        header=None,
        names=["review", "sentiment"]
    )

    dataframes.append(data)


# Combine all datasets
data = pd.concat(dataframes, ignore_index=True)

print("Dataset loaded successfully!")
print("Total reviews:", len(data))


# -----------------------------------
# 2. Check Dataset
# -----------------------------------

print("\nSentiment Distribution:")
print(data["sentiment"].value_counts())


# -----------------------------------
# 3. Split Dataset
# -----------------------------------

X = data["review"]
y = data["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData split completed.")
print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# -----------------------------------
# 4. TF-IDF Feature Extraction
# -----------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF feature extraction completed.")


# -----------------------------------
# 5. Train Logistic Regression
# -----------------------------------

model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train_tfidf, y_train)

print("Model training completed.")


# -----------------------------------
# 6. Evaluate Model
# -----------------------------------

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print("MODEL PERFORMANCE")
print("================================")

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# -----------------------------------
# 7. Save Model
# -----------------------------------

os.makedirs("model", exist_ok=True)

with open(
    "model/sentiment_model.pkl",
    "wb"
) as file:

    pickle.dump(model, file)


with open(
    "model/tfidf_vectorizer.pkl",
    "wb"
) as file:

    pickle.dump(vectorizer, file)


print("\n================================")
print("MODEL SAVED SUCCESSFULLY!")
print("================================")

print("\nCreated files:")

print("model/sentiment_model.pkl")
print("model/tfidf_vectorizer.pkl")
