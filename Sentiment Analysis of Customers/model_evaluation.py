import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


print("Starting Model Evaluation...")


# -----------------------------------
# Load Dataset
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


data = pd.concat(
    dataframes,
    ignore_index=True
)


print("Dataset loaded successfully!")
print("Total reviews:", len(data))


# -----------------------------------
# Split Dataset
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


# -----------------------------------
# Load Model and Vectorizer
# -----------------------------------

with open(
    "model/sentiment_model.pkl",
    "rb"
) as file:

    model = pickle.load(file)


with open(
    "model/tfidf_vectorizer.pkl",
    "rb"
) as file:

    vectorizer = pickle.load(file)


# -----------------------------------
# Transform Test Data
# -----------------------------------

X_test_tfidf = vectorizer.transform(X_test)


# -----------------------------------
# Predictions
# -----------------------------------

y_pred = model.predict(X_test_tfidf)


# -----------------------------------
# Metrics
# -----------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

matrix = confusion_matrix(
    y_test,
    y_pred
)


# -----------------------------------
# Display Results
# -----------------------------------

print("\n================================")
print("SENTIMENT ANALYSIS")
print("MODEL PERFORMANCE")
print("================================")

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall: {recall * 100:.2f}%"
)

print(
    f"F1 Score: {f1 * 100:.2f}%"
)

print("\nConfusion Matrix:")

print(matrix)


print("\n================================")
print("Evaluation completed successfully!")
print("================================")
