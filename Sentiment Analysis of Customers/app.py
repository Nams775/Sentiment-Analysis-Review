import streamlit as st
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# -----------------------------------
# Load Model and Vectorizer
# -----------------------------------

with open("model/sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("model/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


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


# -----------------------------------
# Model Evaluation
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

X_test_tfidf = vectorizer.transform(X_test)

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

matrix = confusion_matrix(y_test, y_pred)


# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="💬",
    layout="wide"
)


# -----------------------------------
# Custom CSS
# -----------------------------------

st.markdown("""
<style>

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# Sidebar Navigation
# -----------------------------------

st.sidebar.title("💬 Sentiment Analyzer")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔍 Sentiment Analysis",
        "📊 Model Performance"
    ]
)


# ===================================
# HOME PAGE
# ===================================

if page == "🏠 Home":

    st.markdown(
        '<div class="title">💬 Review Sentiment Analyzer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analyze customer reviews using Machine Learning'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "📝 Total Reviews",
            len(data)
        )

    with col2:
        st.metric(
            "🎯 Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col3:
        st.metric(
            "🤖 Algorithm",
            "Logistic Regression"
        )

    st.divider()

    st.subheader("📌 About the Project")

    st.write(
        """
        The Review Sentiment Analyzer is a Machine Learning
        application designed to identify the sentiment expressed
        in customer reviews.

        The system uses Natural Language Processing techniques
        to convert review text into numerical features using
        TF-IDF and then classifies the review using Logistic
        Regression.
        """
    )

    st.subheader("⚙️ How It Works")

    st.write(
        """
        1. 📝 User enters a review.
        2. 🧹 The text is processed.
        3. 🔢 TF-IDF converts the review into numerical features.
        4. 🤖 Logistic Regression analyzes the features.
        5. 😊 The system predicts Positive or Negative sentiment.
        6. 📊 A confidence score is displayed.
        """
    )

    st.info(
        "Use the sidebar to analyze a review or view model performance."
    )


# ===================================
# SENTIMENT ANALYSIS PAGE
# ===================================

elif page == "🔍 Sentiment Analysis":

    st.title("🔍 Sentiment Analysis")

    st.write(
        "Enter a customer review below to determine its sentiment."
    )

    example = st.selectbox(
        "🧪 Try an example",
        [
            "Select an example...",
            "This product is absolutely amazing. The quality is excellent!",
            "The product was terrible and completely disappointing.",
            "I really enjoyed this product. It works perfectly.",
            "Very poor quality. I would not recommend this product."
        ]
    )

    review = st.text_area(
        "📝 Enter your review",
        value="" if example == "Select an example..." else example,
        height=200,
        placeholder="Write or paste a customer review here..."
    )

    if st.button(
        "🔍 Analyze Sentiment",
        use_container_width=True
    ):

        if review.strip() == "":
            st.warning("⚠️ Please enter a review.")

        else:

            review_tfidf = vectorizer.transform([review])

            prediction = model.predict(review_tfidf)[0]

            probabilities = model.predict_proba(
                review_tfidf
            )[0]

            confidence = max(probabilities) * 100

            if prediction == 1:

                st.success("😊 POSITIVE REVIEW")

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(int(confidence), 100)
                )

                st.info(
                    "The review expresses a positive sentiment."
                )

            else:

                st.error("😞 NEGATIVE REVIEW")

                st.metric(
                    "Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(
                    min(int(confidence), 100)
                )

                st.warning(
                    "The review expresses a negative sentiment."
                )


# ===================================
# MODEL PERFORMANCE PAGE
# ===================================

elif page == "📊 Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Performance metrics of the trained sentiment analysis model."
    )

    st.divider()

    # -----------------------------------
    # Performance Metrics
    # -----------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🎯 Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )

    st.divider()

    # -----------------------------------
    # Confusion Matrix
    # -----------------------------------

    st.subheader("🔢 Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "Actual Negative",
            "Actual Positive"
        ],
        columns=[
            "Predicted Negative",
            "Predicted Positive"
        ]
    )

    st.dataframe(
        matrix_df,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------
    # Dataset Information
    # -----------------------------------

    st.subheader("📚 Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Reviews",
            len(data)
        )

    with col2:
        st.metric(
            "Negative Reviews",
            int((data["sentiment"] == 0).sum())
        )

    with col3:
        st.metric(
            "Positive Reviews",
            int((data["sentiment"] == 1).sum())
        )

    st.write(
        """
        **Feature Extraction:** TF-IDF Vectorization

        **Classification Algorithm:** Logistic Regression

        **Training/Test Split:** 80% Training and 20% Testing

        **Sentiment Classes:** Positive and Negative
        """
    )

    st.divider()

    # -----------------------------------
    # Interpretation
    # -----------------------------------

    st.subheader("📈 Performance Interpretation")

    st.write(
        f"""
        The model achieved an accuracy of **{accuracy * 100:.2f}%**.

        The precision of **{precision * 100:.2f}%** indicates how
        accurately the model identifies reviews belonging to a
        particular sentiment class.

        The recall of **{recall * 100:.2f}%** indicates how effectively
        the model identifies actual reviews of each sentiment.

        The F1-score of **{f1 * 100:.2f}%** provides a balance between
        precision and recall.
        """
    )


# -----------------------------------
# Sidebar Footer
# -----------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Sentiment Analysis of Reviews\n"
    "Machine Learning Internship Project"
)
