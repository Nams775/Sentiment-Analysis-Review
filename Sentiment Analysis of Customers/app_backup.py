import streamlit as st
import pickle


# -----------------------------------
# Load Model and Vectorizer
# -----------------------------------

with open("model/sentiment_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("model/tfidf_vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)


# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="💬",
    layout="centered"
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
# Header
# -----------------------------------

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


# -----------------------------------
# Example Reviews
# -----------------------------------

st.subheader("🧪 Try an Example")

example = st.selectbox(
    "Choose a sample review:",
    [
        "Select an example...",
        "This product is absolutely amazing. The quality is excellent!",
        "The product was terrible and completely disappointing.",
        "I really enjoyed this product. It works perfectly.",
        "Very poor quality. I would not recommend this product."
    ]
)


# -----------------------------------
# Review Input
# -----------------------------------

review = st.text_area(
    "📝 Enter your review",
    value="" if example == "Select an example..." else example,
    height=180,
    placeholder="Write or paste a customer review here..."
)


# -----------------------------------
# Sentiment Prediction
# -----------------------------------

if st.button("🔍 Analyze Sentiment", use_container_width=True):

    if review.strip() == "":
        st.warning("⚠️ Please enter a review.")

    else:

        # Convert review to TF-IDF
        review_tfidf = vectorizer.transform([review])

        # Prediction
        prediction = model.predict(review_tfidf)[0]

        # Probability
        probabilities = model.predict_proba(review_tfidf)[0]

        confidence = max(probabilities) * 100

        # -----------------------------------
        # Display Result
        # -----------------------------------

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


# -----------------------------------
# Sidebar
# -----------------------------------

with st.sidebar:

    st.header("ℹ️ About")

    st.write(
        "This application uses Natural Language Processing "
        "and Machine Learning to analyze the sentiment of "
        "customer reviews."
    )

    st.divider()

    st.subheader("🤖 Model")

    st.write("Algorithm: Logistic Regression")

    st.write("Feature Extraction: TF-IDF")

    st.write("Classes: Positive / Negative")


# -----------------------------------
# Footer
# -----------------------------------

st.divider()

st.caption(
    "Sentiment Analysis of Reviews | Machine Learning Internship Project"
)
