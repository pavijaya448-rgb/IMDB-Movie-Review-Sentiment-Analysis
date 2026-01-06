import streamlit as st
import joblib
import re
import string

# Load saved model and vectorizer
model = joblib.load(r"C:\Users\WELCOME\PycharmProjects\NLPProject\Model\sentiment_model.pkl")
tfidf = joblib.load(r"C:\Users\WELCOME\PycharmProjects\NLPProject\Model\tfidf_vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Streamlit
st.set_page_config(
    page_title="IMDB Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 IMDB Movie Review Analysis")
st.write("Analyze movie reviews and predict whether the sentiment is **Positive** or **Negative**.")

review = st.text_area("✍️ Enter your movie review below:")

if st.button("Predict Sentiment"):

    cleaned_review = clean_text(review)

    if review.strip() == "":
        st.warning("⚠️ Please enter a review before predicting.")

    elif review.strip().isdigit() or len(cleaned_review.split()) < 1:
        st.warning("⚠️ Please enter a meaningful movie review .")

    elif "not good" in cleaned_review or "not interesting" in cleaned_review:
        st.error("❌ Negative Review 😞")

    elif "not bad" in cleaned_review or "interesting" in cleaned_review:
        st.error("✅ Positive Review 😊")

    else:
        vectorized_review = tfidf.transform([cleaned_review])
        prediction = model.predict(vectorized_review)

        if prediction[0] == 1:
            st.success("✅ Positive Review 😊")
        else:
            st.error("❌ Negative Review 😞")
