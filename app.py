
import streamlit as st
from deep_translator import GoogleTranslator
from langdetect import detect
import pickle
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

nltk.download('stopwords')
nltk.download('punkt')

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stop_words = set(ENGLISH_STOP_WORDS)
stop_words.discard('not')
# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize

# stop_words = set(stopwords.words('english'))
# stop_words.discard('not')

# Ensure NLTK data is available (if running directly without prior download)
# try:
#     stopwords.words('english')
# except LookupError:
#     import nltk
#     nltk.download('stopwords')
#     nltk.download('punkt')

# Load the stopwords and remove 'not'
stop_words = set(stopwords.words('english'))
if 'not' in stop_words:
    stop_words.remove('not')

# Define the clean_text function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    # words = word_tokenize(text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Load the trained model and vectorizer
try:
    with open('sentiment_model.pkl', 'rb') as model_file:
        loaded_model = pickle.load(model_file)
    with open('tfidf_vectorizer.pkl', 'rb') as vectorizer_file:
        loaded_vectorizer = pickle.load(vectorizer_file)
except FileNotFoundError:
    st.error("Model or vectorizer files not found. Please ensure 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory.")
    st.stop()

# Define the predict_sentiment function
def predict_sentiment(text):
    cleaned_text = clean_text(text)
    text_vector = loaded_vectorizer.transform([cleaned_text])
    prediction = loaded_model.predict(text_vector)
    confidence = loaded_model.predict_proba(text_vector).max()

    if prediction[0] == 1:
        sentiment = "Positive 😊"
    else:
        sentiment = "Negative 😠"

    return sentiment, confidence

# Define the multilingual_sentiment function
def multilingual_sentiment(review):
    lang = detect(review)
    english_review = review

    if lang != 'en':
        try:
            english_review = GoogleTranslator(source='auto', target='en').translate(review)
        except Exception as e:
            st.warning(f"Translation failed: {e}. Using original review for English processing.")

    cleaned_english_review = clean_text(english_review)
    review_vector = loaded_vectorizer.transform([cleaned_english_review])
    prediction = loaded_model.predict(review_vector)[0]
    confidence = loaded_model.predict_proba(review_vector).max()

    sentiment = "Positive 😊" if prediction == 1 else "Negative 😠"

    return {
        "Original Review": review,
        "Detected Language": lang,
        "Translated Review": english_review,
        "Sentiment": sentiment,
        "Confidence": round(confidence * 100, 2)
    }

# Streamlit App Layout
st.title("Multilingual Sentiment Analysis App")
st.write("Enter a review in any language to get its sentiment prediction.")

review_input = st.text_area("Your Review:", "")

if review_input:
    result = multilingual_sentiment(review_input)

    st.subheader("Analysis Results:")
    st.write(f"**Original Review:** {result['Original Review']}")
    st.write(f"**Detected Language:** {result['Detected Language']}")
    st.write(f"**Translated Review (to English):** {result['Translated Review']}")
    st.write(f"**Predicted Sentiment:** {result['Sentiment']}")
    st.write(f"**Confidence:** {result['Confidence']}%")

else:
    st.info("Please enter a review to get started!")
