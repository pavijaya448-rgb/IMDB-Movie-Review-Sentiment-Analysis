import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re, string, csv
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv(r"C:\Users\WELCOME\PycharmProjects\NLPProject\Data\IMDB_dataset.csv")
df.head()
df.shape
df.info()
df.describe()
df.isnull().sum()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)        # remove HTML tags
    text = re.sub(r'\d+', '', text)          # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip() # remove extra spaces
    return text

df['clean_review'] = df['review'].apply(clean_text)
df = df[['review', 'clean_review', 'sentiment']]
df.head()

df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})
df.head()

X = df['clean_review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y)

tfidf = TfidfVectorizer(max_features=5000, stop_words='english')

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Classification report :\n", classification_report(y_test, y_pred))
print("Confusion matrix :\n", confusion_matrix(y_test, y_pred))

def predict_sentiment(review):
    review = clean_text(review)
    review_tfidf = tfidf.transform([review])
    prediction = model.predict(review_tfidf)
    return "Positive" if prediction[0] == 1 else "Negative"


test_1 = predict_sentiment("This movie was absolutely fantastic and inspiring")
print(test_1)

test_2 = predict_sentiment("Worst movie ever, completely boring")
print(test_2)

import joblib

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

loaded_model = joblib.load("sentiment_model.pkl")
loaded_tfidf = joblib.load("tfidf_vectorizer.pkl")





































