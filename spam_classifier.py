import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# The dataset usually has extra columns, we only keep the first two
df = df.iloc[:, :2]
df.columns = ['label', 'message']

# Convert labels to binary (ham=0, spam=1)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Text preprocessing function
def preprocess_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'\d+', '', text)  # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    text = text.strip()
    return text

df['message'] = df['message'].apply(preprocess_text)

# Features and target
X = df['message']
y = df['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorization (Bag of Words + TF-IDF)
cv = CountVectorizer()
X_train_counts = cv.fit_transform(X_train)

tfidf = TfidfTransformer()
X_train_tfidf = tfidf.fit_transform(X_train_counts)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Transform test data
X_test_counts = cv.transform(X_test)
X_test_tfidf = tfidf.transform(X_test_counts)

# Predictions
y_pred = model.predict(X_test_tfidf)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Simple prediction test
def predict_email(text):
    text = preprocess_text(text)
    vector = cv.transform([text])
    vector_tfidf = tfidf.transform(vector)
    prediction = model.predict(vector_tfidf)[0]
    return "Spam" if prediction == 1 else "Ham"

print("\nTest Prediction:")
print("Message: 'Congratulations! You have won a free ticket'")
print("Prediction:", predict_email("Congratulations! You have won a free ticket"))
