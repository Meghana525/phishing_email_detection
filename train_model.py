import pandas as pd
import numpy as np
import re
import joblib
import os

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------
# Load Dataset
# -------------------------

df = pd.read_csv("dataset/Phishing_Email.csv")

print("Dataset Shape:", df.shape)

df = df.dropna()

# -------------------------
# Feature Extraction
# -------------------------

keywords = [
    "verify",
    "password",
    "bank",
    "login",
    "click",
    "urgent",
    "account",
    "security",
    "winner",
    "prize",
    "suspended",
    "confirm"
]

def count_urls(text):
    return len(
        re.findall(
            r'https?://\S+|www\.\S+',
            str(text)
        )
    )

def count_keywords(text):
    text = str(text).lower()

    count = 0

    for word in keywords:
        if word in text:
            count += 1

    return count

# Create custom features
df["url_count"] = df["Email Text"].apply(count_urls)
df["keyword_count"] = df["Email Text"].apply(count_keywords)
df["email_length"] = df["Email Text"].apply(len)

# -------------------------
# Labels
# -------------------------

y = df["Email Type"].map({
    "Safe Email": 0,
    "Phishing Email": 1
})

# -------------------------
# TF-IDF Features
# -------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_text = vectorizer.fit_transform(df["Email Text"])

# Custom Numeric Features
X_custom = csr_matrix(
    df[
        ["url_count",
         "keyword_count",
         "email_length"]
    ].values
)

# Combine Features
X = hstack([X_text, X_custom])

# -------------------------
# Train-Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# -------------------------
# Train Model
# -------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

print("\nTraining Model...")

model.fit(X_train, y_train)

# -------------------------
# Predictions
# -------------------------

predictions = model.predict(X_test)

# -------------------------
# Evaluation
# -------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:")
print(f"{accuracy * 100:.2f}%")

cm = confusion_matrix(
    y_test,
    predictions
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)

# -------------------------
# Save Model + Vectorizer
# -------------------------

os.makedirs(
    "model",
    exist_ok=True
)

joblib.dump(
    model,
    "model/phishing_model.pkl"
)

joblib.dump(
    vectorizer,
    "model/vectorizer.pkl"
)

print("\nModel Saved Successfully!")