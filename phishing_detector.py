import joblib
import re
from scipy.sparse import hstack, csr_matrix

# Load model and vectorizer
model = joblib.load(
    "model/phishing_model.pkl"
)

vectorizer = joblib.load(
    "model/vectorizer.pkl"
)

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

    text = text.lower()

    count = 0

    for word in keywords:
        if word in text:
            count += 1

    return count

while True:

    email = input(
        "\nEnter Email Text:\n"
    )

    text_features = vectorizer.transform(
        [email]
    )

    custom_features = csr_matrix([
        [
            count_urls(email),
            count_keywords(email),
            len(email)
        ]
    ])

    final_features = hstack([
        text_features,
        custom_features
    ])

    prediction = model.predict(
        final_features
    )[0]

    print("\nAnalysis:")
    print(
        "URL Count:",
        count_urls(email)
    )
    print(
        "Keyword Count:",
        count_keywords(email)
    )

    if prediction == 1:
        print(
            "\n⚠️ PHISHING EMAIL DETECTED"
        )
    else:
        print(
            "\n✅ SAFE EMAIL"
        )

    choice = input(
        "\nCheck another email? (y/n): "
    )

    if choice.lower() != "y":
        break