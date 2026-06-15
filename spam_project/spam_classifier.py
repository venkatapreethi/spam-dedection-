import pandas as pd
import numpy as np
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Download stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords

#  Load dataset 
email = pd.read_csv("spam.csv", sep='\t', names=["label","message"])

#  Preprocessing function
def preprocess(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return " ".join(words)

#  Apply preprocessing
email['message'] = email['message'].apply(preprocess)

#  Convert labels (ham=0, spam=1)
email['label'] = email['label'].map({'ham': 0, 'spam': 1})

#  Split data
X_train, X_test, y_train, y_test = train_test_split(
    email['message'], email['label'], test_size=0.2, random_state=42
)

#  Convert text to numbers
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

#  Train model
print("Training...")
model = SVC()
model.fit(X_train, y_train)

#  Test model
print("Testing...")
y_pred = model.predict(X_test)

#  Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

#  USER INPUT (MAIN PART)
while True:
    user_input = input("\nEnter a message (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Program ended.")
        break

    # Preprocess
    processed = preprocess(user_input)

    # Vectorize
    vector = vectorizer.transform([processed])

    # Predict
    result = model.predict(vector)

    # Output
    if result[0] == 1:
        print("⚠️ This is SPAM message")
    else:
        print("✅ This is NOT SPAM")