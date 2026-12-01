
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. LOAD DATASET
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# 2. CONVERT LABELS INTO NUMBERS
data["label_num"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

# 3. SPLIT DATASET
X_train, X_test, y_train, y_test = train_test_split(
    data["message"],
    data["label_num"],
    test_size=0.2,
    random_state=42,
    stratify=data["label_num"]
)

# 4. TEXT FEATURE EXTRACTION
vectorizer = TfidfVectorizer(
    stop_words="english"
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. TRAIN NAIVE BAYES MODEL
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

# 6. NAIVE BAYES PREDICTIONS
nb_predictions = nb_model.predict(X_test_vec)

print("\n===== NAIVE BAYES RESULTS =====")

print("Accuracy:",
      accuracy_score(y_test, nb_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    nb_predictions,
    target_names=["Ham", "Spam"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, nb_predictions))

# 7. TRAIN LOGISTIC REGRESSION MODEL
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)

# 8. LOGISTIC REGRESSION PREDICTIONS
lr_predictions = lr_model.predict(X_test_vec)

print("\n===== LOGISTIC REGRESSION RESULTS =====")

print("Accuracy:",
      accuracy_score(y_test, lr_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    lr_predictions,
    target_names=["Ham", "Spam"]
))

# 9. COMPARE BOTH MODELS
nb_accuracy = accuracy_score(y_test, nb_predictions)
lr_accuracy = accuracy_score(y_test, lr_predictions)

print("\n===== MODEL COMPARISON =====")
print(f"Naive Bayes Accuracy: {nb_accuracy:.4f}")
print(f"Logistic Regression Accuracy: {lr_accuracy:.4f}")

# 10. TEST CUSTOM MESSAGES
sample_messages = [
    "Congratulations! You won a free prize. Call now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! Claim your free cash reward now!"
]

sample_vec = vectorizer.transform(sample_messages)

sample_predictions = nb_model.predict(sample_vec)

print("\n===== CUSTOM MESSAGE PREDICTIONS =====")

for message, prediction in zip(
    sample_messages, sample_predictions
):
    label = "SPAM" if prediction == 1 else "HAM"

    print("\nMessage:", message)
    print("Prediction:", label)

print("\n===== PROJECT COMPLETED =====")
