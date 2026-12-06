
# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd
import re

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 2. CREATE LABELED EMAIL DATASET
# ==========================================

data = {
    "message": [

        # SPAM MESSAGES (50)

        "win money now",
        "claim your free prize",
        "free money offer",
        "win a free prize",
        "congratulations you won money",
        "claim your cash reward",
        "click here to win",
        "free gift waiting for you",
        "you have won a lottery",
        "urgent claim your prize",
        "earn money from home",
        "limited time free offer",
        "get free cash today",
        "winner claim your reward",
        "you won a free gift",
        "exclusive money making opportunity",
        "click now for free money",
        "congratulations claim your reward",
        "free vacation waiting",
        "you are a lucky winner",
        "claim your bonus now",
        "win big cash prizes",
        "get rich quickly",
        "free shopping voucher",
        "urgent lottery notification",
        "your prize is ready",
        "receive free money today",
        "claim your gift card",
        "instant cash reward",
        "you have been selected winner",
        "make money fast online",
        "free mobile recharge offer",
        "click to receive your prize",
        "congratulations you won a gift",
        "claim your lottery winnings",
        "exclusive free promotion",
        "win amazing prizes today",
        "cash bonus waiting for you",
        "get your free reward now",
        "urgent win money today",
        "free tickets available now",
        "you won an expensive prize",
        "claim your special offer",
        "earn thousands of dollars",
        "free entry to win",
        "limited offer claim now",
        "your cash prize awaits",
        "win a shopping gift card",
        "get a free bonus today",
        "claim your winning ticket",

        # NORMAL MESSAGES (50)

        "hello how are you",
        "let us meet tomorrow",
        "are you coming today",
        "hello friend",
        "good morning everyone",
        "please call me later",
        "how was your weekend",
        "see you at school",
        "thank you for your help",
        "I will send the document",
        "meeting starts at ten",
        "please check your email",
        "where are you now",
        "have a wonderful day",
        "I am going home",
        "let us study together",
        "the class starts tomorrow",
        "can you help me please",
        "I finished my assignment",
        "see you next week",
        "what time is the meeting",
        "please bring your notebook",
        "I am waiting for you",
        "the project is almost ready",
        "send me the report",
        "we have an exam tomorrow",
        "thank you very much",
        "I will call you tonight",
        "please review my work",
        "the weather is nice today",
        "I am going to university",
        "let us have lunch together",
        "the teacher explained the lesson",
        "please share the notes",
        "I received your message",
        "when will you arrive",
        "we should start the project",
        "good luck with your exam",
        "I will see you soon",
        "please open the document",
        "the assignment is due Friday",
        "I am learning machine learning",
        "let us discuss the results",
        "the meeting was productive",
        "I sent you the files",
        "can we talk tomorrow",
        "I hope you are doing well",
        "please remember the deadline",
        "the lecture was interesting",
        "have a safe journey"

    ],

    "label": [
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",
        "spam", "spam", "spam", "spam", "spam",

        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal",
        "normal", "normal", "normal", "normal", "normal"
    ]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

print("\nDataset Shape:")
print(df.shape)

print("\nClass Distribution:")
print(df["label"].value_counts())


# ==========================================
# 3. EXPLORE AND CLEAN TEXT
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Messages:")
print(df.duplicated().sum())


# Remove duplicate messages
df = df.drop_duplicates().copy()


# Text cleaning function
def clean_text(message):

    # Convert text to lowercase
    message = message.lower()

    # Remove punctuation and special characters
    message = re.sub(r"[^a-zA-Z0-9\s]", "", message)

    # Remove extra spaces
    message = re.sub(r"\s+", " ", message).strip()

    return message


df["clean_message"] = df["message"].apply(clean_text)

print("\nCleaned Messages:")
print(df[["message", "clean_message"]].head(10))


# ==========================================
# 4. CONVERT TEXT TO NUMERICAL FEATURES
# ==========================================

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(df["clean_message"])

y = df["label"]

print("\nVocabulary:")
print(vectorizer.get_feature_names_out())

print("\nNumerical Features:")
print(X.toarray())


# ==========================================
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])


# ==========================================
# 6. TRAIN NAIVE BAYES MODEL
# ==========================================

model = MultinomialNB(alpha=1.0)

model.fit(X_train, y_train)

print("\nModel Training Completed!")


# ==========================================
# 7. MAKE PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

print("\nPredictions:", predictions)
print("Actual Values:", y_test.values)


# ==========================================
# 8. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    pos_label="spam",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    pos_label="spam",
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    pos_label="spam",
    zero_division=0
)

print("\nModel Evaluation:")

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)


print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=["normal", "spam"],
    zero_division=0
))


print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    predictions,
    labels=["normal", "spam"]
))


# ==========================================
# 9. EXPERIMENT WITH SMOOTHING VALUES
# ==========================================

print("\nSmoothing Experiments:")

for alpha in [0.1, 0.5, 1.0, 2.0, 5.0]:

    experiment_model = MultinomialNB(alpha=alpha)

    experiment_model.fit(X_train, y_train)

    experiment_predictions = experiment_model.predict(X_test)

    experiment_accuracy = accuracy_score(
        y_test,
        experiment_predictions
    )

    experiment_f1 = f1_score(
        y_test,
        experiment_predictions,
        pos_label="spam",
        zero_division=0
    )

    print(
        "Alpha:", alpha,
        "| Accuracy:", experiment_accuracy,
        "| F1-score:", experiment_f1
    )


# ==========================================
# 10. TEST NEW MESSAGES
# ==========================================

new_messages = [
    "free money win prize",
    "hello how are you",
    "claim your free gift now",
    "please send me the assignment",
    "congratulations you won cash",
    "let us meet tomorrow"
]


# Clean new messages
cleaned_messages = []

for message in new_messages:
    cleaned_messages.append(clean_text(message))


# Convert messages into numerical features
new_message_vectors = vectorizer.transform(cleaned_messages)


# Predict messages
new_predictions = model.predict(new_message_vectors)

# Get probabilities
probabilities = model.predict_proba(new_message_vectors)


print("\nNew Message Predictions:")

for i in range(len(new_messages)):

    print("\nMessage:", new_messages[i])
    print("Prediction:", new_predictions[i])

    print(
        "Spam Probability:",
        probabilities[i][list(model.classes_).index("spam")]
    )


# ==========================================
# 11. TEST SPELLING VARIATIONS
# ==========================================

spelling_tests = [
    "frree moneey now",
    "cliam your free przie",
    "congrats you won cash",
    "helloo how are you",
    "plese send the document"
]


cleaned_spelling_tests = []

for message in spelling_tests:
    cleaned_spelling_tests.append(clean_text(message))


spelling_vectors = vectorizer.transform(cleaned_spelling_tests)

spelling_predictions = model.predict(spelling_vectors)


print("\nSpelling Variation Results:")

for i in range(len(spelling_tests)):

    print("\nMessage:", spelling_tests[i])
    print("Prediction:", spelling_predictions[i])
