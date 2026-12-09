
# PROJECT: SUPPORT TICKET CLASSIFICATION USING TF-IDF
# TASK 1: TEXT PREPROCESSING AND TF-IDF

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. ORIGINAL SUPPORT TICKETS
# --------------------------------------------------

tickets = [
    "I was charged twice for my subscription",
    "The app crashes when I open settings",
    "Please reset my password, cannot log in",
    "Refund not received for cancelled order",
    "Error 500 when uploading a file",
    "How do I change my registered email"
]

print("=" * 60)
print("SUPPORT TICKET TEXT PREPROCESSING")
print("=" * 60)


# --------------------------------------------------
# 2. TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(text):

    # Convert text into lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", "", text)

    # Split text into individual words
    tokens = text.split()

    return tokens


cleaned_tickets = []
tokenized_tickets = []

for ticket in tickets:

    tokens = preprocess_text(ticket)

    tokenized_tickets.append(tokens)

    # Join tokens back into a cleaned sentence
    cleaned_text = " ".join(tokens)

    cleaned_tickets.append(cleaned_text)


# Display original and cleaned tickets
print("\nPREPROCESSED TICKETS")
print("-" * 60)

for i in range(len(tickets)):

    print(f"\nTicket {i + 1}:")
    print("Original:", tickets[i])
    print("Cleaned:", cleaned_tickets[i])
    print("Tokens:", tokenized_tickets[i])


# --------------------------------------------------
# 3. TF-IDF FEATURE EXTRACTION
# --------------------------------------------------

print("\n" + "=" * 60)
print("TF-IDF FEATURE EXTRACTION")
print("=" * 60)

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert cleaned tickets into numerical features
tfidf_matrix = vectorizer.fit_transform(cleaned_tickets)

# Get all feature names
feature_names = vectorizer.get_feature_names_out()

print("\nTF-IDF Matrix Shape:", tfidf_matrix.shape)

print("\nTotal Number of Features:", len(feature_names))


# --------------------------------------------------
# 4. TOP 5 HIGHEST-SCORING WORDS IN TICKET 1
# --------------------------------------------------

print("\nTOP 5 WORDS IN TICKET 1")
print("-" * 60)

# Get TF-IDF scores for the first ticket
ticket_1_scores = tfidf_matrix[0].toarray().flatten()

# Get indexes of the five highest scores
top_5_indexes = ticket_1_scores.argsort()[::-1][:5]

for index in top_5_indexes:

    word = feature_names[index]
    score = ticket_1_scores[index]

    print(f"{word}: {score:.4f}")


# --------------------------------------------------
# 5. COSINE SIMILARITY
# --------------------------------------------------

print("\n" + "=" * 60)
print("COSINE SIMILARITY")
print("=" * 60)

# User query
query = "cannot log in to my account"

# Convert query into the same TF-IDF feature space
query_vector = vectorizer.transform([query])

# Calculate similarity with all six tickets
similarity_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

# Find the ticket with the highest similarity
most_similar_index = similarity_scores.argmax()

print("\nSearch Query:", query)

print("\nSimilarity Scores:")

for i, score in enumerate(similarity_scores):

    print(f"Ticket {i + 1}: {score:.4f}")

print("\nMOST SIMILAR TICKET")
print("-" * 60)

print("Ticket Number:", most_similar_index + 1)
print("Ticket Text:", tickets[most_similar_index])

print(
    "Similarity Score:",
    f"{similarity_scores[most_similar_index]:.4f}"
)

print("\nPREPROCESSING AND TF-IDF TASK COMPLETED!")


# --------------------------------------------------
# 6. CREATE 30 LABELLED SUPPORT TICKETS
# --------------------------------------------------

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION TEXT CLASSIFICATION")
print("=" * 60)

# Sample support tickets for model training
training_tickets = [

    # Billing tickets (8)
    "I was charged twice for my monthly plan",
    "My credit card payment failed",
    "Why is there an extra charge on my bill",
    "I need a copy of my payment invoice",
    "The subscription price increased unexpectedly",
    "My bank account was debited for the service",
    "Payment was deducted but transaction failed",
    "Please explain the charges on my account",

    # Technical tickets (8)
    "The mobile application crashes during startup",
    "I get an error while uploading documents",
    "The website is loading very slowly",
    "The application shows a server error",
    "My dashboard is not displaying correctly",
    "The software stops working after login",
    "I cannot upload my profile picture",
    "The application freezes when opening settings",

    # Account tickets (7)
    "I forgot my password and cannot sign in",
    "Please help me update my registered email",
    "I want to change my account username",
    "My account login is not working",
    "How can I reset my account password",
    "I need to update my personal account details",
    "I cannot access my user profile",

    # Refund tickets (7)
    "I cancelled my order but did not receive a refund",
    "Please return the money for my cancelled purchase",
    "My refund request is still pending",
    "I want my payment refunded",
    "The returned product refund has not arrived",
    "Please process the refund for my order",
    "I am waiting for my cancelled subscription refund"
]

# Category labels for each ticket
ticket_labels = [

    "Billing", "Billing", "Billing", "Billing",
    "Billing", "Billing", "Billing", "Billing",

    "Technical", "Technical", "Technical", "Technical",
    "Technical", "Technical", "Technical", "Technical",

    "Account", "Account", "Account", "Account",
    "Account", "Account", "Account",

    "Refund", "Refund", "Refund", "Refund",
    "Refund", "Refund", "Refund"
]

print("\nTotal Support Tickets:", len(training_tickets))
print("Total Categories:", len(set(ticket_labels)))

print("\nCategory Distribution:")

for category in sorted(set(ticket_labels)):
    print(category, ":", ticket_labels.count(category))


# --------------------------------------------------
# 7. SPLIT DATA INTO TRAINING AND TESTING SETS
# --------------------------------------------------

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# Split the dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    training_tickets,
    ticket_labels,
    test_size=0.2,
    random_state=42,
    stratify=ticket_labels
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# --------------------------------------------------
# 8. BUILD TF-IDF + LOGISTIC REGRESSION PIPELINE
# --------------------------------------------------

# Pipeline performs TF-IDF conversion and classification
# TF-IDF is fitted only on training data to avoid data leakage

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])


# --------------------------------------------------
# 9. TRAIN THE CLASSIFICATION MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression Model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")


# --------------------------------------------------
# 10. PREDICT AND EVALUATE THE MODEL
# --------------------------------------------------

# Predict categories for testing tickets
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# Display actual and predicted categories
print("\nACTUAL VS PREDICTED RESULTS")
print("-" * 60)

for ticket, actual, predicted in zip(X_test, y_test, y_pred):

    print("\nTicket:", ticket)
    print("Actual Category:", actual)
    print("Predicted Category:", predicted)


# --------------------------------------------------
# 11. TEST THE MODEL WITH A NEW SUPPORT TICKET
# --------------------------------------------------

new_ticket = [
    "I cannot log in because I forgot my password"
]

predicted_category = model.predict(new_ticket)

print("\n" + "=" * 60)
print("NEW SUPPORT TICKET PREDICTION")
print("=" * 60)

print("Ticket:", new_ticket[0])
print("Predicted Category:", predicted_category[0])


# --------------------------------------------------
# 12. EXPLAIN TF-IDF
# --------------------------------------------------

print("\n" + "=" * 60)
print("WHAT IS TF-IDF?")
print("=" * 60)

print("1. TF measures how frequently a word appears in a document.")
print("2. IDF reduces the weight of words that appear in many documents.")
print("3. TF-IDF gives higher importance to words that are useful for identifying a document.")

print("\nSUPPORT TICKET CLASSIFICATION TASK COMPLETED!")

