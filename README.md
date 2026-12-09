# TF-IDF Support Ticket Classification

## Project Overview

This project demonstrates text preprocessing, TF-IDF feature extraction, cosine similarity, and text classification using Logistic Regression.

The project uses six customer support tickets to perform text preprocessing and identify the most similar ticket to a given search query. It also creates a small labelled dataset containing 30 support tickets to train and evaluate a Logistic Regression model.

## Objectives

- Convert support ticket text into lowercase.
- Remove punctuation and tokenize the text.
- Extract text features using `TfidfVectorizer`.
- Identify the top five TF-IDF words in Ticket 1.
- Find the most similar ticket using cosine similarity.
- Train a Logistic Regression model using 30 labelled tickets.
- Evaluate model accuracy.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TfidfVectorizer
- Cosine Similarity
- Logistic Regression

## Project Structure

```text
TFIDF_Support_Ticket_Classification/
│
├── .venv/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kalyanasundar66/TFIDF_Support_Ticket_Classification.git
```

### 2. Navigate to the project directory

```bash
cd TFIDF_Support_Ticket_Classification
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the project

```bash
python main.py
```

## Task 1: Text Preprocessing and TF-IDF

Six customer support tickets were used:

1. I was charged twice for my subscription.
2. The app crashes when I open settings.
3. Please reset my password, cannot log in.
4. Refund not received for cancelled order.
5. Error 500 when uploading a file.
6. How do I change my registered email?

The preprocessing steps include:

- Lowercase conversion.
- Punctuation removal.
- Tokenization.

### TF-IDF Results

The TF-IDF matrix was generated successfully.

| Metric | Result |
|---|---:|
| Number of tickets | 6 |
| Number of features | 32 |
| TF-IDF matrix shape | (6, 32) |

### Top 5 TF-IDF Words in Ticket 1

| Word | TF-IDF Score |
|---|---:|
| was | 0.4406 |
| twice | 0.4406 |
| subscription | 0.4406 |
| charged | 0.4406 |
| for | 0.3613 |

## Task 2: Cosine Similarity

Search query:

`cannot log in to my account`

Similarity results:

| Ticket | Similarity Score |
|---|---:|
| Ticket 1 | 0.1132 |
| Ticket 2 | 0.0000 |
| Ticket 3 | 0.7328 |
| Ticket 4 | 0.0000 |
| Ticket 5 | 0.0000 |
| Ticket 6 | 0.1098 |

**Most Similar Ticket: Ticket 3**

Original ticket:

`Please reset my password, cannot log in`

Cosine similarity score: **0.7328**

The model identified Ticket 3 as the most relevant ticket for the search query.

## Task 3: Logistic Regression Classification

A small labelled dataset containing 30 support tickets was created.

Four categories were used:

| Category | Number of Tickets |
|---|---:|
| Account | 7 |
| Billing | 8 |
| Refund | 7 |
| Technical | 8 |
| **Total** | **30** |

### Dataset Split

| Dataset | Samples |
|---|---:|
| Training | 24 |
| Testing | 6 |
| **Total** | **30** |

### Model Evaluation

Algorithm: Logistic Regression

**Model Accuracy: 50.00%**

The model was trained successfully and evaluated using the test dataset. The classification report includes precision, recall, and F1-score for the four categories.

Note: The dataset is small, so the accuracy is only an initial learning result and should not be considered representative of real-world performance.

## What is TF-IDF?

1. TF measures how frequently a word appears in a document.
2. IDF reduces the weight of words that appear in many documents.
3. TF-IDF gives higher importance to words that are useful for identifying a document.

## Key Learnings

- Text preprocessing and tokenization.
- Feature extraction using TF-IDF.
- Measuring document similarity using cosine similarity.
- Building a text classification model using Logistic Regression.
- Evaluating classification performance using accuracy, precision, recall, and F1-score.

## Conclusion

The project successfully demonstrates a basic NLP workflow for customer support ticket analysis. TF-IDF and cosine similarity identified the most relevant ticket, while Logistic Regression classified support tickets into four categories.

**Project Status: Completed**
