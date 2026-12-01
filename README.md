SMS Spam Message Classifier

A machine learning project that identifies SMS messages as Spam or Ham (Legitimate).

Project Overview

This project uses Natural Language Processing (NLP) and machine learning to classify SMS messages.

Two algorithms are implemented and compared:

Multinomial Naive Bayes
Logistic Regression
Dataset
Source: UCI Machine Learning Repository
Dataset: SMS Spam Collection
Total messages: 5,572
Ham messages: 4,825
Spam messages: 747
Technologies Used
Python
Pandas
Scikit-learn
TF-IDF
Naive Bayes
Logistic Regression
Model Results
Model	Accuracy
Naive Bayes	97.04%
Logistic Regression	96.77%
Evaluation

The models were evaluated using an 80/20 stratified train-test split.

Naive Bayes achieved:

Precision (Spam): 100%
Recall (Spam): 78%
F1-score (Spam): 88%
How to Run

Install dependencies:

bash
pip install -r requirements.txt


Download the UCI SMS Spam Collection dataset and place SMSSpamCollection in the project folder.

Run:

bash
python spam_classifier.py

Future Improvements
Improve spam detection recall.
Experiment with additional machine learning algorithms.
Explore text preprocessing techniques.
Perform cross-validation.
Author

Avani Shalik Gawande

Electrical Engineering Undergraduate, IIT Bombay
