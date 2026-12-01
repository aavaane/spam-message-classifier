# SMS Spam Message Classifier
Machine Learning and Natural Language Processing Project

**Author:** Avani Shalik Gawande  
**Institution:** Indian Institute of Technology Bombay

## 1. Project Overview

This project implements a machine learning system to classify SMS messages into two categories:

- **Spam:** Unwanted or fraudulent messages.
- **Ham:** Legitimate messages.
  
The project uses Natural Language Processing (NLP) and supervised machine learning techniques to identify patterns in SMS messages and automatically classify them.

Two classification algorithms are implemented and compared:
1. Multinomial Naive Bayes
2. Logistic Regression

The objective is to compare their classification performance and understand their effectiveness in detecting spam messages.

## 2. Dataset Description
**Dataset:** SMS Spam Collection  
**Source:** UCI Machine Learning Repository

| Attribute | Description |
|---|---|
| Total messages | 5,572 |
| Ham messages | 4,825 |
| Spam messages | 747 |
| Classification type | Binary classification |

The dataset contains SMS messages labelled as either spam or ham.

## 3. Technologies and Libraries
- Python
- Pandas
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Logistic Regression
## 4. Methodology

The project follows these steps:

1. Loading and inspecting the SMS dataset.
2. Exploring the distribution of spam and legitimate messages.
3. Preparing text data for machine learning.
4. Converting text messages into numerical features using TF-IDF.
5. Splitting the dataset into training and testing sets.
6. Training Multinomial Naive Bayes and Logistic Regression models.
7. Evaluating and comparing model performance.

## 5. Model Training and Comparison

Two machine learning algorithms were implemented.

### 5.1 Multinomial Naive Bayes

A probabilistic classification algorithm commonly used for text classification tasks.

### 5.2 Logistic Regression

A supervised learning algorithm used to predict the probability of a message belonging to a particular class.

## 6. Model Results

| Model | Accuracy |
|---|---:|
| Multinomial Naive Bayes | 97.04% |
| Logistic Regression | 96.77% |

Observation:

Multinomial Naive Bayes achieved a slightly higher accuracy than Logistic Regression in this experiment.

## 7. Evaluation Metrics

Multinomial Naive Bayes achieved the following spam-classification results:

| Metric | Score |
|---|---:|
| Precision (Spam) | 100% |
| Recall (Spam) | 78% |
| F1-score (Spam) | 88% |

These results are reported for Multinomial Naive Bayes. Logistic Regression metrics should also be included for a complete comparison.

Interpretation:
Precision measures how many messages predicted as spam were actually spam.
Recall measures how many actual spam messages were correctly identified.
F1-score balances precision and recall.

The results indicate high spam-classification precision, while the recall suggests that some spam messages were not detected.

## 8. Conclusion

This project demonstrates the application of Natural Language Processing and supervised machine learning to SMS spam detection.

Both Multinomial Naive Bayes and Logistic Regression achieved accuracy above 96% on the test dataset.

Multinomial Naive Bayes performed slightly better in terms of overall accuracy in this experiment.

The evaluation also highlights the importance of considering precision, recall and F1-score rather than relying only on accuracy, particularly when working with imbalanced datasets.

## 9. Future Improvements
- Improve spam detection recall.
- Experiment with additional machine learning algorithms.
- Explore different text preprocessing techniques.
- Perform cross-validation.
- Investigate methods for reducing false negatives.


## 10. Installation and Execution

### Install dependencies

```bash
pip install -r requirements.txt
```

### Download the dataset

Download the SMS Spam Collection dataset from the UCI Machine Learning Repository.

Place `SMSSpamCollection` in the project directory.

### Run the project

```bash
python spam_classifier.py
```



Download the dataset

Download the SMS Spam Collection dataset from the UCI Machine Learning Repository.

Place the SMSSpamCollection file in the project directory.

Run the project
bash
python spam_classifier.py



## 11. Project Structure

```text
spam-message-classifier/
│
├── README.md
├── spam_classifier.py
└── requirements.txt
```


## 12. Author

**Avani Shalik Gawande**  
Electrical Engineering Undergraduate  
Indian Institute of Technology Bombay

---

*An educational machine learning project exploring text classification and spam detection using Python and Natural Language Processing.*


