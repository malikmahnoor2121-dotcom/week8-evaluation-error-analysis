# Week 8 - Evaluation and Error Analysis

## Project Overview

This project focuses on evaluating a sentiment classification model and analyzing its prediction failures. The purpose of Week 8 is to identify false positives, false negatives, sarcasm cases, ambiguous sentiment cases, and low-confidence predictions.

## Objectives

- Evaluate the trained sentiment classification model.
- Analyze incorrect predictions.
- Identify false positive and false negative cases.
- Detect possible sarcasm cases.
- Identify ambiguous sentiment examples.
- Implement confidence filtering.
- Mark low-confidence predictions for manual review.

## Dataset

The dataset contains 24 sentiment records.

- Total Records: 24
- Training Records: 16
- Testing Records: 8

The dataset contains three sentiment classes:

- Positive
- Negative
- Neutral

## Model

The sentiment model was developed using:

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Joblib

The trained model is stored in:

`model/sentiment_model.pkl`

## Model Evaluation

The model achieved the following results:

- Accuracy: 12.50%
- Average Confidence: 0.425

The low accuracy indicates that the model has difficulty generalizing sentiment patterns from the small dataset.

## Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 0.14 | 0.50 | 0.22 |
| Neutral | 0.00 | 0.00 | 0.00 |
| Positive | 0.00 | 0.00 | 0.00 |

## Confusion Matrix

```text
[[1 0 1]
 [3 0 0]
 [3 0 0]]