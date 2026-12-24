# PhishLens AI — Model Experiments

## Experiment 1: Logistic Regression

**Dataset:** PhiUSIIL

**Records after duplicate removal:** 235,370

**Features:** 6 URL-based features

**Training split:** 80%

**Testing split:** 20%

**Random state:** 42

### Results

| Metric | Score |
|---|---:|
| Accuracy | 92% |
| Phishing Precision | 95% |
| Phishing Recall | 86% |
| Phishing F1-score | 90% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Phishing |
|---|---:|---:|
| Actual Legitimate | 26,065 | 905 |
| Actual Phishing | 2,839 | 17,265 |

### Observation

The Logistic Regression baseline achieves 92% accuracy. However, phishing recall is approximately 85.89%, meaning some phishing URLs are missed.

Further evaluation and comparison with tree-based models are required.