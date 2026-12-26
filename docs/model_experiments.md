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
## Experiment 2: Random Forest

**Dataset:** PhiUSIIL  
**Features:** 6 URL-based features  
**Training split:** 80%  
**Testing split:** 20%  
**Random state:** 42  
**Trees:** 100

### Results

| Metric | Score |
|---|---:|
| Accuracy | 94% |
| Phishing Precision | 96% |
| Phishing Recall | 89% |
| Phishing F1-score | 93% |

**Confusion Matrix**

| | Predicted Legitimate | Predicted Phishing |
|---|---:|---:|
| Actual Legitimate | 26,298 | 672 |
| Actual Phishing | 2,202 | 17,902 |

## Experiment 3: XGBoost

**Dataset:** PhiUSIIL  
**Features:** 6 URL-based features  
**Training split:** 80%  
**Testing split:** 20%  
**Random state:** 42  
**Estimators:** 100  
**Maximum depth:** 6  
**Learning rate:** 0.1

### Results

| Metric | Score |
|---|---:|
| Accuracy | 93.90% |
| Phishing Precision | 96% |
| Phishing Recall | 89% |
| Phishing F1-score | 93% |

**Confusion Matrix**

| | Predicted Legitimate | Predicted Phishing |
|---|---:|---:|
| Actual Legitimate | 26,291 | 679 |
| Actual Phishing | 2,191 | 17,913 |

### Observation

Random Forest and XGBoost perform similarly on this test split. XGBoost produces 11 fewer false negatives than Random Forest. Further evaluation is required before selecting a final model.
### Domain-Based Evaluation

To evaluate generalization on unseen hostnames, I used `StratifiedGroupKFold` with five folds. This ensured that the same hostname did not appear in both training and testing sets while maintaining similar class distributions.

**Random Forest**
- Accuracy: 94.03%
- Phishing precision: 0.97
- Phishing recall: 0.89
- Phishing F1-score: 0.92
- False negatives: 2,294
- False positives: 605

**XGBoost**
- Accuracy: 93.85%
- Phishing precision: 0.97
- Phishing recall: 0.89
- Phishing F1-score: 0.92
- False negatives: 2,259
- False positives: 637

**Observation:**

Both models achieved comparable performance on the domain-based test set. Random Forest achieved slightly higher accuracy and fewer false positives, while XGBoost produced fewer false negatives.

No final model selection was made because further validation is required.
### Random Forest — 5-Fold Domain-Based Cross-Validation

Used StratifiedGroupKFold with five folds to evaluate generalization on unseen hostnames.

**Average results:**

| Metric | Score |
|---|---:|
| Accuracy | 93.90% |
| Phishing Precision | 96.48% |
| Phishing Recall | 88.97% |
| Phishing F1-score | 92.57% |

**Fold accuracy:**
- Fold 1: 93.84%
- Fold 2: 93.87%
- Fold 3: 93.96%
- Fold 4: 93.92%
- Fold 5: 93.93%

**Observation:**

The model demonstrated consistent performance across all five folds, with relatively little variation in accuracy. This provides stronger evidence of generalization than relying on a single train/test split.
### XGBoost — 5-Fold Domain-Based Cross-Validation

Used the same StratifiedGroupKFold splits as Random Forest to ensure a fair comparison.

**Average results:**

| Metric | Score |
|---|---:|
| Accuracy | 93.91% |
| Phishing Precision | 96.51% |
| Phishing Recall | 88.96% |
| Phishing F1-score | 92.58% |

**Observation:**

XGBoost achieved performance very similar to Random Forest across five domain-based folds. It had marginally higher accuracy, precision and F1-score, while Random Forest achieved marginally higher phishing recall.

No final model selection was made because the differences are very small and additional validation is required.
### Feature Selection Experiment — Removing dot_count

Investigated the relationship between `dot_count` and `subdomain_count`.

Their Pearson correlation was 0.986, indicating a very strong positive linear relationship.

Compared Random Forest performance using five-fold domain-based cross-validation.

| Metric | All 6 features | Without dot_count |
|---|---:|---:|
| Accuracy | 93.9036% | 93.9036% |
| Precision | 96.4842% | 96.4832% |
| Recall | 88.9684% | 88.9694% |
| F1-score | 92.5733% | 92.5734% |

**Observation:**

Removing `dot_count` resulted in virtually unchanged model performance. This suggests that the feature contributes little additional predictive information when `subdomain_count` is already available.

No permanent feature removal was made at this stage.
## HTTPS Feature Dependency Experiment

### Objective
Investigate how strongly the Random Forest model depends on the `https_used` feature.

### Method
- Used Random Forest with 5-fold StratifiedGroupKFold cross-validation.
- Kept domain-based grouping to prevent the same hostname from appearing in both training and testing folds.
- Compared the original six-feature model against a model trained without `https_used`.

### Results

| Metric | All 6 Features | Without HTTPS |
|---|---:|---:|
| Accuracy | 93.90% | 78.68% |
| Precision | 96.48% | 87.94% |
| Recall | 88.97% | 58.03% |
| F1-score | 92.57% | 69.92% |

### Observations
Removing `https_used` significantly reduced model performance, particularly phishing recall.

The dataset contains a strong association between HTTPS usage and the target label. All legitimate URLs in the dataset use HTTPS, while phishing URLs include both HTTP and HTTPS.

### Conclusion
The model relies heavily on HTTPS as a predictive feature in this dataset. However, HTTPS does not guarantee that a website is legitimate, because phishing websites can also use HTTPS.

We will retain this feature for now but investigate its generalization using independent datasets in future experiments.

**Limitation:** These results demonstrate feature dependency on this dataset; they do not establish how the model will perform on real-world URLs.
