# Customer Churn Predictor

An end-to-end machine learning pipeline for predicting customer churn. The project generates or loads customer data, preprocesses categorical and numerical features, handles class imbalance with SMOTE, trains multiple classification models, evaluates the best model, visualizes performance, and predicts churn probability for individual customers.

The implementation is contained in `customer_churn_predictor.py`. fileciteturn0file0L42-L50

## Features

- Synthetic customer-data generation with 5,000 records by default.
- CSV loading support for external datasets.
- Categorical-variable encoding using `LabelEncoder`.
- Feature engineering:
  - `avg_monthly_spend`
  - `tenure_group`
- Missing-value safety handling.
- Train/test split with stratification.
- Class-imbalance handling using SMOTE.
- Model training and 5-fold ROC-AUC cross-validation.
- Supports:
  - Logistic Regression
  - Random Forest
  - XGBoost when installed
- Automatic selection of the model with the highest cross-validation ROC-AUC.
- Evaluation using:
  - Classification report
  - ROC-AUC
  - F1 score
  - Confusion matrix
- ROC and Precision-Recall visualizations.
- Feature-importance visualization for tree-based models.
- Individual customer churn-probability prediction with Low / Medium / High risk classification.

## Machine Learning Workflow

```text
Customer Data
     │
     ▼
Load / Generate Data
     │
     ▼
Preprocessing
 ├── Remove customer_id
 ├── Encode categorical variables
 ├── Create avg_monthly_spend
 └── Create tenure_group
     │
     ▼
Train / Test Split
     │
     ▼
SMOTE on Training Data
     │
     ▼
Train Models
 ├── Logistic Regression
 ├── Random Forest
 └── XGBoost (optional)
     │
     ▼
5-Fold ROC-AUC Cross-Validation
     │
     ▼
Select Best Model
     │
     ▼
Evaluate on Test Set
     │
     ▼
Churn Probability + Risk Level
```

The pipeline uses SMOTE for the training data and evaluates candidate models using 5-fold ROC-AUC cross-validation. fileciteturn0file0L145-L158 fileciteturn0file0L163-L200

## Dataset

If no CSV path is supplied, the project creates synthetic customer data.

The generated dataset includes:

| Feature | Description |
|---|---|
| `tenure` | Customer tenure in months |
| `monthly_charges` | Monthly customer charges |
| `total_charges` | Total customer charges |
| `contract_type` | Contract duration/type |
| `payment_method` | Customer payment method |
| `internet_service` | Internet service type |
| `online_security` | Online security subscription |
| `tech_support` | Technical support subscription |
| `num_services` | Number of subscribed services |
| `support_tickets` | Number of support tickets |
| `payment_failures` | Number of payment failures |
| `churn` | Target variable: 0 = retained, 1 = churned |

The synthetic churn probability is influenced by short tenure, month-to-month contracts, higher support-ticket counts, payment failures, higher monthly charges, and fewer services. fileciteturn0file0L55-L90

## Feature Engineering

Two additional features are created:

```python
avg_monthly_spend = total_charges / (tenure + 1)
```

and a categorical tenure grouping:

```text
0–12 months
12–24 months
24–48 months
48–72 months
```

The implementation also includes a final missing-value fill after feature engineering. fileciteturn0file0L121-L132

## Models

### Logistic Regression
Uses `StandardScaler` before training.

### Random Forest
Configured with:

- 150 trees
- Maximum depth of 10
- Fixed random state of 42

### XGBoost
Used when the `xgboost` package is available, with:

- 150 estimators
- Learning rate of 0.1
- Maximum depth of 6

The best model is selected automatically according to mean 5-fold ROC-AUC. fileciteturn0file0L163-L200

## Evaluation Results

The supplied evaluation visualization contains the following confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| **Actual 0** | 460 | 179 |
| **Actual 1** | 160 | 201 |

This corresponds to:

- True Negatives: **460**
- False Positives: **179**
- False Negatives: **160**
- True Positives: **201**
- Accuracy: **66.1%**
- Precision for churn class: **52.9%**
- Recall for churn class: **55.7%**
- F1 score for churn class: **54.3%**

The project itself calculates ROC-AUC and F1 during evaluation rather than hard-coding these values. fileciteturn0file0L203-L217

### Model Visualization

![Model Evaluation](Figure_1.png)

The visualization includes:

1. Confusion Matrix
2. ROC Curve
3. Precision-Recall Curve
4. Top Feature Importance

The supplied visualization shows `contract_type` as the strongest displayed feature, followed by `tenure_group`, `tenure`, `num_services`, and `payment_failures`.

## Installation

Create a virtual environment if desired, then install the required packages:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

For optional XGBoost support:

```bash
pip install xgboost
```

## Run the Project

```bash
python customer_churn_predictor.py
```

The main pipeline:

1. Creates or loads data.
2. Preprocesses the dataset.
3. Splits the data into training and test sets.
4. Applies SMOTE to the training set.
5. Trains the available models.
6. Selects the best model using cross-validation.
7. Evaluates the selected model.
8. Displays the four-panel evaluation visualization.
9. Generates a sample churn prediction. fileciteturn0file0L282-L322

## Sample Prediction

The script includes an example customer with:

- Tenure: 3 months
- Monthly charges: 85.5
- Total charges: 256.5
- Contract: Month-to-month
- Payment method: Electronic check
- Internet service: Fiber optic
- Online security: No
- Tech support: No
- Number of services: 2
- Support tickets: 4
- Payment failures: 1

The predictor returns:

```python
{
    "churn_probability": ...,
    "risk": "High" | "Medium" | "Low"
}
```

Risk thresholds are:

| Churn Probability | Risk |
|---:|---|
| `> 0.70` | High |
| `> 0.40` and `<= 0.70` | Medium |
| `<= 0.40` | Low |

The prediction method applies the same feature transformations used during training before generating the probability. fileciteturn0file0L253-L278

## Project Structure

```text
customer-churn-predictor/
│
├── customer_churn_predictor.py
├── Figure_1.png
└── README.md
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn / SMOTE
- Matplotlib
- Seaborn
- XGBoost (optional)

## Notes

This implementation is primarily a machine-learning demonstration and uses synthetic data when no external CSV file is provided. For production use, the data-generation logic should be replaced or supplemented with a validated real-world customer dataset, and the complete preprocessing/model pipeline should be persisted and versioned.

## License

Add the license of your choice before publishing this project publicly.
