# Telco Customer Churn: Supervised Machine Learning

An end-to-end supervised learning project on the **Telco Customer Churn** dataset (7,043 customers, 21 features). It covers two tasks in one notebook, [supervised_learning.ipynb](supervised_learning.ipynb):

- **Classification:** predict whether a customer will churn (`Churn`).
- **Regression:** predict a customer's `MonthlyCharges`.

## What's inside

1. **Business problem:** why telecom companies need to spot customers at risk of leaving.
2. **Data exploration:** data types, hidden missing values (`TotalCharges` blanks), duplicates, summary statistics, and the class imbalance in `Churn` (about 73% "No").
3. **Preprocessing:** cleaning `TotalCharges` and one-hot encoding the categorical columns.
4. **Models:** Logistic Regression, Logistic Regression with `class_weight="balanced"`, Random Forest Classifier, and Random Forest Regressor.
5. **Evaluation:** confusion matrix, precision, recall, F1, ROC curve and ROC-AUC.
6. **Tuning:** `GridSearchCV` on Logistic Regression.

## Key results

- Balanced Logistic Regression raised **recall for churners from 55% to 78%**, the best model for catching customers who are about to leave.
- Plain Logistic Regression gave slightly better accuracy and ROC-AUC, so it suits cases where false alarms are costly.
- Random Forest reached 62% recall on churners and did not beat Balanced Logistic Regression.

## Files

| File | Description |
|---|---|
| `supervised_learning.ipynb` | The full analysis and modelling notebook |
| `data/Telco-Customer-Churn.csv` | The dataset |
| `best_churn_model.pkl` | Saved churn classifier (Balanced Logistic Regression) |
| `best_regression_model.pkl` | Saved regression model |

## Tools

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · joblib
