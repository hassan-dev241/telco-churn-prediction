# Telco Churn Prediction

Predicts which telecom customers are about to leave, and estimates what a customer pays per month, using scikit-learn on the Telco Customer Churn dataset. Everything is in one notebook: [supervised_learning.ipynb](supervised_learning.ipynb).

## Problem

Winning a new customer usually costs more than keeping an existing one, so a telecom company wants to spot customers at risk early enough to act. The project covers two supervised learning tasks:

| Task | Target | Type |
|---|---|---|
| Customer churn (main task) | `Churn` (Yes / No) | Binary classification |
| Monthly bill | `MonthlyCharges` | Regression |

## Dataset

**Telco Customer Churn**, from the IBM sample data sets: 7,043 customers and 21 columns covering demographics, subscribed services, contract, billing and churn.

- Source: [Kaggle: blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), also published in [IBM's GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data)
- A copy is included at `data/Telco-Customer-Churn.csv`, so there is nothing to download.
- The classes are imbalanced: 73.5% of customers stayed and 26.5% churned.

## Approach

1. **Cleaning:** drop `customerID`, strip whitespace, and convert `TotalCharges` to numbers (11 blank values were hidden as spaces).
2. **Features:** `TotalCharges` is left out of both tasks because it is closely tied to tenure and monthly charges. The regression task also leaves out `Churn`.
3. **Preprocessing:** a scikit-learn `Pipeline` with median imputation and scaling for numeric columns, and most-frequent imputation and one-hot encoding for categorical columns. It is fitted on training data only.
4. **Split:** 80% train, 20% test, `random_state=42`, stratified by `Churn` for classification.
5. **Models:**
   - Churn: Logistic Regression, Logistic Regression with `class_weight="balanced"`, and Random Forest.
   - Monthly charges: Random Forest Regressor.
6. **Tuning:** `GridSearchCV` with 5-fold cross-validation, on Logistic Regression (ROC-AUC) and the Random Forest Regressor (RMSE).

## Results

All metrics are on the held-out test set of 1,409 customers.

### Churn

Precision, recall and F1 are for the customers who churned.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.80 | 0.64 | 0.55 | 0.59 | 0.839 |
| **Balanced Logistic Regression (saved)** | 0.74 | 0.51 | **0.78** | **0.61** | 0.839 |
| Random Forest (balanced) | 0.75 | 0.53 | 0.62 | 0.57 | 0.815 |
| Tuned Logistic Regression | 0.79 | 0.63 | 0.54 | 0.58 | 0.838 |

Always predicting "No" would already score about 73% accuracy, so recall matters more here. The balanced model is the one saved because it catches 78% of churners instead of 55%. The cost is more false alarms: about half of the customers it flags would have stayed. Tuning did not improve the test results.

### Monthly charges

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 0.95 | 1.29 | 0.9982 |
| **Tuned Random Forest (saved)** | **0.91** | **1.24** | **0.9983** |

The R² is this high because a monthly bill is largely determined by the services a customer subscribes to, and those services are among the features.

## How to run

Requires Python 3.12 or newer.

```bash
git clone https://github.com/hassan-dev241/telco-churn-prediction.git
cd telco-churn-prediction

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook supervised_learning.ipynb
```

Then choose **Run > Run All Cells**. It takes a few minutes, mostly for the regression grid search (180 fits).

## Trained models

The model files are not stored in the repo. Running the notebook regenerates them in the project folder:

| File | Model | Size |
|---|---|---|
| `best_churn_model.pkl` | Balanced Logistic Regression pipeline | about 8 KB |
| `best_regression_model.pkl` | Tuned Random Forest Regressor pipeline | about 34 MB |

Each file holds the full pipeline, preprocessing included, and can be loaded with `joblib.load(...)`.

## Files

| File | Description |
|---|---|
| `supervised_learning.ipynb` | Analysis, training and evaluation |
| `data/Telco-Customer-Churn.csv` | The dataset |
| `requirements.txt` | Python dependencies, pinned to tested versions |
