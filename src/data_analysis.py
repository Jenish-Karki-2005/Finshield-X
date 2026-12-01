import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from xgboost import XGBClassifier


print("==========================================")
print("FINSHIELD-X DATA ANALYSIS")
print("==========================================")

print("\nLoading dataset...")

df = pd.read_csv(
    "data/PS_20174392719_1491204439457_log.csv"
)

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nTarget distribution:")
print(df["isFraud"].value_counts())

print("\nTarget percentage:")
print(
    df["isFraud"].value_counts(normalize=True) * 100
)

print("\nTransaction types:")
print(df["type"].value_counts())

print("\nFraud percentage by transaction type:")

fraud_by_type = (
    df.groupby("type")["isFraud"]
    .mean()
    * 100
)

print(fraud_by_type)


# ==================================================
# FEATURE ENGINEERING
# ==================================================

print("\n==========================================")
print("FEATURE ENGINEERING")
print("==========================================")

df["orig_balance_change"] = (
    df["oldbalanceOrg"]
    - df["newbalanceOrig"]
)

df["dest_balance_change"] = (
    df["newbalanceDest"]
    - df["oldbalanceDest"]
)

df["amount_to_orig_balance"] = (
    df["amount"]
    /
    (df["oldbalanceOrg"] + 1)
)

# Calculate threshold from training dataset
large_transaction_threshold = df["amount"].quantile(0.95)

df["is_large_transaction"] = (
    df["amount"] > large_transaction_threshold
).astype(int)

df["is_balance_empty_after"] = (
    (df["newbalanceOrig"] == 0)
    |
    (df["newbalanceDest"] == 0)
).astype(int)

df["balance_error_orig"] = (
    df["oldbalanceOrg"]
    - df["amount"]
    - df["newbalanceOrig"]
)

df["balance_error_dest"] = (
    df["oldbalanceDest"]
    + df["amount"]
    - df["newbalanceDest"]
)


# ==================================================
# FEATURE SELECTION
# ==================================================

selected_features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_change",
    "dest_balance_change",
    "amount_to_orig_balance",
    "is_large_transaction",
    "is_balance_empty_after",
    "balance_error_orig",
    "balance_error_dest"
]

X = df[selected_features]
y = df["isFraud"]


# ==================================================
# TRAIN TEST SPLIT
# ==================================================

print("\n==========================================")
print("TRAIN TEST SPLIT")
print("==========================================")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:")
print(X_train.shape)

print("\nTesting samples:")
print(X_test.shape)


# ==================================================
# PREPROCESSING
# ==================================================

numerical_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_change",
    "dest_balance_change",
    "amount_to_orig_balance",
    "is_large_transaction",
    "is_balance_empty_after",
    "balance_error_orig",
    "balance_error_dest"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "type_encoder",
            OneHotEncoder(handle_unknown="ignore"),
            ["type"]
        ),
        (
            "scaler",
            StandardScaler(),
            numerical_features
        )
    ],
    sparse_threshold=1.0
)

print("\nProcessing training data...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

print("\nProcessing test data...")

X_test_processed = preprocessor.transform(
    X_test
)

print("\nProcessed training shape:")
print(X_train_processed.shape)

print("\nProcessed testing shape:")
print(X_test_processed.shape)


# ==================================================
# SAVE PREPROCESSOR
# ==================================================

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

print("\nPreprocessor saved successfully!")


# ==================================================
# LOGISTIC REGRESSION
# ==================================================

print("\n==========================================")
print("LOGISTIC REGRESSION")
print("==========================================")

logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

print("\nTraining Logistic Regression...")

logistic_model.fit(
    X_train_processed,
    y_train
)

logistic_pred = logistic_model.predict(
    X_test_processed
)

print("\nLogistic Regression Accuracy:")
print(
    accuracy_score(
        y_test,
        logistic_pred
    )
)

print("\nLogistic Regression Classification Report:")

print(
    classification_report(
        y_test,
        logistic_pred
    )
)

print("\nLogistic Regression Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        logistic_pred
    )
)


# ==================================================
# RANDOM FOREST
# ==================================================

print("\n==========================================")
print("RANDOM FOREST")
print("==========================================")

rf_model = RandomForestClassifier(
    n_estimators=20,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

sample_size = 500000

print("\nUsing Random Forest training sample:")
print(sample_size)

X_train_rf = X_train_processed[:sample_size]
y_train_rf = y_train.iloc[:sample_size]

print("\nTraining Random Forest...")

rf_model.fit(
    X_train_rf,
    y_train_rf
)

rf_pred = rf_model.predict(
    X_test_processed
)

print("\nRandom Forest Accuracy:")
print(
    accuracy_score(
        y_test,
        rf_pred
    )
)

print("\nRandom Forest Classification Report:")

print(
    classification_report(
        y_test,
        rf_pred
    )
)

print("\nRandom Forest Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        rf_pred
    )
)


# ==================================================
# XGBOOST
# ==================================================

print("\n==========================================")
print("XGBOOST")
print("==========================================")

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss"
)

print("\nTraining XGBoost...")

xgb_model.fit(
    X_train_rf,
    y_train_rf
)

print("\nXGBoost trained successfully!")


# ==================================================
# SAVE XGBOOST MODEL
# ==================================================

joblib.dump(
    xgb_model,
    "models/xgboost_fraud_model.pkl"
)

print("\nXGBoost model saved successfully!")


# ==================================================
# XGBOOST PREDICTION
# ==================================================

xgb_pred = xgb_model.predict(
    X_test_processed
)

print("\nXGBoost Accuracy:")

print(
    accuracy_score(
        y_test,
        xgb_pred
    )
)

print("\nXGBoost Classification Report:")

print(
    classification_report(
        y_test,
        xgb_pred
    )
)

print("\nXGBoost Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        xgb_pred
    )
)


# ==================================================
# MODEL COMPARISON
# ==================================================

print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

print("\nLogistic Regression Accuracy:")
print(
    accuracy_score(
        y_test,
        logistic_pred
    )
)

print("\nRandom Forest Accuracy:")
print(
    accuracy_score(
        y_test,
        rf_pred
    )
)

print("\nXGBoost Accuracy:")
print(
    accuracy_score(
        y_test,
        xgb_pred
    )

)

print("\n==========================================")
print("DATA ANALYSIS COMPLETE")
print("==========================================")