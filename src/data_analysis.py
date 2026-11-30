import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "data/PS_20174392719_1491204439457_log.csv"
)

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())


# ==========================================
# 2. DATA ANALYSIS
# ==========================================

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

print("\nData types:")
print(df.dtypes)

print("\nTransaction types:")
print(df["type"].value_counts())

print("\nFraud count by transaction type:")
print(
    pd.crosstab(
        df["type"],
        df["isFraud"]
    )
)

print("\nFraud percentage by transaction type:")
print(
    pd.crosstab(
        df["type"],
        df["isFraud"],
        normalize="index"
    ) * 100
)


# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================

# Sender balance change
df["orig_balance_change"] = (
    df["oldbalanceOrg"]
    - df["newbalanceOrig"]
)

# Receiver balance change
df["dest_balance_change"] = (
    df["newbalanceDest"]
    - df["oldbalanceDest"]
)

# Transaction amount compared to
# sender's previous balance
df["amount_to_orig_balance"] = (
    df["amount"]
    / (df["oldbalanceOrg"] + 1)
)

print("\nNew engineered features:")

print(
    df[
        [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "orig_balance_change",
            "dest_balance_change",
            "amount_to_orig_balance"
        ]
    ].head()
)


# Large transaction flag
df["is_large_transaction"] = (
    df["amount"]
    > df["amount"].quantile(0.95)
).astype(int)


# Check whether sender or receiver
# balance becomes zero
df["is_balance_empty_after"] = (
    (df["newbalanceOrig"] == 0)
    |
    (df["newbalanceDest"] == 0)
).astype(int)


# Sender balance consistency
df["balance_error_orig"] = (
    df["oldbalanceOrg"]
    - df["amount"]
    - df["newbalanceOrig"]
)


# Receiver balance consistency
df["balance_error_dest"] = (
    df["oldbalanceDest"]
    + df["amount"]
    - df["newbalanceDest"]
)


print("\nAdditional engineered features:")

print(
    df[
        [
            "amount",
            "is_large_transaction",
            "is_balance_empty_after",
            "balance_error_orig",
            "balance_error_dest"
        ]
    ].head()
)


# ==========================================
# 4. FEATURE SELECTION
# ==========================================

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

print("\nSelected features:")
print(X.columns.tolist())

print("\nX shape:", X.shape)
print("y shape:", y.shape)


# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:")
print(X_train.shape)

print("\nTesting data shape:")
print(X_test.shape)

print("\nTraining target distribution:")
print(
    y_train.value_counts(normalize=True) * 100
)

print("\nTesting target distribution:")
print(
    y_test.value_counts(normalize=True) * 100
)


# ==========================================
# 6. FEATURE PREPROCESSING
# ==========================================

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
            OneHotEncoder(
                handle_unknown="ignore"
            ),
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


# Learn preprocessing only from training data
X_train_processed = (
    preprocessor.fit_transform(X_train)
)

# Apply the same preprocessing to test data
X_test_processed = (
    preprocessor.transform(X_test)
)


# ==========================================
# 7. PREPROCESSING CHECK
# ==========================================

print(
    "\nProcessed training shape:",
    X_train_processed.shape
)

print(
    "Processed testing shape:",
    X_test_processed.shape
)

print(
    "\nData preprocessing completed successfully!"
)


# ==========================================
# 8. LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

print(
    "\nStarting Logistic Regression training..."
)

model.fit(
    X_train_processed,
    y_train
)

print(
    "\nLogistic Regression model "
    "trained successfully!"
)


# ==========================================
# 9. LOGISTIC REGRESSION PREDICTIONS
# ==========================================

y_pred = model.predict(
    X_test_processed
)

print(
    "\nFirst 20 Logistic Regression predictions:"
)

print(
    y_pred[:20]
)


# ==========================================
# 10. LOGISTIC REGRESSION EVALUATION
# ==========================================

print(
    "\n=========================================="
)

print(
    "LOGISTIC REGRESSION EVALUATION"
)

print(
    "=========================================="
)

print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        y_pred
    )
)

print(
    "\nConfusion Matrix:"
)

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ==========================================
# 11. RANDOM FOREST TRAINING DATA
# ==========================================

# The complete training dataset contains
# more than 5 million rows.
#
# Random Forest is computationally expensive,
# so we currently use 500,000 rows.

sample_size = 500000

X_train_rf = (
    X_train_processed[:sample_size]
)

y_train_rf = (
    y_train.iloc[:sample_size]
)

print(
    "\n=========================================="
)

print(
    "RANDOM FOREST TRAINING DATA"
)

print(
    "=========================================="
)

print(
    "\nRandom Forest training data shape:"
)

print(
    X_train_rf.shape
)


# ==========================================
# 12. RANDOM FOREST SAMPLE DISTRIBUTION
# ==========================================

print(
    "\nRandom Forest sample target distribution:"
)

print(
    y_train_rf.value_counts()
)

print(
    "\nRandom Forest sample target percentage:"
)

print(
    y_train_rf.value_counts(
        normalize=True
    ) * 100
)


# ==========================================
# 13. RANDOM FOREST MODEL
# ==========================================

# We changed n_estimators from 100 to 20
# because 100 trees was taking too long
# on our large dataset.

rf_model = RandomForestClassifier(
    n_estimators=20,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print(
    "\nStarting Random Forest training..."
)

rf_model.fit(
    X_train_rf,
    y_train_rf
)

print(
    "\nRandom Forest model "
    "trained successfully!"
)


# ==========================================
# 14. RANDOM FOREST PREDICTIONS
# ==========================================

rf_pred = rf_model.predict(
    X_test_processed
)

print(
    "\nFirst 20 Random Forest predictions:"
)

print(
    rf_pred[:20]
)


# ==========================================
# 15. RANDOM FOREST EVALUATION
# ==========================================

print(
    "\n=========================================="
)

print(
    "RANDOM FOREST EVALUATION"
)

print(
    "=========================================="
)

print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        rf_pred
    )
)

print(
    "\nConfusion Matrix:"
)

print(
    confusion_matrix(
        y_test,
        rf_pred
    )
)


# ==========================================
# 16. MODEL COMPARISON
# ==========================================

print(
    "\n=========================================="
)

print(
    "MODEL COMPARISON"
)

print(
    "=========================================="
)

print(
    "\nLogistic Regression:"
)

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)

print(
    "\nRandom Forest:"
)

print(
    classification_report(
        y_test,
        rf_pred,
        digits=4
    )
)

# ==========================================================
# XGBOOST
# ==========================================================

print("\n==========================================")
print("XGBOOST TRAINING")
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

print("\nStarting XGBoost training...")

xgb_model.fit(
    X_train_rf,
    y_train_rf
)

print("\nXGBoost model trained successfully!")

# ==========================================================
# XGBOOST PREDICTION
# ==========================================================

xgb_pred = xgb_model.predict(X_test_processed)

print("\nFirst 20 XGBoost predictions:")
print(xgb_pred[:20])

# ==========================================================
# XGBOOST EVALUATION
# ==========================================================

print("\n==========================================")
print("XGBOOST EVALUATION")
print("==========================================")

print("\nClassification Report:")
print(classification_report(y_test, xgb_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))