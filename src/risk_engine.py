import pandas as pd
import joblib


print("==========================================")
print("FINSHIELD-X RISK ENGINE")
print("==========================================")

print("\nLoading XGBoost model...")

xgb_model = joblib.load(
    "models/xgboost_fraud_model.pkl"
)

print("XGBoost model loaded successfully!")


print("\nLoading preprocessor...")

preprocessor = joblib.load(
    "models/preprocessor.pkl"
)

print("Preprocessor loaded successfully!")


# ==================================================
# EXAMPLE TRANSACTION
# ==================================================

transaction = {
    "step": 100,
    "type": "TRANSFER",
    "amount": 50000,
    "oldbalanceOrg": 100000,
    "newbalanceOrig": 50000,
    "oldbalanceDest": 20000,
    "newbalanceDest": 70000
}


# ==================================================
# CREATE DATAFRAME
# ==================================================

transaction_df = pd.DataFrame(
    [transaction]
)


# ==================================================
# FEATURE ENGINEERING
# ==================================================

transaction_df["orig_balance_change"] = (
    transaction_df["oldbalanceOrg"]
    -
    transaction_df["newbalanceOrig"]
)

transaction_df["dest_balance_change"] = (
    transaction_df["newbalanceDest"]
    -
    transaction_df["oldbalanceDest"]
)

transaction_df["amount_to_orig_balance"] = (
    transaction_df["amount"]
    /
    (transaction_df["oldbalanceOrg"] + 1)
)


# Temporary threshold for inference
# We will later save this properly
# as a model artifact.

transaction_df["is_large_transaction"] = (
    transaction_df["amount"] > 100000
).astype(int)


transaction_df["is_balance_empty_after"] = (
    (transaction_df["newbalanceOrig"] == 0)
    |
    (transaction_df["newbalanceDest"] == 0)
).astype(int)


transaction_df["balance_error_orig"] = (
    transaction_df["oldbalanceOrg"]
    -
    transaction_df["amount"]
    -
    transaction_df["newbalanceOrig"]
)

transaction_df["balance_error_dest"] = (
    transaction_df["oldbalanceDest"]
    +
    transaction_df["amount"]
    -
    transaction_df["newbalanceDest"]
)


# ==================================================
# SELECT FEATURES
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

transaction_df = transaction_df[
    selected_features
]


# ==================================================
# APPLY PREPROCESSING
# ==================================================

transaction_processed = (
    preprocessor.transform(
        transaction_df
    )
)


# ==================================================
# XGBOOST FRAUD PROBABILITY
# ==================================================

fraud_probability = (
    xgb_model.predict_proba(
        transaction_processed
    )[0][1]
)


print("\n==========================================")
print("XGBOOST FRAUD PREDICTION")
print("==========================================")

print("\nTransaction:")
print(transaction)

print("\nFraud Probability:")

print(
    round(
        fraud_probability,
        4
    )
)


# ==================================================
# DEMO ANOMALY + NETWORK VALUES
# ==================================================

# These are temporary values.
# We will replace them with
# Isolation Forest and Graph Analysis
# outputs next.

anomaly_score = 0.75

network_risk = 0.65


# ==================================================
# ADAPTIVE RISK SCORE
# ==================================================

final_score = (
    fraud_probability * 60
    +
    anomaly_score * 20
    +
    network_risk * 20
)


# ==================================================
# RISK LEVEL
# ==================================================

if final_score < 30:

    risk_level = "LOW"

elif final_score < 70:

    risk_level = "MEDIUM"

else:

    risk_level = "HIGH"


# ==================================================
# DECISION
# ==================================================

if risk_level == "HIGH":

    decision = "REVIEW TRANSACTION"

elif risk_level == "MEDIUM":

    decision = "ADDITIONAL VERIFICATION REQUIRED"

else:

    decision = "LOW RISK"


# ==================================================
# FINAL RESULT
# ==================================================

print("\n==========================================")
print("FINSHIELD-X RISK ASSESSMENT")
print("==========================================")

print("\nFraud Probability:")
print(
    round(
        fraud_probability,
        4
    )
)

print("\nAnomaly Score:")
print(
    anomaly_score
)

print("\nNetwork Risk:")
print(
    network_risk
)

print("\nFinal Risk Score:")
print(
    round(
        final_score,
        2
    )
)

print("\nRisk Level:")
print(
    risk_level
)

print("\nDecision:")
print(
    decision
)

print("\n==========================================")
print("RISK ENGINE COMPLETE")
print("==========================================")