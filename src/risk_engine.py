import pandas as pd
import joblib
import os


print("==========================================")
print("FINSHIELD-X RISK ENGINE")
print("==========================================")


# ==================================================
# LOAD XGBOOST MODEL
# ==================================================

print("\nLoading XGBoost model...")

xgb_model = joblib.load(
    "models/xgboost_fraud_model.pkl"
)

print("XGBoost model loaded successfully!")


# ==================================================
# LOAD PREPROCESSOR
# ==================================================

print("\nLoading preprocessor...")

preprocessor = joblib.load(
    "models/preprocessor.pkl"
)

print("Preprocessor loaded successfully!")


# ==================================================
# LOAD ISOLATION FOREST
# ==================================================

print("\nLoading Isolation Forest model...")

iso_model = joblib.load(
    "models/isolation_forest_model.pkl"
)

anomaly_scaler = joblib.load(
    "models/anomaly_scaler.pkl"
)

print("Isolation Forest model loaded successfully!")

# ==================================================
# LOAD NETWORK RISK DATA
# ==================================================

print("\nLoading network risk data...")

network_file = "data/network_risk_results.csv"

if os.path.exists(network_file):

    network_df = pd.read_csv(
        network_file
    )

    print("Network risk data loaded successfully!")

else:

    network_df = pd.DataFrame()

    print("Network risk data not found!")


# ==================================================
# LOAD A REAL TRANSACTION
# ==================================================

# ==================================================
# LOAD TRANSACTION DATA
# ==================================================

print("\nLoading transaction data...")

sample_df = pd.read_csv(
    "data/PS_20174392719_1491204439457_log.csv",
    nrows=500000
)

print("Transaction data loaded!")


# ==================================================
# FIND A FRAUDULENT TRANSACTION
# ==================================================

fraud_transaction = sample_df[
    sample_df["isFraud"] == 1
].iloc[0]

print("\n==========================================")
print("SELECTED FRAUDULENT TRANSACTION")
print("==========================================")

print(fraud_transaction)

# ==================================================
# CREATE FRAUD TRANSACTION
# ==================================================

transaction = {
    "step": fraud_transaction["step"],
    "type": fraud_transaction["type"],
    "amount": fraud_transaction["amount"],
    "nameOrig": fraud_transaction["nameOrig"],
    "nameDest": fraud_transaction["nameDest"],
    "oldbalanceOrg": fraud_transaction["oldbalanceOrg"],
    "newbalanceOrig": fraud_transaction["newbalanceOrig"],
    "oldbalanceDest": fraud_transaction["oldbalanceDest"],
    "newbalanceDest": fraud_transaction["newbalanceDest"]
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
# SELECT FEATURES FOR XGBOOST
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
# XGBOOST PREPROCESSING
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
# ISOLATION FOREST ANOMALY SCORE
# ==================================================

anomaly_features = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

anomaly_data = transaction_df[
    anomaly_features
]

anomaly_scaled = anomaly_scaler.transform(
    anomaly_data
)

anomaly_score = -iso_model.score_samples(
    anomaly_scaled
)[0]

print("\n==========================================")
print("ISOLATION FOREST")
print("==========================================")

print("\nAnomaly Score:")

print(
    round(
        anomaly_score,
        4
    )
)


# ==================================================
# NETWORK RISK
# ==================================================

# Temporary value.
# This will be replaced with the
# real graph/network risk next.

# ==================================================
# NETWORK RISK
# ==================================================

network_risk = 0.0

if not network_df.empty:

    sender = transaction["nameOrig"]

    matching_account = network_df[
        network_df["account"] == sender
    ]

    if not matching_account.empty:

        raw_network_risk = (
            matching_account[
                "network_risk_signal"
            ].iloc[0]
        )

        max_network_risk = (
            network_df[
                "network_risk_signal"
            ].max()
        )

        if max_network_risk > 0:

            network_risk = (
                raw_network_risk
                /
                max_network_risk
            )

        else:

            network_risk = 0.0

print("\n==========================================")
print("NETWORK RISK")
print("==========================================")

print("\nNetwork Risk:")
print(round(network_risk, 4))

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
# FINAL RISK ASSESSMENT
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
    round(
        anomaly_score,
        4
    )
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