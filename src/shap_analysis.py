import pandas as pd
import joblib
import shap


print("==========================================")
print("FINSHIELD-X SHAP EXPLAINABILITY")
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
# LOAD DATA
# ==================================================

print("\nLoading transaction data...")

df = pd.read_csv(
    "data/PS_20174392719_1491204439457_log.csv",
    nrows=500000
)

print("Transaction data loaded!")


# ==================================================
# SELECT A FRAUDULENT TRANSACTION
# ==================================================

fraud_transaction = df[
    df["isFraud"] == 1
].iloc[0]


print("\n==========================================")
print("SELECTED FRAUDULENT TRANSACTION")
print("==========================================")

print(fraud_transaction)


# ==================================================
# FEATURE ENGINEERING
# ==================================================

transaction = pd.DataFrame([
    {
        "step": fraud_transaction["step"],
        "type": fraud_transaction["type"],
        "amount": fraud_transaction["amount"],
        "oldbalanceOrg": fraud_transaction["oldbalanceOrg"],
        "newbalanceOrig": fraud_transaction["newbalanceOrig"],
        "oldbalanceDest": fraud_transaction["oldbalanceDest"],
        "newbalanceDest": fraud_transaction["newbalanceDest"]
    }
])


transaction["orig_balance_change"] = (
    transaction["oldbalanceOrg"]
    -
    transaction["newbalanceOrig"]
)

transaction["dest_balance_change"] = (
    transaction["newbalanceDest"]
    -
    transaction["oldbalanceDest"]
)

transaction["amount_to_orig_balance"] = (
    transaction["amount"]
    /
    (transaction["oldbalanceOrg"] + 1)
)

transaction["is_large_transaction"] = (
    transaction["amount"] > 100000
).astype(int)

transaction["is_balance_empty_after"] = (
    (transaction["newbalanceOrig"] == 0)
    |
    (transaction["newbalanceDest"] == 0)
).astype(int)

transaction["balance_error_orig"] = (
    transaction["oldbalanceOrg"]
    -
    transaction["amount"]
    -
    transaction["newbalanceOrig"]
)

transaction["balance_error_dest"] = (
    transaction["oldbalanceDest"]
    +
    transaction["amount"]
    -
    transaction["newbalanceDest"]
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

transaction = transaction[
    selected_features
]


# ==================================================
# PREPROCESS DATA
# ==================================================

transaction_processed = (
    preprocessor.transform(
        transaction
    )
)


# ==================================================
# CREATE SHAP EXPLAINER
# ==================================================

print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(
    xgb_model
)

print("SHAP explainer created!")


# ==================================================
# CALCULATE SHAP VALUES
# ==================================================

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(
    transaction_processed
)

print("SHAP values calculated!")


# ==================================================
# GET FEATURE NAMES
# ==================================================

feature_names = (
    preprocessor.get_feature_names_out()
)


# ==================================================
# DISPLAY SHAP VALUES
# ==================================================

print("\n==========================================")
print("FEATURE CONTRIBUTIONS")
print("==========================================")


for feature, value in zip(
    feature_names,
    shap_values[0]
):

    print(
        f"{feature}: {value:.6f}"
    )


print("\n==========================================")
print("SHAP ANALYSIS COMPLETE")
print("==========================================")

# ==================================================
# SHAP FEATURE IMPORTANCE
# ==================================================

shap_df = pd.DataFrame({
    "feature": feature_names,
    "shap_value": shap_values[0]
})

# Calculate absolute contribution
shap_df["absolute_impact"] = (
    shap_df["shap_value"].abs()
)

# Sort by strongest impact
shap_df = shap_df.sort_values(
    by="absolute_impact",
    ascending=False
)

print("\n==========================================")
print("TOP SHAP FEATURES")
print("==========================================")

for _, row in shap_df.head(10).iterrows():

    direction = (
        "INCREASED fraud risk"
        if row["shap_value"] > 0
        else "DECREASED fraud risk"
    )

    print(
        f"{row['feature']} -> "
        f"{row['shap_value']:.6f} "
        f"({direction})"
    )