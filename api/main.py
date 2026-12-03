from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd


# ============================================================
# 1. CREATE FASTAPI APP
# ============================================================

app = FastAPI(
    title="FinShield-X Risk API",
    description="AI-based financial fraud and suspicious transaction risk API",
    version="1.0"
)


# ============================================================
# 2. LOAD ML MODELS
# ============================================================

# XGBoost fraud detection model
xgb_model = joblib.load(
    "models/xgboost_fraud_model.pkl"
)

# Preprocessor used during XGBoost training
preprocessor = joblib.load(
    "models/preprocessor.pkl"
)

# Isolation Forest anomaly detection model
iso_model = joblib.load(
    "models/isolation_forest_model.pkl"
)

# Scaler used during Isolation Forest training
anomaly_scaler = joblib.load(
    "models/anomaly_scaler.pkl"
)

print("XGBoost model loaded successfully!")
print("Isolation Forest model loaded successfully!")


# ============================================================
# 3. LOAD NETWORK RISK DATA
# ============================================================

network_risk_df = pd.read_csv(
    "data/network_risk_results.csv"
)

print("Network risk data loaded successfully!")


# ============================================================
# 4. TRANSACTION INPUT FORMAT
# ============================================================

class Transaction(BaseModel):

    step: int

    type: str

    amount: float

    nameOrig: str

    nameDest: str

    oldbalanceOrg: float

    newbalanceOrig: float

    oldbalanceDest: float

    newbalanceDest: float


# ============================================================
# 5. HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "FinShield-X Risk API is running"
    }


# ============================================================
# 6. PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
def predict(transaction: Transaction):

    # ========================================================
    # STEP 1 — CREATE DATAFRAME
    # ========================================================

    transaction_df = pd.DataFrame([
        {
            "step": transaction.step,
            "type": transaction.type,
            "amount": transaction.amount,

            "oldbalanceOrg": transaction.oldbalanceOrg,
            "newbalanceOrig": transaction.newbalanceOrig,

            "oldbalanceDest": transaction.oldbalanceDest,
            "newbalanceDest": transaction.newbalanceDest
        }
    ])


    # ========================================================
    # STEP 2 — FEATURE ENGINEERING
    # ========================================================

    # Original account balance change
    transaction_df["orig_balance_change"] = (
        transaction_df["oldbalanceOrg"]
        - transaction_df["newbalanceOrig"]
    )

    # Destination account balance change
    transaction_df["dest_balance_change"] = (
        transaction_df["newbalanceDest"]
        - transaction_df["oldbalanceDest"]
    )

    # Transaction amount compared with original balance
    transaction_df["amount_to_orig_balance"] = (
        transaction_df["amount"]
        / (transaction_df["oldbalanceOrg"] + 1)
    )

    # Large transaction indicator
    transaction_df["is_large_transaction"] = (
        transaction_df["amount"] > 100000
    ).astype(int)

    # Check whether account becomes empty
    transaction_df["is_balance_empty_after"] = (
        (transaction_df["newbalanceOrig"] == 0)
        |
        (transaction_df["newbalanceDest"] == 0)
    ).astype(int)

    # Original balance consistency check
    transaction_df["balance_error_orig"] = (
        transaction_df["oldbalanceOrg"]
        - transaction_df["amount"]
        - transaction_df["newbalanceOrig"]
    )

    # Destination balance consistency check
    transaction_df["balance_error_dest"] = (
        transaction_df["oldbalanceDest"]
        + transaction_df["amount"]
        - transaction_df["newbalanceDest"]
    )


    # ========================================================
    # STEP 3 — SELECT FEATURES FOR XGBOOST
    # ========================================================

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


    # ========================================================
    # MODEL 1 — XGBOOST FRAUD DETECTION
    # ========================================================

    transaction_processed = preprocessor.transform(
        transaction_df
    )

    fraud_probability = (
        xgb_model.predict_proba(
            transaction_processed
        )[0][1]
    )


    # ========================================================
    # MODEL 2 — ISOLATION FOREST
    # ========================================================

    anomaly_features = transaction_df[
        [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest"
        ]
    ]

    # Scale anomaly features
    anomaly_scaled = anomaly_scaler.transform(
        anomaly_features
    )

    # Calculate anomaly score
    anomaly_score = (
        -iso_model.score_samples(
            anomaly_scaled
        )[0]
    )


    # ========================================================
    # MODEL 3 — NETWORK RISK
    # ========================================================

    # Get source account from API transaction
    source_account = transaction.nameOrig

    # Search for this account in network risk CSV
    #
    # IMPORTANT:
    # CSV uses column name "account"
    # API transaction uses field "nameOrig"
    network_match = network_risk_df[
        network_risk_df["account"] == source_account
    ]

    # If account exists in graph analysis results
    if not network_match.empty:

        network_risk = float(
            network_match.iloc[0][
                "network_risk_signal"
            ]
        )

    else:

        # Account not found
        network_risk = 0.0


    # ========================================================
    # FINAL RESPONSE
    # ========================================================

    return {

        "fraud_probability": round(
            float(fraud_probability),
            4
        ),

        "anomaly_score": round(
            float(anomaly_score),
            4
        ),

        "network_risk": round(
            float(network_risk),
            4
        )
    }