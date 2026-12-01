import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib


# ==========================================================
# 1. LOAD DATA
# ==========================================================

print("Loading dataset...")

df = pd.read_csv(
    "data/PS_20174392719_1491204439457_log.csv"
)

print("\nDataset shape:")
print(df.shape)


# ==========================================================
# 2. SELECT FEATURES
# ==========================================================

features = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

X = df[features].copy()


# ==========================================================
# 3. REMOVE MISSING VALUES
# ==========================================================

X = X.fillna(0)


# ==========================================================
# 4. SCALE FEATURES
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================================================
# 5. TRAIN ISOLATION FOREST
# ==========================================================

print("\n==========================================")
print("ISOLATION FOREST")
print("==========================================")

iso_model = IsolationForest(
    n_estimators=100,
    contamination=0.0013,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

iso_model.fit(X_scaled)
joblib.dump(
    iso_model,
    "models/isolation_forest_model.pkl"
)

joblib.dump(
    scaler,
    "models/anomaly_scaler.pkl"
)

print("\nIsolation Forest model saved successfully!")

print("Isolation Forest trained successfully!")


# ==========================================================
# 6. PREDICT ANOMALIES
# ==========================================================

anomaly_prediction = iso_model.predict(X_scaled)

df["anomaly_prediction"] = anomaly_prediction


# ==========================================================
# 7. CONVERT OUTPUT
# ==========================================================

df["is_anomaly"] = (
    df["anomaly_prediction"] == -1
).astype(int)


# ==========================================================
# 8. ANOMALY SCORE
# ==========================================================

df["anomaly_score"] = -iso_model.score_samples(X_scaled)


# ==========================================================
# 9. DISPLAY RESULTS
# ==========================================================

print("\n==========================================")
print("ANOMALY RESULTS")
print("==========================================")

print("\nNormal transactions:")
print((df["is_anomaly"] == 0).sum())

print("\nAnomalous transactions:")
print((df["is_anomaly"] == 1).sum())

print("\nFirst 10 anomaly results:")

print(
    df[
        [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "isFraud",
            "is_anomaly",
            "anomaly_score"
        ]
    ].head(10)
)