import pandas as pd


# ==========================================================
# ADAPTIVE RISK ENGINE
# ==========================================================

print("Starting FinShield-X Risk Engine...")


# ==========================================================
# 1. LOAD NETWORK RISK RESULTS
# ==========================================================

network_df = pd.read_csv(
    "data/network_risk_results.csv"
)

print("\nNetwork risk data loaded successfully!")


# ==========================================================
# 2. NORMALIZE NETWORK RISK
# ==========================================================

network_max = network_df["network_risk_signal"].max()

if network_max > 0:
    network_df["network_risk_normalized"] = (
        network_df["network_risk_signal"] / network_max
    )
else:
    network_df["network_risk_normalized"] = 0


# ==========================================================
# 3. CREATE DEMO TRANSACTION
# ==========================================================

transaction = {
    "fraud_probability": 0.82,
    "anomaly_score": 0.75,
    "network_risk": 0.65
}


# ==========================================================
# 4. EXTRACT SIGNALS
# ==========================================================

fraud_probability = transaction["fraud_probability"]
anomaly_score = transaction["anomaly_score"]
network_risk = transaction["network_risk"]


# ==========================================================
# 5. CALCULATE FINAL RISK SCORE
# ==========================================================

final_score = (
    fraud_probability * 60
    +
    anomaly_score * 20
    +
    network_risk * 20
)


# ==========================================================
# 6. DETERMINE RISK LEVEL
# ==========================================================

if final_score < 30:
    risk_level = "LOW"

elif final_score < 70:
    risk_level = "MEDIUM"

else:
    risk_level = "HIGH"


# ==========================================================
# 7. DISPLAY RESULT
# ==========================================================

print("\n==========================================")
print("FINSHIELD-X RISK ASSESSMENT")
print("==========================================")

print("\nFraud Probability:")
print(fraud_probability)

print("\nAnomaly Score:")
print(anomaly_score)

print("\nNetwork Risk:")
print(network_risk)

print("\nFinal Risk Score:")
print(round(final_score, 2))

print("\nRisk Level:")
print(risk_level)


# ==========================================================
# 8. FINAL DECISION
# ==========================================================

if risk_level == "HIGH":

    decision = "REVIEW TRANSACTION"

elif risk_level == "MEDIUM":

    decision = "ADDITIONAL VERIFICATION REQUIRED"

else:

    decision = "LOW RISK"

print("\nDecision:")
print(decision)