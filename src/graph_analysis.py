import pandas as pd
import networkx as nx


# ==========================================================
# 1. LOAD DATA
# ==========================================================

print("Loading dataset...")

df = pd.read_csv(
    "data/PS_20174392719_1491204439457_log.csv",
    nrows=100000
)

print("\nDataset shape:")
print(df.shape)


# ==========================================================
# 2. CREATE DIRECTED MONEY-FLOW GRAPH
# ==========================================================

print("\n==========================================")
print("CREATING MONEY-FLOW GRAPH")
print("==========================================")

G = nx.DiGraph()

for _, row in df.iterrows():

    source = row["nameOrig"]
    destination = row["nameDest"]
    amount = row["amount"]

    G.add_edge(
        source,
        destination,
        amount=amount
    )

print("\nGraph created successfully!")

print("\nNumber of accounts (nodes):")
print(G.number_of_nodes())

print("\nNumber of money-flow connections (edges):")
print(G.number_of_edges())


# ==========================================================
# 3. CALCULATE NETWORK STATISTICS
# ==========================================================

in_degree = dict(G.in_degree())
out_degree = dict(G.out_degree())

network_df = pd.DataFrame({
    "account": list(G.nodes())
})

network_df["incoming_connections"] = (
    network_df["account"].map(in_degree).fillna(0)
)

network_df["outgoing_connections"] = (
    network_df["account"].map(out_degree).fillna(0)
)


# ==========================================================
# 4. TOTAL MONEY RECEIVED
# ==========================================================

money_received = (
    df.groupby("nameDest")["amount"]
    .sum()
    .reset_index()
)

money_received.columns = [
    "account",
    "total_received"
]

network_df = network_df.merge(
    money_received,
    on="account",
    how="left"
)


# ==========================================================
# 5. TOTAL MONEY SENT
# ==========================================================

money_sent = (
    df.groupby("nameOrig")["amount"]
    .sum()
    .reset_index()
)

money_sent.columns = [
    "account",
    "total_sent"
]

network_df = network_df.merge(
    money_sent,
    on="account",
    how="left"
)

network_df = network_df.fillna(0)


# ==========================================================
# 6. MANY-TO-ONE PATTERN
# ==========================================================

network_df["many_to_one_signal"] = (
    network_df["incoming_connections"] >= 10
).astype(int)


# ==========================================================
# 7. ONE-TO-MANY PATTERN
# ==========================================================

network_df["one_to_many_signal"] = (
    network_df["outgoing_connections"] >= 10
).astype(int)


# ==========================================================
# 8. HIGH NETWORK ACTIVITY
# ==========================================================

network_df["network_activity"] = (
    network_df["incoming_connections"]
    +
    network_df["outgoing_connections"]
)


# ==========================================================
# 9. NETWORK RISK SIGNAL
# ==========================================================

network_df["network_risk_signal"] = (
    network_df["incoming_connections"] * 0.4
    +
    network_df["outgoing_connections"] * 0.2
    +
    network_df["many_to_one_signal"] * 10
    +
    network_df["one_to_many_signal"] * 10
)


# ==========================================================
# 10. DISPLAY MANY-TO-ONE ACCOUNTS
# ==========================================================

print("\n==========================================")
print("MANY-TO-ONE ACCOUNTS")
print("==========================================")

many_to_one = network_df[
    network_df["many_to_one_signal"] == 1
].sort_values(
    by="incoming_connections",
    ascending=False
).head(10)

print(
    many_to_one[
        [
            "account",
            "incoming_connections",
            "outgoing_connections",
            "total_received",
            "total_sent"
        ]
    ]
)


# ==========================================================
# 11. DISPLAY ONE-TO-MANY ACCOUNTS
# ==========================================================

print("\n==========================================")
print("ONE-TO-MANY ACCOUNTS")
print("==========================================")

one_to_many = network_df[
    network_df["one_to_many_signal"] == 1
].sort_values(
    by="outgoing_connections",
    ascending=False
).head(10)

print(
    one_to_many[
        [
            "account",
            "incoming_connections",
            "outgoing_connections",
            "total_received",
            "total_sent"
        ]
    ]
)


# ==========================================================
# 12. TOP NETWORK RISK ACCOUNTS
# ==========================================================

print("\n==========================================")
print("TOP NETWORK RISK ACCOUNTS")
print("==========================================")

top_risk = network_df.sort_values(
    by="network_risk_signal",
    ascending=False
).head(10)

print(
    top_risk[
        [
            "account",
            "incoming_connections",
            "outgoing_connections",
            "total_received",
            "total_sent",
            "many_to_one_signal",
            "one_to_many_signal",
            "network_risk_signal"
        ]
    ]
)


# ==========================================================
# 13. SAVE RESULTS
# ==========================================================

network_df.to_csv(
    "data/network_risk_results.csv",
    index=False
)

print("\n==========================================")
print("NETWORK ANALYSIS COMPLETE")
print("==========================================")

print("\nResults saved to:")
print("data/network_risk_results.csv")