import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="FraudStream | Intelligence Dashboard",
    page_icon="🛡️",
    layout="wide"
)

BASE = Path(__file__).parent / "data"

def load_json(name):
    with open(BASE / name) as f:
        return json.load(f)

def load_csv(name):
    return pd.read_csv(BASE / name)

summary = load_json("dataset_summary.json")
model = load_json("model_metrics.json")
graph = load_json("graph_metrics.json")

fraud_type = load_csv("fraud_by_type.csv")
trend = load_csv("fraud_trend.csv")
amount = load_csv("amount_distribution.csv")
confusion = load_csv("confusion_matrix.csv")
importance = load_csv("feature_importance.csv")

# Theme
st.markdown("""
<style>
.stApp {
    background: #f5f7fa;
    color: #263445;
}
[data-testid="stHeader"] {
    background: #f5f7fa;
}
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e1e6ed;
    padding: 18px;
    border-radius: 9px;
    box-shadow: none;
}
[data-testid="stMetricLabel"] {
    color: #64748b;
}
[data-testid="stMetricValue"] {
    color: #172b4d;
}
h1, h2, h3 {
    color: #172b4d;
}
p, label, .stMarkdown {
    color: #334155;
}
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e1e6ed;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("🛡️ FraudStream Intelligence")
st.caption("Distributed Fraud Analytics • Apache Spark • MLlib • GraphX")

st.markdown("---")

# Sidebar
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Explore dashboard",
    [
        "Executive Overview",
        "Fraud Analytics",
        "Transaction Intelligence",
        "Model Performance",
        "Feature Importance",
        "GraphX Network"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Dataset: PaySim")
st.sidebar.caption("Processing: Apache Spark 3.5.6")
st.sidebar.caption("Model: Weighted Random Forest")

# Global KPIs
def show_kpis():
    cols = st.columns(4)
    metrics = [
        ("Total Transactions", f'{summary["total_transactions"]:,}'),
        ("Fraud Transactions", f'{summary["fraud_transactions"]:,}'),
        ("Fraud Rate", f'{summary["fraud_rate_percent"]:.4f}%'),
        ("Average Amount", f'{summary["average_transaction_amount"]:,.2f}')
    ]

    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

# Executive Overview
if section == "Executive Overview":
    st.header("Executive Overview")
    show_kpis()

    st.markdown("### Transaction and Fraud Activity")

    c1, c2 = st.columns(2)

    with c1:
        fig = px.bar(
            fraud_type,
            x="transaction_type",
            y="transaction_count",
            color="transaction_type",
            title="Transaction Volume by Type",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            fraud_type,
            x="transaction_type",
            y="fraud_count",
            color="fraud_count",
            title="Fraud Transactions by Type",
            template="plotly_white",
            color_continuous_scale="Reds"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Fraud Trend")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend["time_step"],
        y=trend["fraud_count"],
        mode="lines",
        name="Fraud transactions",
        line=dict(width=2)
    ))
    fig.update_layout(
        title="Fraud Transactions Across Time Steps",
        template="plotly_white",
        xaxis_title="Time Step",
        yaxis_title="Fraud Count"
    )
    st.plotly_chart(fig, use_container_width=True)

# Fraud Analytics
elif section == "Fraud Analytics":
    st.header("Fraud Analytics")
    show_kpis()

    c1, c2 = st.columns(2)

    with c1:
        fig = px.bar(
            fraud_type,
            x="transaction_type",
            y="fraud_rate_percent",
            title="Fraud Rate by Transaction Type",
            template="plotly_white",
            color="fraud_rate_percent",
            color_continuous_scale="Reds"
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            fraud_type,
            x="transaction_type",
            y="fraud_count",
            title="Fraud Count by Transaction Type",
            template="plotly_white",
            color="fraud_count",
            color_continuous_scale="Reds"
        )
        st.plotly_chart(fig, use_container_width=True)

    fig = px.line(
        trend,
        x="time_step",
        y="fraud_count",
        title="Fraud Activity Over Time",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fraud Breakdown")
    st.dataframe(fraud_type, use_container_width=True)

# Transaction Intelligence
elif section == "Transaction Intelligence":
    st.header("Transaction Intelligence")
    show_kpis()

    fig = px.bar(
        amount,
        x="amount_band",
        y="transaction_count",
        color="amount_band",
        title="Transaction Amount Distribution",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        amount,
        x="amount_band",
        y="fraud_count",
        color="fraud_count",
        title="Fraud Count Across Amount Bands",
        template="plotly_white",
        color_continuous_scale="Reds"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Amount Band Statistics")
    st.dataframe(amount, use_container_width=True)

# Model Performance
elif section == "Model Performance":
    st.header("Model Performance")
    st.caption("Chronological 80/20 evaluation using the weighted Random Forest.")

    cols = st.columns(5)
    for col, (label, key) in zip(
        cols,
        [
            ("PR-AUC", "PR_AUC"),
            ("ROC-AUC", "ROC_AUC"),
            ("Precision", "Precision"),
            ("Recall", "Recall"),
            ("F1 Score", "F1_Score")
        ]
    ):
        col.metric(label, f'{model[key]:.4f}')

    st.markdown("### Training Configuration")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training Rows", f'{model["Train_Rows"]:,}')
    c2.metric("Testing Rows", f'{model["Test_Rows"]:,}')
    c3.metric("Random Forest Trees", model["Trees"])

    st.markdown("### Confusion Matrix")

    matrix = confusion.pivot(
        index="is_fraud",
        columns="prediction",
        values="count"
    ).fillna(0)

    matrix.index = ["Legitimate", "Fraud"]
    matrix.columns = ["Predicted Legitimate", "Predicted Fraud"]

    fig = px.imshow(
        matrix,
        text_auto=".0f",
        color_continuous_scale="Blues",
        title="Actual vs Predicted Transactions",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(matrix, use_container_width=True)

    st.warning(
        "These results are from a synthetic PaySim dataset. "
        "Near-perfect scores require further leakage/feature-ablation "
        "checks and should not be interpreted as real-world performance."
    )

# Feature Importance
elif section == "Feature Importance":
    st.header("Model Feature Importance")

    fig = px.bar(
        importance.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Random Forest Feature Importance",
        template="plotly_white",
        color="importance",
        color_continuous_scale="Teal"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        importance.sort_values("importance", ascending=False),
        use_container_width=True
    )

    st.info(
        "Feature importance measures model reliance, not causal influence. "
        "The strong origin_error contribution should be investigated "
        "through feature-ablation experiments."
    )

# GraphX Network
elif section == "GraphX Network":
    st.header("GraphX Transaction Network")
    st.caption("Account-to-account transaction graph built using Scala GraphX.")

    cols = st.columns(4)
    graph_cards = [
        ("Account Vertices", graph["vertices"]),
        ("Transaction Edges", graph["edges"]),
        ("Fraud Edges", graph["fraud_edges"]),
        ("Fraud-Involved Accounts", graph["accounts_involved_in_fraud"])
    ]

    for col, (label, value) in zip(cols, graph_cards):
        col.metric(label, f"{value:,}")

    st.markdown("### Network Composition")

    c1, c2 = st.columns(2)

    with c1:
        fig = go.Figure(data=[go.Pie(
            labels=["Fraud Edges", "Other Edges"],
            values=[
                graph["fraud_edges"],
                graph["edges"] - graph["fraud_edges"]
            ],
            hole=0.65
        )])
        fig.update_layout(
            title="Fraud vs Non-Fraud Network Edges",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure(data=[go.Bar(
            x=["All Accounts", "Fraud-Involved Accounts"],
            y=[graph["vertices"], graph["accounts_involved_in_fraud"]]
        )])
        fig.update_layout(
            title="Account Participation",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "PageRank was computed for three iterations, but its top scores "
        "were nearly identical. It is therefore not presented as a "
        "meaningful account-risk ranking."
    )

    st.markdown("### Graph Interpretation")
    st.write(
        "The network represents accounts as vertices and transfers or "
        "cash-outs as directed edges. Fraud edges identify transactions "
        "labelled as fraudulent in the PaySim dataset. Accounts involved "
        "in fraud are participants in those edges, not confirmed criminal identities."
    )

st.markdown("---")
st.caption(
    "FraudStream | Built with Python, Apache Spark, Scala GraphX, "
    "Spark MLlib and Streamlit"
)
