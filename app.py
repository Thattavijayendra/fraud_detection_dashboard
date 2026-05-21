
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #2d5a8e);
        border-radius: 12px; padding: 16px 20px;
        color: white; text-align: center; margin: 4px;
    }
    .metric-label  { font-size: 13px; opacity: 0.8; margin-bottom: 4px; }
    .metric-value  { font-size: 28px; font-weight: 700; }
    .metric-sub    { font-size: 12px; opacity: 0.7; margin-top: 4px; }
    .tier-critical { color: #e74c3c; font-weight: bold; }
    .tier-suspect  { color: #f39c12; font-weight: bold; }
    .tier-clear    { color: #27ae60; font-weight: bold; }
    .section-header { font-size: 20px; font-weight: 600;
                       border-left: 4px solid #3498db; padding-left: 10px; margin: 12px 0; }
</style>
""", unsafe_allow_html=True)

# ── Load data & model ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open("model.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None


@st.cache_resource
def load_feature_columns():
    try:
        with open("feature_columns.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None


@st.cache_data
def load_data():
    try:
        df = pd.read_csv("test_predictions.csv")
        df["TransactionID"] = df["TransactionID"].astype(str)
        return df
    except FileNotFoundError:
        # ── Demo mode: generate synthetic data when CSVs not yet created ───────
        np.random.seed(42)
        n = 20_000
        probs = np.concatenate([
            np.random.beta(1, 30, int(n * 0.90)),   # mostly legit
            np.random.beta(8, 2,  int(n * 0.035)),  # fraud
            np.random.uniform(0.3, 0.75, int(n * 0.065)),  # borderline
        ])
        probs = probs[:n]

        def risk_tier(p):
            if   p >= 0.75: return "Critical Risk"
            elif p >= 0.40: return "Suspicious"
            else:           return "Clear"

        df = pd.DataFrame({
            "TransactionID"    : np.arange(3_000_000, 3_000_000 + n).astype(str),
            "TransactionAmt"   : np.random.lognormal(3.5, 1.5, n).clip(1, 20_000),
            "HourOfDay"        : np.random.randint(0, 24, n),
            "isFraud"          : (probs > 0.5).astype(int),
            "FraudProbability" : probs,
            "RiskTier"         : [risk_tier(p) for p in probs],
            "DeviceType"       : np.random.choice(["desktop", "mobile", "unknown"], n,
                                                   p=[0.6, 0.35, 0.05]),
        })
        st.info("⚠️ **Demo mode** — showing synthetic data. "
                "Place `test_predictions.csv` in the dashboard folder for real data.")
        return df




model = load_model()
feature_columns = load_feature_columns()
df = load_data()



# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/clouds/100/000000/security-shield-green.png", width=80)
st.sidebar.title("🛡️ Fraud Ops")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", ["📊 Overview", "🔍 Transaction Explorer", "🧠 SHAP Explainer"])
st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")

# Amount range slider
amt_min, amt_max = float(df["TransactionAmt"].min()), float(df["TransactionAmt"].max())
amt_range = st.sidebar.slider("Transaction Amount ($)", amt_min, min(amt_max, 20000.0),
                               (amt_min, min(amt_max, 20000.0)))

# Risk tier filter
risk_options = ["Critical Risk", "Suspicious", "Clear"]
risk_filter  = st.sidebar.multiselect("Risk Tiers", risk_options, default=risk_options)

# Hour filter
hour_range = st.sidebar.slider("Hour of Day", 0, 23, (0, 23))

# Apply filters
fdf = df[
    df["TransactionAmt"].between(*amt_range) &
    df["RiskTier"].isin(risk_filter) &
    df["HourOfDay"].between(*hour_range)
].copy()

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(fdf):,}** / {len(df):,} transactions")

TIER_COLORS = {
    "Critical Risk": "#e74c3c",
    "Suspicious"   : "#f39c12",
    "Clear"        : "#27ae60",
}

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.title("🛡️ Fraud Detection — Operations Dashboard")
    st.markdown(f"*Live view — {len(fdf):,} transactions matching current filters*")
    st.markdown("---")

    # KPI Cards
    total        = len(fdf)
    fraud_cnt    = int(fdf["isFraud"].sum())
    detection_rt = fraud_cnt / total * 100 if total else 0
    avg_fraud_amt = fdf[fdf["isFraud"] == 1]["TransactionAmt"].mean() if fraud_cnt > 0 else 0
    critical_cnt  = int((fdf["RiskTier"] == "Critical Risk").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Transactions", f"{total:,}")
    with c2:
        st.metric("Confirmed Frauds",   f"{fraud_cnt:,}", delta=f"{detection_rt:.2f}%")
    with c3:
        st.metric("Detection Rate",     f"{detection_rt:.2f}%")
    with c4:
        st.metric("Avg Fraud Amount",   f"${avg_fraud_amt:,.2f}")
    with c5:
        st.metric("Critical Risk",      f"{critical_cnt:,}", delta_color="inverse")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    # Donut
    with col_l:
        tier_counts = fdf["RiskTier"].value_counts().reset_index()
        tier_counts.columns = ["Risk Tier", "Count"]
        fig_donut = px.pie(
            tier_counts, values="Count", names="Risk Tier",
            color="Risk Tier", color_discrete_map=TIER_COLORS,
            title="Risk Tier Distribution", hole=0.45,
            height=450
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label")
        fig_donut.update_layout(showlegend=False, title_x=0.5)
        st.plotly_chart(fig_donut, use_container_width=True)

    # Fraud rate by hour
    with col_r:
        hour_df = (fdf.groupby("HourOfDay")["isFraud"]
                   .mean().reset_index()
                   .rename(columns={"isFraud": "Fraud Rate"}))
        hour_df["Fraud Rate"] *= 100
        avg_rate = hour_df["Fraud Rate"].mean()
        hour_df["Color"] = hour_df["Fraud Rate"].apply(
            lambda x: "#e74c3c" if x > avg_rate else "#3498db"
        )
        fig_hour = go.Figure(go.Bar(
            x=hour_df["HourOfDay"], y=hour_df["Fraud Rate"],
            marker_color=hour_df["Color"],
            hovertemplate="Hour %{x}:00 — Fraud Rate: %{y:.2f}%<extra></extra>"
        ))
        fig_hour.add_hline(y=avg_rate, line_dash="dash", line_color="orange",
                           annotation_text=f"Avg {avg_rate:.2f}%")
        fig_hour.update_layout(
            title="Fraud Rate by Hour of Day", title_x=0.5,
            xaxis_title="Hour (24h)", yaxis_title="Fraud Rate (%)",
            height=400
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    # Amount distribution
    # fig_hist = px.histogram(
    #     fdf, x="TransactionAmt", color="RiskTier",
    #     color_discrete_map=TIER_COLORS,
    #     log_x=True, barmode="overlay", opacity=0.65,
    #     title="Transaction Amount Distribution by Risk Tier (Log Scale)",
    #     labels={"TransactionAmt": "Transaction Amount ($)", "count": "Frequency"},
    #     height=370
    # )
    # fig_hist.update_layout(title_x=0.5)
    # st.plotly_chart(fig_hist, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Transaction Explorer
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Transaction Explorer":
    st.title("🔍 Transaction Explorer")
    st.markdown("Search individual transactions or browse the filtered table.")
    st.markdown("---")

    # ── Single-ID lookup ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Live Risk Score Lookup</p>', unsafe_allow_html=True)
    search_id = st.text_input("Enter TransactionID", placeholder="e.g. 3000042")

    if search_id:
        result = df[df["TransactionID"] == search_id.strip()]
        if len(result) > 0:
            row = result.iloc[0]
            tier_class = ("tier-critical" if "Critical Risk" in row["RiskTier"]
                          else "tier-suspect" if "Suspicious" in row["RiskTier"]
                          else "tier-clear")
            st.success(f"Transaction **{search_id}** found")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Fraud Probability",  f"{row['FraudProbability']:.4f}")
            m2.metric("Risk Tier",          row["RiskTier"])
            m3.metric("Transaction Amount", f"${row['TransactionAmt']:.2f}")
            m4.metric("Actual Label",       "🚨 FRAUD" if row["isFraud"] else "✅ Legit")
            st.dataframe(result, use_container_width=True)

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode  = "gauge+number+delta",
                value = float(row["FraudProbability"]) * 100,
                title = {"text": "Fraud Risk Score (%)", "font": {"size": 18}},
                delta = {"reference": 50},
                gauge = {
                    "axis"  : {"range": [0, 100], "tickwidth": 1},
                    "bar"   : {"color": "#e74c3c"},
                    "steps" : [
                        {"range": [0,  40], "color": "#d5f5e3"},
                        {"range": [40, 75], "color": "#fdebd0"},
                        {"range": [75, 100],"color": "#fadbd8"},
                    ],
                    "threshold": {"line": {"color": "red", "width": 4}, "value": 75},
                },
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)
        else:
            st.error(f"TransactionID **{search_id}** not found in the dataset.")

    # ── Browse table ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<p class="section-header">Filtered Transactions</p>', unsafe_allow_html=True)
    display_cols = [c for c in ["TransactionID", "TransactionAmt", "HourOfDay",
                                 "FraudProbability", "RiskTier", "isFraud"]
                    if c in fdf.columns]
    st.dataframe(
        fdf[display_cols]
          .sort_values("FraudProbability", ascending=False)
          .reset_index(drop=True),
        use_container_width=True, height=400
    )
    st.caption(f"{len(fdf):,} transactions | sorted by fraud probability descending")

    # ── Interactive scatter ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<p class="section-header">TransactionAmt vs Hour of Day</p>', unsafe_allow_html=True)
    sample_n   = min(8000, len(fdf))
    scatter_df = fdf.sample(sample_n, random_state=42).copy() if len(fdf) > sample_n else fdf.copy()

    fig_scatter = px.scatter(
        scatter_df, x="HourOfDay", y="TransactionAmt",
        color="FraudProbability", color_continuous_scale="RdYlGn_r",
        symbol="isFraud",
        symbol_map={0: "circle", 1: "x"},
        log_y=True, opacity=0.55, height=500,
        labels={"HourOfDay"        : "Hour of Day",
                "TransactionAmt"   : "Transaction Amount ($, log scale)",
                "FraudProbability" : "Fraud Probability"},
        title=f"Transaction Amount vs Hour of Day — {sample_n:,} samples (⊕ = Fraud)"
    )
    fig_scatter.update_traces(marker=dict(size=6))
    fig_scatter.update_layout(title_x=0.5)
    st.plotly_chart(fig_scatter, use_container_width=True)



# PAGE 3 — SHAP Explainer
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🧠 SHAP Explainer":

    st.title("🧠 SHAP Explainer")

    st.markdown(
        "Enter a **TransactionID** to see *why* the model assigned that fraud score."
    )

    st.markdown("---")

    txn_id = st.text_input(
        "Enter TransactionID",
        placeholder="e.g. 3000042"
    )

    if txn_id:

        result = df[
            df["TransactionID"] == txn_id.strip()
        ]

        if len(result) == 0:

            st.error(
                f"TransactionID **{txn_id}** not found."
            )

        elif model is None:

            st.warning(
                "Model file `model.pkl` not found."
            )

        else:

            row = result.iloc[0]

            # ─────────────────────────────────────────────
            # RISK BANNER
            # ─────────────────────────────────────────────
            if "Critical" in row["RiskTier"]:

                st.error(
                    f"🚨 Critical Risk — "
                    f"Fraud probability: "
                    f"{row['FraudProbability']*100:.1f}%"
                )

            elif "Suspicious" in row["RiskTier"]:

                st.warning(
                    f"🟡 Suspicious — "
                    f"Fraud probability: "
                    f"{row['FraudProbability']*100:.1f}%"
                )

            else:

                st.success(
                    f"✅ Clear — "
                    f"Fraud probability: "
                    f"{row['FraudProbability']*100:.1f}%"
                )

            # ─────────────────────────────────────────────
            # METRICS
            # ─────────────────────────────────────────────
            col_a, col_b, col_c = st.columns(3)

            col_a.metric(
                "Fraud Probability",
                f"{row['FraudProbability']:.4f}"
            )

            col_b.metric(
                "Transaction Amount",
                f"${row['TransactionAmt']:.2f}"
            )

            col_c.metric(
                "Actual Label",
                "🚨 FRAUD"
                if row["isFraud"]
                else "✅ Legit"
            )

            st.markdown("---")

            # ─────────────────────────────────────────────
            # PREPARE INPUT DATA
            # ─────────────────────────────────────────────
            exclude_cols = [
                "TransactionID",
                "isFraud",
                "FraudProbability",
                "RiskTier"
            ]

            # Remove non-feature columns
            input_df = result.drop(
                columns=[
                    c for c in exclude_cols
                    if c in result.columns
                ]
            )

            # One-hot encode categorical columns
            input_df = pd.get_dummies(input_df)

            # Add missing columns expected by model
            missing_cols = (
                set(feature_columns)
                - set(input_df.columns)
            )

            for col in missing_cols:
                input_df[col] = 0

            # Remove unexpected columns
            extra_cols = (
                set(input_df.columns)
                - set(feature_columns)
            )

            if extra_cols:

                input_df = input_df.drop(
                    columns=list(extra_cols)
                )

            # Match exact training column order
            input_df = input_df[
                feature_columns
            ]

            # Debugging info
            st.write(
                "Expected feature count:",
                len(feature_columns)
            )

            st.write(
                "Received feature count:",
                input_df.shape[1]
            )

            # ─────────────────────────────────────────────
            # COMPUTE SHAP VALUES
            # ─────────────────────────────────────────────
            with st.spinner("Computing SHAP values…"):

                try:

                    explainer = shap.TreeExplainer(model)

                    shap_vals = explainer.shap_values(
                        input_df
                    )

                    if isinstance(shap_vals, list):

                        sv = shap_vals[1][0]

                        base_val = (
                            explainer.expected_value[1]
                        )

                    else:

                        sv = shap_vals[0]

                        base_val = (
                            explainer.expected_value
                        )

                    # Sort by SHAP importance
                    feat_shap = sorted(
                        zip(feature_columns, sv),
                        key=lambda x: abs(x[1]),
                        reverse=True
                    )[:15]

                    names = [f[0] for f in feat_shap]

                    values = [f[1] for f in feat_shap]

                    colors = [
                        "#e74c3c"
                        if v > 0
                        else "#27ae60"
                        for v in values
                    ]

                    # ─────────────────────────────────
                    # SHAP BAR CHART
                    # ─────────────────────────────────
                    fig, ax = plt.subplots(
                        figsize=(10, 5)
                    )

                    ax.barh(
                        names[::-1],
                        values[::-1],
                        color=colors[::-1],
                        edgecolor="white"
                    )

                    ax.axvline(
                        0,
                        color="black",
                        lw=0.8
                    )

                    ax.set_xlabel(
                        "SHAP Value"
                    )

                    ax.set_title(
                        f"SHAP Explanation — Transaction {txn_id}"
                    )

                    ax.grid(
                        True,
                        axis="x",
                        alpha=0.3
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close()

                    # ─────────────────────────────────
                    # PLAIN ENGLISH REASONING
                    # ─────────────────────────────────
                    st.markdown("---")

                    st.markdown(
                        "### 📝 Plain-English Reasoning"
                    )

                    positive = [
                        (n, v)
                        for n, v in feat_shap
                        if v > 0
                    ][:5]

                    negative = [
                        (n, v)
                        for n, v in feat_shap
                        if v < 0
                    ][:5]

                    st.markdown(
                        f"> Base probability: `{base_val:.3f}`  \n"
                        f"> Final fraud probability: "
                        f"`{row['FraudProbability']:.4f}`"
                    )

                    # Positive features
                    if positive:

                        st.markdown(
                            "#### 🔴 Features increasing fraud risk:"
                        )

                        for name, val in positive:

                            feat_val = (
                                input_df[name].values[0]
                                if name in input_df.columns
                                else "N/A"
                            )

                            st.markdown(
                                f"- **{name}** = `{feat_val}` "
                                f"→ increases risk by "
                                f"`+{val:.4f}`"
                            )

                    # Negative features
                    if negative:

                        st.markdown(
                            "#### 🟢 Features decreasing fraud risk:"
                        )

                        for name, val in negative:

                            feat_val = (
                                input_df[name].values[0]
                                if name in input_df.columns
                                else "N/A"
                            )

                            st.markdown(
                                f"- **{name}** = `{feat_val}` "
                                f"→ decreases risk by "
                                f"`{val:.4f}`"
                            )

                    # ─────────────────────────────────
                    # RECOMMENDATIONS
                    # ─────────────────────────────────
                    st.markdown("---")

                    if row["RiskTier"] == "Critical Risk":

                        st.error(
                            "🚫 Recommended action: "
                            "Block transaction immediately."
                        )

                    elif row["RiskTier"] == "Suspicious":

                        st.warning(
                            "📱 Recommended action: "
                            "Trigger OTP verification."
                        )

                    else:

                        st.success(
                            "✅ Recommended action: "
                            "Approve transaction."
                        )

                except Exception as e:

                    st.error(
                        f"SHAP computation error: {e}"
                    )

                    st.info(
                        "Possible causes:\n"
                        "- feature_columns.pkl missing\n"
                        "- model trained on different features\n"
                        "- preprocessing mismatch"
                    )

    else:

        st.info(
            "💡 Try one of these Transaction IDs:"
        )

        sample_ids = (
            fdf.sort_values(
                "FraudProbability",
                ascending=False
            )["TransactionID"]
            .head(5)
            .tolist()
        )

        st.code(
            "  ".join(sample_ids)
        )