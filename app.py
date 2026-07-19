"""
Customer Churn Prediction - Streamlit App
Tabs: Overview | Risk Factors | Live Predictor | Business Impact Calculator
Design system: navy / teal, IBM Plex Sans + IBM Plex Mono
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Churn Intelligence | Telco", page_icon="📉", layout="wide")

# ---------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------
NAVY = "#0B2540"
NAVY_LIGHT = "#123659"
TEAL = "#0F9B8E"
TEAL_SOFT = "#E4F5F3"
BG = "#F5F7FA"
CARD = "#FFFFFF"
TEXT = "#1A2733"
MUTED = "#5B6B7C"
BORDER = "#E4E9EF"
RISK_LOW = "#1E9E6B"
RISK_MED = "#D98E04"
RISK_HIGH = "#D64545"

CHART_SEQUENCE = [TEAL, NAVY, "#5B8FB9", "#D98E04", "#8B5E83", "#A9BCC9"]

# ---------------------------------------------------------
# GLOBAL CSS
# ---------------------------------------------------------
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'IBM Plex Sans', sans-serif;
}}

.stApp {{
    background-color: {BG};
}}

#MainMenu, footer, header {{ visibility: hidden; }}

.app-banner {{
    background: linear-gradient(135deg, {NAVY} 0%, {NAVY_LIGHT} 100%);
    padding: 28px 36px;
    border-radius: 14px;
    margin-bottom: 28px;
    box-shadow: 0 4px 18px rgba(11,37,64,0.18);
}}
.app-banner h1 {{
    color: #FFFFFF;
    font-size: 28px;
    font-weight: 700;
    margin: 0 0 4px 0;
    letter-spacing: -0.3px;
}}
.app-banner p {{
    color: #A9C4D6;
    font-size: 14.5px;
    margin: 0;
    font-weight: 400;
}}
.app-banner .badge {{
    display: inline-block;
    background: {TEAL};
    color: #FFFFFF;
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 20px;
    margin-top: 10px;
    letter-spacing: 0.3px;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    background-color: {CARD};
    padding: 6px;
    border-radius: 12px;
    border: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    height: 44px;
    border-radius: 8px;
    color: {MUTED};
    font-weight: 600;
    font-size: 14.5px;
}}
.stTabs [aria-selected="true"] {{
    background-color: {NAVY} !important;
    color: #FFFFFF !important;
}}

.metric-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(11,37,64,0.05);
    height: 100%;
}}
.metric-card .label {{
    font-size: 12.5px;
    font-weight: 600;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
}}
.metric-card .value {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 26px;
    font-weight: 600;
    color: {NAVY};
}}
.metric-card .sub {{
    font-size: 12px;
    color: {MUTED};
    margin-top: 4px;
}}

.section-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 20px 22px 8px 22px;
    margin-bottom: 18px;
}}
.section-title {{
    font-size: 15px;
    font-weight: 600;
    color: {NAVY};
    margin-bottom: 2px;
}}
.section-caption {{
    font-size: 12.5px;
    color: {MUTED};
    margin-bottom: 14px;
}}

.insight-box {{
    border-left: 4px solid {TEAL};
    background: {TEAL_SOFT};
    padding: 14px 18px;
    border-radius: 8px;
    color: {NAVY};
    font-size: 13.5px;
    line-height: 1.55;
}}
.warning-box {{
    border-left: 4px solid {RISK_HIGH};
    background: #FCECEC;
    padding: 14px 18px;
    border-radius: 8px;
    color: {NAVY};
    font-size: 13.5px;
    line-height: 1.55;
}}

.risk-badge {{
    display: inline-block;
    padding: 6px 16px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 14px;
    letter-spacing: 0.4px;
}}

.stButton > button {{
    background-color: {NAVY};
    color: #FFFFFF;
    border-radius: 8px;
    border: none;
    font-weight: 600;
    padding: 10px 0;
    transition: background-color 0.15s ease;
}}
.stButton > button:hover {{
    background-color: {TEAL};
    color: #FFFFFF;
}}

[data-testid="stDataFrame"] {{
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid {BORDER};
}}

h2, h3 {{
    color: {NAVY} !important;
    font-weight: 600 !important;
}}
</style>
""", unsafe_allow_html=True)


def metric_card(label, value, sub=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        <div class="sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def section_header(title, caption=""):
    st.markdown(f"""
    <div class="section-title">{title}</div>
    <div class="section-caption">{caption}</div>
    """, unsafe_allow_html=True)


def style_fig(fig, height=340):
    fig.update_layout(
        font_family="IBM Plex Sans",
        font_color=TEXT,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
        height=height,
        legend=dict(font=dict(size=11)),
        colorway=CHART_SEQUENCE,
    )
    fig.update_xaxes(gridcolor=BORDER, zeroline=False)
    fig.update_yaxes(gridcolor=BORDER, zeroline=False)
    return fig


@st.cache_data
def load_data():
    df = pd.read_csv("data/Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df

@st.cache_resource
def load_artifacts():
    model = joblib.load("churn_model.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    with open("metrics.json") as f:
        metrics = json.load(f)
    # Feature importance is derived live from the model itself, so we don't
    # need to ship a separate feature_importance.csv file in the repo.
    importance = pd.Series(
        model.feature_importances_, index=feature_columns, name="importance"
    ).sort_values(ascending=False).to_frame()
    return model, encoders, feature_columns, metrics, importance

df = load_data()
model, encoders, feature_columns, metrics, importance = load_artifacts()

st.markdown(f"""
<div class="app-banner">
    <h1>📉 Customer Churn Intelligence</h1>
    <p>Telco Customer Churn dataset · XGBoost Classifier · 7,043 customers</p>
    <span class="badge">MODEL LIVE · ROC-AUC {metrics['roc_auc']:.3f}</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "Overview", "Churn Risk Factors", "Live Predictor", "Business Impact"
])

with tab1:
    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    churn_rate = churned / total_customers * 100
    avg_tenure = df["tenure"].mean()
    avg_charges = df["MonthlyCharges"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Customers", f"{total_customers:,}", "active dataset")
    with c2: metric_card("Churn Rate", f"{churn_rate:.1f}%", f"{churned:,} churned")
    with c3: metric_card("Avg. Tenure", f"{avg_tenure:.1f} mo", "customer lifetime")
    with c4: metric_card("Avg. Monthly Charges", f"${avg_charges:.2f}", "per customer")

    st.write("")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        section_header("Churned vs Retained", "Overall customer base split")
        pie_df = df["Churn"].value_counts().reset_index()
        pie_df.columns = ["Churn", "Count"]
        fig = px.pie(
            pie_df, names="Churn", values="Count",
            color="Churn", color_discrete_map={"Yes": RISK_HIGH, "No": TEAL},
            hole=0.55
        )
        fig.update_traces(textfont_size=13)
        st.plotly_chart(style_fig(fig), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        section_header("Churn Rate by Contract Type", "Which contract lengths retain customers?")
        contract_churn = (
            df.groupby("Contract")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate (%)")
            .sort_values("Churn Rate (%)", ascending=False)
        )
        fig2 = px.bar(contract_churn, x="Contract", y="Churn Rate (%)", text_auto=".1f")
        fig2.update_traces(marker_color=NAVY, marker_line_width=0)
        st.plotly_chart(style_fig(fig2), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="insight-box">
        <b>Key insight:</b> Month-to-month customers churn at a far higher rate than
        customers on 1-year or 2-year contracts — contract length is the single
        strongest retention lever available to the business.
    </div>
    """, unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section_header("Feature Importance", "What drives churn most, according to the model?")
    imp_df = importance.reset_index()
    imp_df.columns = ["Feature", "Importance"]
    imp_df = imp_df.sort_values("Importance", ascending=True).tail(10)
    fig3 = px.bar(imp_df, x="Importance", y="Feature", orientation="h")
    fig3.update_traces(marker_color=TEAL, marker_line_width=0)
    st.plotly_chart(style_fig(fig3, height=380), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        section_header("By Internet Service")
        d = df.groupby("InternetService")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index(name="Churn %")
        f = px.bar(d, x="InternetService", y="Churn %")
        f.update_traces(marker_color=NAVY, marker_line_width=0)
        st.plotly_chart(style_fig(f, height=280), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        section_header("By Payment Method")
        d = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index(name="Churn %")
        f = px.bar(d, x="PaymentMethod", y="Churn %")
        f.update_traces(marker_color=TEAL, marker_line_width=0)
        f.update_xaxes(tickangle=-25)
        st.plotly_chart(style_fig(f, height=280), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        section_header("By Senior Citizen")
        d = df.copy()
        d["SeniorCitizen"] = d["SeniorCitizen"].map({0: "No", 1: "Yes"})
        d = d.groupby("SeniorCitizen")["Churn"].apply(lambda x: (x == "Yes").mean() * 100).reset_index(name="Churn %")
        f = px.bar(d, x="SeniorCitizen", y="Churn %")
        f.update_traces(marker_color="#5B8FB9", marker_line_width=0)
        st.plotly_chart(style_fig(f, height=280), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    top3 = ', '.join(imp_df['Feature'].tail(3)[::-1].tolist())
    st.markdown(f"""
    <div class="insight-box">
        <b>Top 3 churn drivers:</b> {top3}. Customers on month-to-month contracts
        without online security or tech support are the highest-risk segment.
    </div>
    """, unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section_header("Score a Customer in Real Time", "Fill in a profile and the model estimates churn probability instantly.")

    col1, col2, col3 = st.columns(3)
    with col1:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        tenure = st.slider("Tenure (months)", 1, 72, 12)
        monthly_charges = st.slider("Monthly Charges ($)", 18, 120, 70)
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )
    with col2:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        tech_support = st.selectbox("Has Tech Support?", ["Yes", "No", "No internet service"])
        online_security = st.selectbox("Has Online Security?", ["Yes", "No", "No internet service"])
        paperless_billing = st.selectbox("Paperless Billing?", ["Yes", "No"])
    with col3:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen?", ["No", "Yes"])
        partner = st.selectbox("Has Partner?", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

    with st.expander("More options (defaults are fine for most cases)"):
        c1, c2 = st.columns(2)
        with c1:
            phone_service = st.selectbox("Phone Service?", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines?", ["Yes", "No", "No phone service"])
            online_backup = st.selectbox("Online Backup?", ["Yes", "No", "No internet service"])
        with c2:
            device_protection = st.selectbox("Device Protection?", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV?", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies?", ["Yes", "No", "No internet service"])

    total_charges = monthly_charges * tenure
    predict_clicked = st.button("Predict Churn Risk", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if predict_clicked:
        raw = {
            "gender": gender, "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone_service, "MultipleLines": multiple_lines,
            "InternetService": internet_service, "OnlineSecurity": online_security,
            "OnlineBackup": online_backup, "DeviceProtection": device_protection,
            "TechSupport": tech_support, "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies, "Contract": contract,
            "PaperlessBilling": paperless_billing, "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
        }
        row = {}
        for col in feature_columns:
            val = raw[col]
            if col in encoders:
                le = encoders[col]
                val = le.transform([val])[0] if val in le.classes_ else 0
            row[col] = val

        X_input = pd.DataFrame([row])[feature_columns]
        prob = model.predict_proba(X_input)[0][1]
        pct = prob * 100

        if pct >= 60:
            risk, color, bg = "HIGH RISK", RISK_HIGH, "#FCECEC"
        elif pct >= 30:
            risk, color, bg = "MEDIUM RISK", RISK_MED, "#FEF3E2"
        else:
            risk, color, bg = "LOW RISK", RISK_LOW, "#E8F7F0"

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        r1, r2 = st.columns([1, 2])
        with r1:
            metric_card("Churn Probability", f"{pct:.1f}%", "model confidence")
            st.markdown(f"""
            <div style="margin-top:14px;">
                <span class="risk-badge" style="background:{bg}; color:{color};">{risk}</span>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pct,
                number={"suffix": "%", "font": {"family": "IBM Plex Mono", "size": 34, "color": NAVY}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": MUTED},
                    "bar": {"color": color},
                    "bgcolor": "white",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 30], "color": "#E8F7F0"},
                        {"range": [30, 60], "color": "#FEF3E2"},
                        {"range": [60, 100], "color": "#FCECEC"},
                    ],
                },
            ))
            fig_gauge.update_layout(
                height=220, margin=dict(t=10, b=10, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)", font_family="IBM Plex Sans"
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        section_header("What's driving this specific prediction?", "Top model features, ranked by overall importance")
        top_factors = importance.reset_index()
        top_factors.columns = ["Feature", "Importance"]
        top_factors = top_factors.sort_values("Importance", ascending=False).head(5)
        st.dataframe(top_factors, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

with tab4:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section_header("Estimate Revenue at Risk", "Connects the model's predictions to real business dollars.")

    col1, col2 = st.columns(2)
    with col1:
        total_base = st.number_input("Total Customer Base", min_value=1, value=10000, step=100)
    with col2:
        avg_revenue = st.number_input("Average Monthly Revenue per Customer ($)", min_value=1.0, value=65.0, step=1.0)
    st.markdown('</div>', unsafe_allow_html=True)

    model_churn_rate = metrics["recall"]
    dataset_churn_rate = (df["Churn"] == "Yes").mean()
    predicted_churners = total_base * dataset_churn_rate
    monthly_revenue_at_risk = predicted_churners * avg_revenue
    annual_revenue_at_risk = monthly_revenue_at_risk * 12
    caught_by_model = predicted_churners * model_churn_rate
    revenue_saveable = caught_by_model * avg_revenue

    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Predicted Churners / Month", f"{predicted_churners:,.0f}", "based on dataset churn rate")
    with c2: metric_card("Revenue at Risk / Month", f"${monthly_revenue_at_risk:,.0f}", "if no action taken")
    with c3: metric_card("Revenue at Risk / Year", f"${annual_revenue_at_risk:,.0f}", "annualized")

    st.write("")
    st.markdown(f"""
    <div class="insight-box">
        With the model's current <b>{model_churn_rate*100:.0f}% recall</b>, it can correctly identify
        roughly <b>{caught_by_model:,.0f} of these at-risk customers per month</b> — if the retention
        team successfully saves even half of them with targeted offers, that's approximately
        <b>${revenue_saveable/2:,.0f}/month</b> in protected revenue.
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.markdown(f"""
    <div class="warning-box">
        ⚠️ At the current churn rate of <b>{dataset_churn_rate*100:.1f}%</b>, this business is
        losing approximately <b>${monthly_revenue_at_risk:,.0f} per month</b> to churn.
    </div>
    """, unsafe_allow_html=True)

st.write("")
with st.expander("📈 Model Performance Details"):
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1: metric_card("Accuracy", f"{metrics['accuracy']*100:.1f}%")
    with m2: metric_card("Precision", f"{metrics['precision']*100:.1f}%")
    with m3: metric_card("Recall", f"{metrics['recall']*100:.1f}%")
    with m4: metric_card("F1 Score", f"{metrics['f1_score']*100:.1f}%")
    with m5: metric_card("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    st.caption(
        "Recall is prioritized for churn prediction — it's better to flag a safe customer "
        "as 'at risk' (false positive) than to miss a real churner (false negative)."
    )
