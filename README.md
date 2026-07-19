# Customer Churn Prediction — Streamlit App

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://customer-churn-prediction-jahanvi.streamlit.app/)

**🔗 Live demo:** https://customer-churn-prediction-jahanvi.streamlit.app/
**💻 GitHub:** https://github.com/jahanvikalia/customer-churn-prediction

XGBoost classifier + Streamlit dashboard on the IBM Telco Customer Churn dataset
(7,043 customers, 21 features).

## Project structure
```
churn_project/
├── data/
│   └── Telco-Customer-Churn.csv   # dataset
├── train_model.py                 # trains XGBoost, saves model artifacts
├── app.py                         # 4-tab Streamlit dashboard
├── requirements.txt
├── churn_model.pkl                # trained model (generated)
├── encoders.pkl                   # LabelEncoders per categorical column (generated)
├── feature_columns.pkl            # exact column order the model expects (generated)
└── metrics.json                   # accuracy/precision/recall/f1/roc-auc (generated)
```

## Run locally
```bash
pip install -r requirements.txt

# 1. Train the model (only needed once, or whenever you retrain)
python train_model.py

# 2. Launch the app
streamlit run app.py
```

## The 4 tabs
1. **Overview** — total customers, churn rate, avg tenure/charges, churn pie chart,
   churn rate by contract type.
2. **Churn Risk Factors** — feature importance chart, churn rate cut by internet
   service / payment method / senior citizen status.
3. **Live Predictor** — fill in a customer profile, get a real-time churn
   probability with a color-coded risk gauge (LOW/MEDIUM/HIGH) plus top drivers.
4. **Business Impact Calculator** — turns the model's output into a dollar figure:
   estimated monthly/annual revenue at risk, and how much the model could help
   protect given its recall.

## Model results (on this run)
- Accuracy: 75.7%
- Precision: 52.8%
- Recall: 77.0%  ← prioritized metric (missing a real churner costs more than a false alarm)
- F1 Score: 62.7%
- ROC-AUC: 0.841

Top churn drivers: **Contract type**, **Online Security**, **Tech Support**.

## Deploying to Streamlit Community Cloud
1. Push the repo to GitHub (already done — see link above).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → deploy from GitHub.
3. Set **Main file path** to `app.py` and deploy — no extra config needed.

Note: feature importance is computed live from the trained model at runtime
(via `model.feature_importances_`), so no separate `feature_importance.csv`
needs to be committed to the repo.

## CV bullet
"Built and deployed a customer churn prediction system using XGBoost on 7,000+
telecom customers; identified contract type and tenure as top churn drivers;
built an interactive Streamlit app with live risk scoring and a business revenue
impact calculator — deployed on Streamlit Community Cloud."
