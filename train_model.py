"""
Customer Churn Prediction - Model Training
Dataset: Telco Customer Churn (IBM, via Kaggle)
Model: XGBoost Classifier with class_weight balancing
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from xgboost import XGBClassifier
import joblib
import json

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
df = pd.read_csv("data/Telco-Customer-Churn.csv")
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# ---------------------------------------------------------
# 2. CLEAN DATA
# ---------------------------------------------------------
# TotalCharges has some blank strings for new customers (tenure=0) -> coerce to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Drop customerID - not predictive
df = df.drop(columns=["customerID"])

# Target variable
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# ---------------------------------------------------------
# 3. ENCODE CATEGORICAL FEATURES
# ---------------------------------------------------------
categorical_cols = df.select_dtypes(include="object").columns.tolist()
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Save the list of feature columns (order matters for the app later)
feature_columns = [c for c in df.columns if c != "Churn"]

# ---------------------------------------------------------
# 4. TRAIN / TEST SPLIT
# ---------------------------------------------------------
X = df[feature_columns]
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# 5. TRAIN XGBOOST (handling class imbalance)
# ---------------------------------------------------------
# ~26% churn / 74% no-churn -> scale_pos_weight compensates
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight (imbalance ratio): {scale_pos_weight:.2f}")

model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42,
)

model.fit(X_train, y_train)

# ---------------------------------------------------------
# 6. EVALUATE
# ---------------------------------------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1_score": round(f1_score(y_test, y_pred), 4),
    "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
}

print("\n=== MODEL PERFORMANCE ===")
for k, v in metrics.items():
    print(f"{k:>10}: {v}")

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------------
# 7. FEATURE IMPORTANCE
# ---------------------------------------------------------
importance = pd.Series(model.feature_importances_, index=feature_columns)
importance = importance.sort_values(ascending=False)
print("\n=== TOP 10 CHURN DRIVERS ===")
print(importance.head(10))

# ---------------------------------------------------------
# 8. SAVE ARTIFACTS (model + encoders + metadata)
# ---------------------------------------------------------
joblib.dump(model, "churn_model.pkl")
joblib.dump(encoders, "encoders.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

importance.to_csv("feature_importance.csv", header=["importance"])

print("\nSaved: churn_model.pkl, encoders.pkl, feature_columns.pkl, metrics.json, feature_importance.csv")
