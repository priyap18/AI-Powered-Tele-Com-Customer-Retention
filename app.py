"""
Flask app for Telecom Customer Churn Prediction.

Loads 3 artifacts produced by the training pipeline:
  - final_churn_model.pkl  (trained GradientBoostingClassifier)
  - scaler.pkl              (StandardScaler fit on [tenure, MonthlyCharges])
  - model_columns.pkl       (exact column order the model was trained on)

Place these three .pkl files in the same folder as this app.py before running.
"""

from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

with open("final_churn_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("model_columns.pkl", "rb") as f:
    MODEL_COLUMNS = pickle.load(f)

# ---- Real evaluation numbers from your training run ----
# ROC-AUC is not computable inside this app (needs the test set, which lives
# only in main.py). Run the snippet in roc_auc_snippet.py, then paste the
# printed number here.
MODEL_INFO = {
    "algorithm": "Gradient Boosting Classifier",
    "accuracy": 80.9,
    "precision_churn": 62,
    "recall_churn": 70,
    "f1_churn": 66,
    "roc_auc": 85.72,
    "train_samples": 5634,
    "test_samples": 1409,
    "n_features": 19,
}

# ---- Real feature importance, computed live from the actual trained model ----
_importances = list(zip(MODEL_COLUMNS, model.feature_importances_))
_importances.sort(key=lambda pair: pair[1], reverse=True)
_total = sum(model.feature_importances_)
TOP_FEATURES = [
    {"name": name, "pct": round((val / _total) * 100, 1)}
    for name, val in _importances[:5]
]


def build_feature_row(form):
    tenure = float(form["tenure"])
    monthly_charges = float(form["MonthlyCharges"])
    scaled = scaler.transform([[tenure, monthly_charges]])[0]

    row = {
        "tenure": scaled[0],
        "MonthlyCharges": scaled[1],
        "Contract": {"Month-to-month": 0, "One year": 1, "Two year": 2}[form["Contract"]],
        "SeniorCitizen_1": 1 if form["SeniorCitizen"] == "Yes" else 0,
        "Partner_Yes": 1 if form["Partner"] == "Yes" else 0,
        "Dependents_Yes": 1 if form["Dependents"] == "Yes" else 0,
        "MultipleLines_Yes": 1 if form["MultipleLines"] == "Yes" else 0,
        "InternetService_Fiber optic": 1 if form["InternetService"] == "Fiber optic" else 0,
        "InternetService_No": 1 if form["InternetService"] == "No" else 0,
        "OnlineSecurity_Yes": 1 if form["OnlineSecurity"] == "Yes" else 0,
        "OnlineBackup_Yes": 1 if form["OnlineBackup"] == "Yes" else 0,
        "DeviceProtection_Yes": 1 if form["DeviceProtection"] == "Yes" else 0,
        "TechSupport_Yes": 1 if form["TechSupport"] == "Yes" else 0,
        "StreamingTV_Yes": 1 if form["StreamingTV"] == "Yes" else 0,
        "StreamingMovies_Yes": 1 if form["StreamingMovies"] == "Yes" else 0,
        "PaperlessBilling_Yes": 1 if form["PaperlessBilling"] == "Yes" else 0,
        "PaymentMethod_Credit card (automatic)": 1 if form["PaymentMethod"] == "Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check": 1 if form["PaymentMethod"] == "Electronic check" else 0,
        "PaymentMethod_Mailed check": 1 if form["PaymentMethod"] == "Mailed check" else 0,
        "SIM_BSNL": 1 if form["SIM"] == "BSNL" else 0,
        "SIM_Jio": 1 if form["SIM"] == "Jio" else 0,
        "SIM_Vi": 1 if form["SIM"] == "Vi" else 0,
    }

    df = pd.DataFrame([row])
    df = df.reindex(columns=MODEL_COLUMNS, fill_value=0)
    return df


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None, info=MODEL_INFO, top_features=TOP_FEATURES)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        X = build_feature_row(request.form)
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0][1]

        result = {
            "label": "Likely to Churn" if pred == 1 else "Likely to Stay",
            "churn": bool(pred),
            "probability": round(float(proba) * 100, 1),
        }
        return render_template("index.html", result=result, info=MODEL_INFO, top_features=TOP_FEATURES)

    except Exception as e:
        return render_template("index.html", result={"error": str(e)}, info=MODEL_INFO, top_features=TOP_FEATURES)


if __name__ == "__main__":
    app.run(debug=True)