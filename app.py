from flask import Flask, render_template, request, redirect, url_for, flash
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
import json

app = Flask(__name__)
app.secret_key = "change-this-secret-key"

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Crop_recommendation.csv"
MODEL_PATH = ROOT / "models" / "crop_model.pkl"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"

def load_dataset():
    if DATA_PATH.exists():
        try:
            df = pd.read_csv(DATA_PATH)
            # Normalize common label column capitalization
            if TARGET not in df.columns:
                candidates = [c for c in df.columns if c.lower() in ("label", "crop", "crop_name")]
                if candidates:
                    df = df.rename(columns={candidates[0]: TARGET})
            return df
        except Exception:
            pass
    return pd.DataFrame()

def load_model():
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None

def get_dashboard_data():
    df = load_dataset()
    model = load_model()
    if not df.empty and TARGET in df.columns:
        total_records = int(len(df))
        crop_count = int(df[TARGET].nunique())
        distribution = df[TARGET].value_counts().head(10)
        crop_labels = distribution.index.astype(str).tolist()
        crop_values = distribution.values.astype(int).tolist()
        feature_stats = {}
        for col in FEATURES:
            if col in df.columns:
                feature_stats[col] = round(float(pd.to_numeric(df[col], errors="coerce").mean()), 2)
        model_accuracy = None
        if model is not None and all(c in df.columns for c in FEATURES):
            try:
                model_accuracy = round(float(model.score(df[FEATURES], df[TARGET])) * 100, 1)
            except Exception:
                model_accuracy = None
        return {
            "dataset_loaded": True, "total_records": total_records, "crop_count": crop_count,
            "crop_labels": crop_labels, "crop_values": crop_values, "feature_stats": feature_stats,
            "model_loaded": model is not None, "model_accuracy": model_accuracy,
            "dataset_columns": list(df.columns), "dataset_preview": df.head(8).to_dict(orient="records")
        }
    return {
        "dataset_loaded": False, "total_records": 0, "crop_count": 0,
        "crop_labels": [], "crop_values": [], "feature_stats": {},
        "model_loaded": model is not None, "model_accuracy": None,
        "dataset_columns": [], "dataset_preview": []
    }

@app.route("/")
def dashboard():
    data = get_dashboard_data()
    return render_template("dashboard.html", data=data, active="dashboard")

@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    prediction = None
    inputs = {}
    if request.method == "POST":
        try:
            values = {feature: float(request.form[feature]) for feature in FEATURES}
            inputs = values
            model = load_model()
            df = load_dataset()
            if model is None and not df.empty and TARGET in df.columns and all(c in df.columns for c in FEATURES):
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(n_estimators=150, random_state=42)
                model.fit(df[FEATURES], df[TARGET])
                MODEL_PATH.parent.mkdir(exist_ok=True)
                with open(MODEL_PATH, "wb") as f:
                    pickle.dump(model, f)
            if model is None:
                flash("Model not found. Add data/Crop_recommendation.csv with the 7 input columns and a 'label' column, then install requirements and try again.", "warning")
            else:
                row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
                prediction = str(model.predict(row)[0])
        except (ValueError, KeyError):
            flash("Please enter a valid number for every field.", "warning")
    return render_template("recommend.html", prediction=prediction, inputs=inputs, active="recommend")

@app.route("/analytics")
def analytics():
    data = get_dashboard_data()
    return render_template("analytics.html", data=data, active="analytics")

@app.route("/dataset")
def dataset():
    data = get_dashboard_data()
    return render_template("dataset.html", data=data, active="dataset")

if __name__ == "__main__":
    app.run(debug=True)
