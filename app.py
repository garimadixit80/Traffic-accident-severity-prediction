from fastapi import FastAPI, Request
import joblib
import pandas as pd
import numpy as np
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

app = FastAPI()

# -----------------------------
# Load model + encoder + columns
# -----------------------------
model = joblib.load("models/xgb_model.pkl")
encoder = joblib.load("models/label_encoder.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

templates = Jinja2Templates(directory="templates")

# Debug once (remove later if needed)
print("Class Mapping:", encoder.classes_)


# -----------------------------
# Risk Logic (based on FATAL probability)
# -----------------------------
def classify_risk(prob):
    if prob > 0.35:
        return "HIGH RISK"
    elif prob > 0.2:
        return "MEDIUM RISK"
    else:
        return "LOW RISK"


# -----------------------------
# Home Route
# -----------------------------
@app.get("/")
def home():
    return {"message": "Traffic Accident Severity Prediction API"}


# -----------------------------
# Prediction Route
# -----------------------------
@app.post("/predict")
def predict(data: dict):
    try:
        # Convert input to DataFrame
        df = pd.DataFrame([data])

        # One-hot encoding
        df = pd.get_dummies(df)

        # Align with training columns
        df = df.reindex(columns=feature_columns, fill_value=0)

        # Predictions
        pred = model.predict(df)[0]
        prob = model.predict_proba(df)[0]

        # Convert prediction to label
        label = encoder.inverse_transform([pred])[0]

        # Confidence = max probability
        confidence = float(np.max(prob))

        # 🔥 IMPORTANT: find fatal class index safely
        classes = list(encoder.classes_)

        # Try to find "Fatal" explicitly
        if "Fatal" in classes:
            fatal_index = classes.index("Fatal")
        else:
            # fallback → assume most severe is first class
            fatal_index = 0

        fatal_prob = float(prob[fatal_index])

        # Risk based on fatal probability (NOT confidence)
        risk = classify_risk(fatal_prob)

        return {
            "prediction": str(label),
            "confidence": confidence,
            "fatal_probability": fatal_prob,
            "risk_level": risk
        }

    except Exception as e:
        return {"error": str(e)}


# -----------------------------
# Minimal Frontend Route
# -----------------------------
@app.get("/ui", response_class=HTMLResponse)
def serve_ui(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})