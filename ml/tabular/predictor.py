import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

LABELS = {
    "Pregnancies": "Number of pregnancies",
    "Glucose": "Blood glucose",
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin fold thickness",
    "Insulin": "Insulin level",
    "BMI": "Body mass index (BMI)",
    "DiabetesPedigreeFunction": "Family history score",
    "Age": "Age",
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting blood sugar",
    "restecg": "Resting ECG result",
    "thalach": "Maximum heart rate",
    "exang": "Exercise-induced chest pain",
    "oldpeak": "ST depression on ECG",
    "slope": "ST slope",
    "ca": "Major vessels seen in scan",
    "thal": "Thalassemia test result",
}

_cache = {}


def _load(name):
    if name not in _cache:
        _cache[name] = joblib.load(f"ml/saved_models/{name}_model.joblib")
    return _cache[name]


def risk_level(prob):
    if prob < 0.35:
        return "Low"
    if prob < 0.65:
        return "Moderate"
    return "High"


def predict(name, values):
    """name: 'diabetes' or 'heart'. values: dict of feature -> number.
    Features that are left out or set to None are treated as unknown."""
    bundle = _load(name)
    pipe, features = bundle["model"], bundle["features"]

    row = pd.DataFrame([values], columns=features).astype(float)
    known = [f for f in features if not pd.isna(row.iloc[0][f])]

    prob = float(pipe.predict_proba(row)[0, 1])

    # Contribution of each feature to this patient's risk
    pre, model = pipe[:-1], pipe[-1]
    x = pd.DataFrame(pre.transform(row), columns=features)
    if isinstance(model, LogisticRegression):
        contrib = model.coef_[0] * x.iloc[0].values
    else:
        sv = shap.TreeExplainer(model).shap_values(x)
        sv = sv[1] if isinstance(sv, list) else np.array(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        contrib = sv[0]

    contrib = pd.Series(contrib, index=features)[known]
    top = contrib.sort_values(key=abs, ascending=False).head(3)
    factors = [
        f"{LABELS.get(f, f)} ({row.iloc[0][f]:g}) "
        f"{'raises' if v > 0 else 'lowers'} the risk"
        for f, v in top.items()
    ]

    return {
        "disease": name,
        "risk_percent": int(min(max(round(prob * 100), 1), 99)),
        "risk_level": risk_level(prob),
        "main_factors": factors,
        "missing_inputs": [LABELS.get(f, f) for f in features if f not in known],
        "model": bundle["name"],
    }


if __name__ == "__main__":
    diabetes_patient = {
        "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72,
        "SkinThickness": 35, "Insulin": None, "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627, "Age": 50,
    }
    heart_patient = {
        "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
    }
    print(predict("diabetes", diabetes_patient))
    print()
    print(predict("heart", heart_patient))