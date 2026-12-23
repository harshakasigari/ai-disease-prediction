import sys
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

CONFIG = {
    "diabetes": ("ml/data/processed/diabetes_clean.csv", "Outcome"),
    "heart": ("ml/data/processed/heart_clean.csv", "target"),
}

name = sys.argv[1]
path, target = CONFIG[name]

bundle = joblib.load(f"ml/saved_models/{name}_model.joblib")
pipe, features = bundle["model"], bundle["features"]

df = pd.read_csv(path)
X, y = df[features], df[target]

# Same split as in training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pre, model = pipe[:-1], pipe[-1]
Xtr = pd.DataFrame(pre.transform(X_train), columns=features)
Xte = pd.DataFrame(pre.transform(X_test), columns=features)

if isinstance(model, LogisticRegression):
    sv = shap.LinearExplainer(model, Xtr).shap_values(Xte)
else:
    sv = shap.TreeExplainer(model).shap_values(Xte)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]

print("Model explained:", bundle["name"])

# Chart 1: every test patient, every feature
plt.figure()
shap.summary_plot(sv, X_test, show=False)
plt.tight_layout()
plt.savefig(f"docs/figures/{name}_shap_summary.png", dpi=150)
plt.close()

# Chart 2: average importance
plt.figure()
shap.summary_plot(sv, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(f"docs/figures/{name}_shap_bar.png", dpi=150)
plt.close()

# Most important features overall
importance = pd.Series(np.abs(sv).mean(axis=0), index=features).sort_values(ascending=False)
print()
print("Average importance (higher = more influence):")
print(importance.round(3).head(5))

# Explain the highest-risk patient in the test set
probs = pipe.predict_proba(X_test)[:, 1]
i = int(np.argmax(probs))
print()
print(f"Highest-risk test patient: predicted risk {probs[i]:.0%}")
top = pd.Series(sv[i], index=features).sort_values(key=abs, ascending=False).head(3)
for feature, value in top.items():
    direction = "raises" if value > 0 else "lowers"
    print(f"  {feature} = {X_test.iloc[i][feature]} {direction} the risk")

print()
print("Charts saved in docs/figures")