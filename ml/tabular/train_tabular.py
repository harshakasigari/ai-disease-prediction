import os
import sys
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, ConfusionMatrixDisplay)

CONFIG = {
    "diabetes": ("ml/data/processed/diabetes_clean.csv", "Outcome"),
    "heart": ("ml/data/processed/heart_clean.csv", "target"),
}

name = sys.argv[1]
path, target = CONFIG[name]
os.makedirs("docs/figures", exist_ok=True)
os.makedirs("ml/saved_models", exist_ok=True)

df = pd.read_csv(path)
X = df.drop(columns=[target])
y = df[target]

# The test set stays hidden until the final evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
ratio = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=42)),
    ]),
    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                scale_pos_weight=ratio, eval_metric="logloss",
                                random_state=42)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows, fitted, preds = [], {}, {}

for model_name, pipe in models.items():
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    fitted[model_name], preds[model_name] = pipe, pred
    rows.append({
        "Model": model_name,
        "CV ROC-AUC": cv_auc,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "Test ROC-AUC": roc_auc_score(y_test, prob),
    })

results = pd.DataFrame(rows).set_index("Model").round(3)
print(f"Results for {name} (train rows: {len(X_train)}, test rows: {len(X_test)})")
print(results.to_string())

# Choose the best model using training data only (cross-validation)
best = results["CV ROC-AUC"].idxmax()
print()
print("Best model by cross-validation:", best)

results.to_csv(f"docs/figures/{name}_model_results.csv")

ConfusionMatrixDisplay.from_predictions(
    y_test, preds[best], display_labels=["No", "Yes"], cmap="Blues"
)
plt.title(f"{name}: {best}")
plt.tight_layout()
plt.savefig(f"docs/figures/{name}_confusion_matrix.png", dpi=150)
plt.close()

joblib.dump({"model": fitted[best], "features": list(X.columns), "name": best},
            f"ml/saved_models/{name}_model.joblib")
print(f"Saved ml/saved_models/{name}_model.joblib")