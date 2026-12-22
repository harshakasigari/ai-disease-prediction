import numpy as np
import pandas as pd

columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

df = pd.read_csv(
    "ml/data/raw/heart/processed.cleveland.data",
    header=None,
    names=columns,
    na_values="?",
)

df["target"] = (df["target"] > 0).astype(int)

print("Shape (rows, columns):", df.shape)
print()
print(df.head())
print()
print("Missing values per column:")
print(df.isna().sum())
print()
print("Target counts (0 = no heart disease, 1 = heart disease):")
print(df["target"].value_counts())
print()
print("Duplicate rows:", df.duplicated().sum())

df.to_csv("ml/data/processed/heart_clean.csv", index=False)
print()
print("Saved ml/data/processed/heart_clean.csv")