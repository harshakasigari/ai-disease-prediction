import numpy as np
import pandas as pd

df = pd.read_csv("ml/data/raw/diabetes/diabetes.csv")

cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols] = df[cols].replace(0, np.nan)

print("Missing values per column:")
print(df.isna().sum())
print()
print("Missing percentage:")
print((df.isna().mean() * 100).round(1))
print()
print("Duplicate rows:", df.duplicated().sum())

df.to_csv("ml/data/processed/diabetes_clean.csv", index=False)
print()
print("Saved ml/data/processed/diabetes_clean.csv")