import pandas as pd

df = pd.read_csv("ml/data/raw/diabetes/diabetes.csv")

print("Shape (rows, columns):", df.shape)
print()
print(df.head())
print()
print(df.info())
print()
print(df.describe().T)
print()
print("Outcome counts (0 = no diabetes, 1 = diabetes):")
print(df["Outcome"].value_counts())
print()
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zero values in each column:")
print((df[cols] == 0).sum())