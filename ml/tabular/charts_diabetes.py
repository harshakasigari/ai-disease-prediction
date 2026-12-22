import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("docs/figures", exist_ok=True)
df = pd.read_csv("ml/data/processed/diabetes_clean.csv")

# Chart 1: how many people have diabetes
plt.figure(figsize=(5, 4))
sns.countplot(x="Outcome", data=df)
plt.title("Outcome counts (0 = no diabetes, 1 = diabetes)")
plt.tight_layout()
plt.savefig("docs/figures/diabetes_outcome.png", dpi=150)
plt.close()

# Chart 2: each feature, split by outcome
features = [c for c in df.columns if c != "Outcome"]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.ravel(), features):
    sns.histplot(data=df, x=col, hue="Outcome", kde=True, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig("docs/figures/diabetes_distributions.png", dpi=150)
plt.close()

# Chart 3: correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation between features")
plt.tight_layout()
plt.savefig("docs/figures/diabetes_correlation.png", dpi=150)
plt.close()

print("Correlation with Outcome:")
print(df.corr()["Outcome"].sort_values(ascending=False).round(2))
print()
print("Charts saved in docs/figures")