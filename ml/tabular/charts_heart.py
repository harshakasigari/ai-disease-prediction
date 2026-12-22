import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("docs/figures", exist_ok=True)
df = pd.read_csv("ml/data/processed/heart_clean.csv")

# Chart 1: how many people have heart disease
plt.figure(figsize=(5, 4))
sns.countplot(x="target", data=df)
plt.title("Target counts (0 = no heart disease, 1 = heart disease)")
plt.tight_layout()
plt.savefig("docs/figures/heart_target.png", dpi=150)
plt.close()

# Chart 2: numeric features, split by target
numeric = ["age", "trestbps", "chol", "thalach", "oldpeak"]
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, col in zip(axes, numeric):
    sns.histplot(data=df, x=col, hue="target", kde=True, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig("docs/figures/heart_distributions.png", dpi=150)
plt.close()

# Chart 3: correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation between features")
plt.tight_layout()
plt.savefig("docs/figures/heart_correlation.png", dpi=150)
plt.close()

print("Correlation with target:")
print(df.corr()["target"].sort_values(ascending=False).round(2))
print()
print("Charts saved in docs/figures")