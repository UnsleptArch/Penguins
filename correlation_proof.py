#!/usr/bin/env/python3
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

df = pd.read_csv("penguins.csv")

df = df.dropna(subset=["bill_length_mm", "bill_depth_mm"])

r, p = pearsonr(df["bill_length_mm"], df["bill_depth_mm"])

print("=" * 50)
print("Bill Length vs Bill Depth")
print("=" * 50)
print(f"Pearson Correlation (r): {r:.3f}")
print(f"P-value: {p:.6f}")

if abs(r) < 0.3:
    print("Weak correlation")
elif abs(r) < 0.7:
    print("Moderate correlation")
else:
    print("Strong correlation")

plt.figure(figsize=(8,6))

plt.scatter(
    df["bill_length_mm"],
    df["bill_depth_mm"],
    alpha=0.7
)

plt.title("Bill Length vs Bill Depth")
plt.xlabel("Bill Length (mm)")
plt.ylabel("Bill Depth (mm)")
plt.grid(True)

plt.show()