import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv("penguins.csv")

df = df.dropna(subset=["species", "flipper_length_mm", "body_mass_g"])

colors = {
    "Adelie": "royalblue",
    "Chinstrap": "crimson",
    "Gentoo": "forestgreen"
}

plt.figure(figsize=(10, 7))

print("=" * 55)
print("Linear Regression by Penguin Species")
print("=" * 55)

for species in df["species"].unique():

    species_df = df[df["species"] == species]

    X = species_df[["flipper_length_mm"]]
    y = species_df["body_mass_g"]

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    slope = model.coef_[0]
    intercept = model.intercept_
    r2 = r2_score(y, predictions)

    print(f"\n{species}")
    print(f"Slope:      {slope:.2f}")
    print(f"Intercept:  {intercept:.2f}")
    print(f"R² Score:   {r2:.3f}")

    # Scatter plot
    plt.scatter(
        X,
        y,
        color=colors.get(species, "black"),
        alpha=0.7,
        label=f"{species} Data"
    )

    # Regression line
    x_line = np.linspace(X.min().values[0], X.max().values[0], 100).reshape(-1, 1)
    y_line = model.predict(x_line)

    plt.plot(
        x_line,
        y_line,
        color=colors.get(species, "black"),
        linewidth=2,
        label=f"{species} Regression"
    )

plt.title("Flipper Length vs Body Mass by Species")
plt.xlabel("Flipper Length (mm)")
plt.ylabel("Body Mass (g)")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()
input("Press Enter to exit...")