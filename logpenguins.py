import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# -------------------------
# Load Data
# -------------------------

df = pd.read_csv("penguins.csv")
df = df.dropna(subset=["species", "flipper_length_mm", "body_mass_g"])

models = {}

for species in df["species"].unique():

    species_df = df[df["species"] == species]

    X = species_df[["flipper_length_mm"]]
    y = species_df["body_mass_g"]

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    models[species] = {
        "model": model,
        "r2": r2_score(y, predictions),
        "slope": model.coef_[0],
        "intercept": model.intercept_,
        "min": X["flipper_length_mm"].min(),
        "max": X["flipper_length_mm"].max()
    }


# -------------------------
# Prediction
# -------------------------

def predict():

    species = species_var.get()

    try:
        flipper = float(flipper_entry.get())
    except ValueError:
        messagebox.showerror(
            "Invalid Input",
            "Please enter a valid flipper length."
        )
        return

    info = models[species]

    prediction_df = pd.DataFrame(
        {"flipper_length_mm": [flipper]}
    )

    prediction = info["model"].predict(prediction_df)[0]

    if prediction < 0:
        messagebox.showwarning(
            "Unrealistic Prediction",
            "That flipper length is outside the range of the model."
        )

    confidence = "High"
    confidence_color = "green"

    if info["r2"] < 0.30:
        confidence = "Low"
        confidence_color = "red"
    elif info["r2"] < 0.50:
        confidence = "Moderate"
        confidence_color = "orange"

    warning = ""

    if flipper < info["min"] or flipper > info["max"]:
        warning = (
            "\n⚠ Outside observed dataset.\n"
            "Prediction is an extrapolation."
        )

    result.configure(
        fg=confidence_color,
        text=f"""
Estimated Body Mass

{prediction:.0f} g
({prediction/1000:.2f} kg)

Species
{species}

Model Statistics

R²: {info["r2"]:.3f}

Slope:
{info["slope"]:.2f} g/mm

Observed Range:
{info["min"]:.0f}–{info["max"]:.0f} mm

Confidence:
{confidence}{warning}
"""
    )


# -------------------------
# GUI
# -------------------------

root = tk.Tk()
root.title("Penguin Body Mass Predictor")
root.geometry("470x560")
root.resizable(False, False)

title = tk.Label(
    root,
    text="Penguin Body Mass Predictor",
    font=("Segoe UI", 18, "bold")
)
title.pack(pady=(15, 5))

subtitle = tk.Label(
    root,
    text="Species-Specific Linear Regression",
    font=("Segoe UI", 10)
)
subtitle.pack()

frame = ttk.LabelFrame(root, text="Prediction")
frame.pack(fill="x", padx=20, pady=20)

ttk.Label(frame, text="Species").pack(pady=(10, 5))

species_var = tk.StringVar(value=list(models.keys())[0])

species_box = ttk.Combobox(
    frame,
    textvariable=species_var,
    values=list(models.keys()),
    state="readonly",
    width=25
)
species_box.pack()

ttk.Label(frame, text="Flipper Length (mm)").pack(pady=(15, 5))

flipper_entry = ttk.Entry(frame, width=25)
flipper_entry.pack()

ttk.Button(
    frame,
    text="Predict Body Mass",
    command=predict
).pack(pady=20)

result = tk.Label(
    root,
    text="Enter a species and flipper length.",
    justify="left",
    font=("Consolas", 10),
    anchor="nw"
)

result.pack(fill="both", padx=20)

root.mainloop()