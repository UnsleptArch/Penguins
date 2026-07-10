# Code Documentation

## File relationships

```
penguins.csv
     │
     ▼
analysis.py  ──► PenguinAnalysis   (loads data, does the math/ML)
     │
     ▼
visualization.py ──► PenguinVisualizer (turns analysis results into saved PNGs)
     │
     ▼
utils.py  (shared print/format/file helpers used by everything below)
     │
     ├── main.py
     ├── classification_analysis.py
     └── explorer.py
```

`PenguinAnalysis` and `PenguinVisualizer` only compute/plot — they never
print or save reports. `main.py`, `classification_analysis.py`, and
`explorer.py` decide what to compute and how to present it.

---

## `analysis.py` — `PenguinAnalysis`

Loads a CSV, drops incomplete rows, and exposes statistics/models as
plain method calls.

| Method | What it returns |
|---|---|
| `data()`, `shape()`, `columns()` | Raw access to the cleaned dataframe |
| `species()`, `by_species(name)` | List of species / rows for one species |
| `summary()` | `pandas.describe()` table |
| `species_summary()` | Sample size + average measurements per species |
| `correlation(x, y)` | Pearson r, Spearman r, covariance between two columns |
| `species_correlation(x, y)` | Same, computed separately per species |
| `regression(x, y)` | Fitted `LinearRegression`, slope, intercept, R² |
| `species_regression(x, y)` | Same, computed separately per species |
| `features()`, `labels()` | The 4 ML feature columns / the species target |
| `split_data()` | Stratified 80/20 train/test split |
| `random_forest()`, `decision_tree()`, `knn()` | Trained classifier + test accuracy |
| `feature_importance()` | Random Forest feature importances, sorted |
| `classification_report()` | Precision/recall/F1 per species |
| `confusion_matrix()` | Confusion matrix for the Random Forest |
| `pca()` | 2D PCA projection of the 4 features |
| `clusters()` | Dataset with a KMeans cluster label attached |
| `report()` | One plain-text summary combining several of the above |

**Cleaning rule:** any row missing `species`, `bill_length_mm`,
`bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, or `sex` is dropped
in `clean()`, called automatically from `__init__`.

**Note on `random_forest()`:** it retrains a fresh model on every call
(new random train/test split included). `feature_importance()`,
`classification_report()`, and `confusion_matrix()` each call
`random_forest()` internally, so calling several of them back-to-back
trains the forest multiple times.

---

## `visualization.py` — `PenguinVisualizer`

Wraps a `PenguinAnalysis` instance. Every method saves one PNG to
`output/` via the shared `save()` helper and returns nothing.

| Method | Output file | Shows |
|---|---|---|
| `regression_comparison()` | `regression_comparison.png` | R² bar chart, one bar per feature, for predicting body mass |
| `species_comparison()` | `species_comparison.png` | Flipper length vs. body mass, colored by species |
| `regression_plot(feature)` | `<feature>_regression.png` | Scatter + fitted line for one feature vs. body mass |
| `correlation_heatmap()` | `correlation_heatmap.png` | Correlation matrix across the 4 measurements |
| `feature_importance_plot()` | `feature_importance.png` | Bar chart of Random Forest feature importances |
| `pca_plot()` | `pca.png` | 2D PCA scatter, colored by species |

---

## `utils.py`

Shared helpers so the runner scripts don't repeat print/file logic.

- **Terminal output:** `success()`, `warning()`, `error()`, `info()` — tagged print statements (`[✓]`, `[!]`, `[x]`, `[i]`).
- **Formatting:** `pretty(value)` (fixed decimals), `percent(value)`, `timestamp()`.
- **Files:** `output_path(name)` and `save_text(name, text)` — everything gets saved under `output/`, created automatically.
- **`initialize()`** — clears the screen and prints a startup banner. Every runner script calls this first.

---

## `main.py`

Computes `regression()` and `correlation()` for bill length, bill depth,
and flipper length against body mass, picks the one with the highest R²,
generates 4 supporting plots (`regression_comparison`, `correlation_heatmap`,
`species_comparison`, `pca`), and saves `output/report.txt`.

```
python main.py
```

---

## `classification_analysis.py`

Trains the Random Forest, pulls its accuracy, per-species precision/recall,
and feature importances, generates the feature-importance and PCA plots,
and saves `output/classification_report.txt`.

```
python classification_analysis.py
```

---

## `explorer.py`

Menu-driven REPL:

1. Dataset overview (`summary()`)
2. Correlation analysis for a chosen measurement vs. body mass
3. Regression analysis for a chosen measurement vs. body mass
4. Compare species (`species_summary()`)
5. Generate visualization — saves a regression plot for a chosen measurement
6. Exit

```
python explorer.py
```

---

## Requirements

`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`.

## Expected input

`penguins.csv` with at least the columns: `species`, `bill_length_mm`,
`bill_depth_mm`, `flipper_length_mm`, `body_mass_g`, `sex`.