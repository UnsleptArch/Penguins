"""
analysis.py
CompileItFromGentoo

Core data science engine: loading, cleaning, statistics,
correlation, regression, and machine learning for the
Palmer Penguins dataset.
"""

import pandas as pd
import numpy as np

from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


class PenguinAnalysis:
    """Loads a penguins CSV and provides stats/ML operations on it."""

    REQUIRED_COLUMNS = [
        "species",
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
        "sex",
    ]

    FEATURE_COLUMNS = [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ]

    def __init__(self, csv_file):
        self.csv_file = csv_file
        self.df = pd.read_csv(csv_file)
        self.clean()

    # =====================================================
    # DATA CLEANING
    # =====================================================

    def clean(self):
        """Drop rows missing any required column and reset the index."""
        self.df = self.df.dropna(subset=self.REQUIRED_COLUMNS)
        self.df = self.df.reset_index(drop=True)

    # =====================================================
    # DATA ACCESS
    # =====================================================

    def data(self):
        """Return a copy of the cleaned dataframe."""
        return self.df.copy()

    def shape(self):
        """Return (rows, columns) of the cleaned dataset."""
        return self.df.shape

    def columns(self):
        """Return the dataset's column names."""
        return list(self.df.columns)

    def species(self):
        """Return the unique species present in the dataset."""
        return list(self.df["species"].unique())

    def by_species(self, species):
        """Return rows belonging to a single species."""
        return self.df[self.df["species"] == species].copy()

    # =====================================================
    # BASIC STATISTICS
    # =====================================================

    def summary(self):
        """Return standard pandas describe() statistics."""
        return self.df.describe()

    def species_summary(self):
        """Return per-species sample size and average measurements."""
        rows = []
        for name in self.species():
            subset = self.by_species(name)
            rows.append({
                "species": name,
                "samples": len(subset),
                "avg_mass": subset["body_mass_g"].mean(),
                "avg_flipper": subset["flipper_length_mm"].mean(),
                "avg_bill_length": subset["bill_length_mm"].mean(),
                "avg_bill_depth": subset["bill_depth_mm"].mean(),
            })
        return pd.DataFrame(rows)

    # =====================================================
    # CORRELATION ENGINE
    # =====================================================

    def correlation(self, x, y):
        """Return Pearson r, Spearman r, and covariance between two columns."""
        x_data, y_data = self.df[x], self.df[y]

        pearson = pearsonr(x_data, y_data)
        spearman = spearmanr(x_data, y_data)
        covariance = np.cov(x_data, y_data)[0][1]

        return {
            "x": x,
            "y": y,
            "pearson_r": pearson.statistic,
            "pearson_p": pearson.pvalue,
            "spearman_r": spearman.statistic,
            "spearman_p": spearman.pvalue,
            "covariance": covariance,
        }

    def species_correlation(self, x, y):
        """Return Pearson correlation between two columns, per species."""
        rows = []
        for name in self.species():
            subset = self.by_species(name)
            pearson = pearsonr(subset[x], subset[y])
            rows.append({
                "species": name,
                "samples": len(subset),
                "pearson": pearson.statistic,
                "p_value": pearson.pvalue,
            })
        return pd.DataFrame(rows)

    # =====================================================
    # LINEAR REGRESSION
    # =====================================================

    def regression(self, x, y):
        """Fit a single-feature linear regression predicting y from x."""
        X, Y = self.df[[x]], self.df[y]

        model = LinearRegression()
        model.fit(X, Y)
        predictions = model.predict(X)

        return {
            "model": model,
            "feature": x,
            "target": y,
            "slope": model.coef_[0],
            "intercept": model.intercept_,
            "r2": r2_score(Y, predictions),
            "predictions": predictions,
        }

    def species_regression(self, x, y):
        """Fit the same single-feature regression separately per species."""
        rows = []
        for name in self.species():
            subset = self.by_species(name)
            X, Y = subset[[x]], subset[y]

            model = LinearRegression()
            model.fit(X, Y)
            predictions = model.predict(X)

            rows.append({
                "species": name,
                "samples": len(subset),
                "slope": model.coef_[0],
                "intercept": model.intercept_,
                "r2": r2_score(Y, predictions),
            })
        return pd.DataFrame(rows)

    # =====================================================
    # MACHINE LEARNING PREPARATION
    # =====================================================

    def features(self):
        """Return the four physical measurement columns used as ML features."""
        return self.df[self.FEATURE_COLUMNS]

    def labels(self):
        """Return the species column used as the ML target."""
        return self.df["species"]

    def split_data(self, test_size=0.2):
        """Return a stratified train/test split of features and labels."""
        from sklearn.model_selection import train_test_split

        X, y = self.features(), self.labels()
        return train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

    # =====================================================
    # CLASSIFIERS
    # =====================================================

    def random_forest(self):
        """Train a Random Forest species classifier and return it with its test accuracy."""
        from sklearn.ensemble import RandomForestClassifier

        X_train, X_test, y_train, y_test = self.split_data()
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)

        return {
            "model": model,
            "accuracy": model.score(X_test, y_test),
            "X_test": X_test,
            "y_test": y_test,
        }

    def decision_tree(self):
        """Train a Decision Tree species classifier and return it with its test accuracy."""
        from sklearn.tree import DecisionTreeClassifier

        X_train, X_test, y_train, y_test = self.split_data()
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)

        return {"model": model, "accuracy": model.score(X_test, y_test)}

    def knn(self):
        """Train a K-Nearest-Neighbors species classifier and return it with its test accuracy."""
        from sklearn.neighbors import KNeighborsClassifier

        X_train, X_test, y_train, y_test = self.split_data()
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train, y_train)

        return {"model": model, "accuracy": model.score(X_test, y_test)}

    # =====================================================
    # MODEL EVALUATION
    # =====================================================

    def feature_importance(self):
        """Return each feature's importance from the Random Forest, sorted descending."""
        result = self.random_forest()
        importance = pd.DataFrame({
            "feature": self.features().columns,
            "importance": result["model"].feature_importances_,
        })
        return importance.sort_values("importance", ascending=False)

    def classification_report(self):
        """Return the sklearn precision/recall/F1 report for the Random Forest."""
        from sklearn.metrics import classification_report

        result = self.random_forest()
        predictions = result["model"].predict(result["X_test"])
        return classification_report(result["y_test"], predictions)

    def confusion_matrix(self):
        """Return the confusion matrix for the Random Forest's test predictions."""
        from sklearn.metrics import confusion_matrix

        result = self.random_forest()
        predictions = result["model"].predict(result["X_test"])
        return confusion_matrix(result["y_test"], predictions)

    # =====================================================
    # DIMENSIONALITY REDUCTION & CLUSTERING
    # =====================================================

    def pca(self):
        """Project the four features into 2D via PCA, alongside species labels."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        scaled = StandardScaler().fit_transform(self.features())
        components = PCA(n_components=2).fit_transform(scaled)

        return pd.DataFrame({
            "PC1": components[:, 0],
            "PC2": components[:, 1],
            "species": self.df["species"],
        })

    def clusters(self):
        """Return the dataset with a KMeans cluster label (k=3) attached per row."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.cluster import KMeans

        scaled = StandardScaler().fit_transform(self.features())
        model = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)

        result = self.df.copy()
        result["cluster"] = labels
        return result

    # =====================================================
    # FULL ANALYSIS REPORT
    # =====================================================

    def report(self):
        """Return a plain-text summary: dataset size, species stats, RF accuracy, feature importance."""
        sections = [
            "CompileItFromGentoo Report",
            "=" * 50,
            f"Dataset Size: {self.shape()}",
            "\nSpecies Summary",
            str(self.species_summary()),
            "\nRandom Forest Accuracy",
            str(self.random_forest()["accuracy"]),
            "\nFeature Importance",
            str(self.feature_importance()),
        ]
        return "\n".join(sections)