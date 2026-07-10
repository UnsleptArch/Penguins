
"""
visualization.py
CompileItFromGentoo

All plotting functions. Every method saves a PNG into the
output/ directory and does not return anything.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from utils import output_path


class PenguinVisualizer:
    """Generates and saves plots from a PenguinAnalysis instance."""

    def __init__(self, analysis):
        self.analysis = analysis
        self.df = analysis.data()

    def save(self, name):
        """Save the current matplotlib figure to output/<name> and close it."""
        plt.savefig(output_path(name), dpi=300, bbox_inches="tight")
        plt.close()

    # ==========================================
    # MAIN REGRESSION COMPARISON
    # ==========================================

    def regression_comparison(self):
        """Bar chart comparing each feature's R² for predicting body mass."""
        features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]

        plt.figure(figsize=(10, 6))
        for feature in features:
            result = self.analysis.regression(feature, "body_mass_g")
            plt.bar(feature, result["r2"])

        plt.ylabel("R²")
        plt.title("Which measurement predicts body mass best?")
        plt.xticks(rotation=30)
        self.save("regression_comparison.png")

    # ==========================================
    # SPECIES COMPARISON
    # ==========================================

    def species_comparison(self):
        """Scatter plot of flipper length vs. body mass, colored by species."""
        plt.figure(figsize=(9, 6))
        sns.scatterplot(
            data=self.df, x="flipper_length_mm", y="body_mass_g", hue="species"
        )
        plt.title("Flipper Length vs Body Mass by Species")
        self.save("species_comparison.png")

    # ==========================================
    # SINGLE REGRESSION
    # ==========================================

    def regression_plot(self, feature, target="body_mass_g"):
        """Scatter plot of one feature vs. target, with the fitted regression line."""
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=self.df, x=feature, y=target, hue="species")

        model = self.analysis.regression(feature, target)
        ordered = self.df.sort_values(feature)
        plt.plot(ordered[feature], model["model"].predict(ordered[[feature]]))

        plt.title(f"{feature} vs {target}")
        self.save(f"{feature}_regression.png")

    # ==========================================
    # CORRELATION HEATMAP
    # ==========================================

    def correlation_heatmap(self):
        """Heatmap of pairwise correlations between the four measurements."""
        cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

        plt.figure(figsize=(8, 6))
        sns.heatmap(self.df[cols].corr(), annot=True, fmt=".2f")
        plt.title("Penguin Feature Correlations")
        self.save("correlation_heatmap.png")

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    def feature_importance_plot(self):
        """Bar chart of each feature's importance in the Random Forest classifier."""
        importance = self.analysis.feature_importance()

        plt.figure(figsize=(8, 6))
        sns.barplot(data=importance, x="importance", y="feature")
        plt.title("Feature Importance for Species Classification")
        self.save("feature_importance.png")

    # ==========================================
    # PCA
    # ==========================================

    def pca_plot(self):
        """Scatter plot of the dataset's two principal components, colored by species."""
        cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

        scaled = StandardScaler().fit_transform(self.df[cols])
        components = PCA(n_components=2).fit_transform(scaled)

        result = pd.DataFrame({
            "PC1": components[:, 0],
            "PC2": components[:, 1],
            "species": self.df["species"],
        })

        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=result, x="PC1", y="PC2", hue="species")
        plt.title("PCA Morphology Separation")
        self.save("pca.png")