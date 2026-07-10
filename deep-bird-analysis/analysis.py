
# analysis.py

import pandas as pd
import numpy as np

from scipy.stats import pearsonr, spearmanr

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class DeepBirdAnalysis:

    def __init__(self, csv_file):

        self.df = pd.read_csv(csv_file)

        self.df = self.df.dropna(
            subset=[
                "species",
                "bill_length_mm",
                "bill_depth_mm",
                "flipper_length_mm",
                "body_mass_g"
            ]
        )

    ####################################################
    # DATA
    ####################################################

    def dataset(self):
        return self.df.copy()

    ####################################################
    # CORRELATION
    ####################################################

    def correlation(self):

        x = self.df["bill_length_mm"]
        y = self.df["bill_depth_mm"]

        pearson = pearsonr(x, y)
        spearman = spearmanr(x, y)

        return {
            "pearson_r": pearson.statistic,
            "pearson_p": pearson.pvalue,
            "spearman_r": spearman.statistic,
            "spearman_p": spearman.pvalue
        }

    ####################################################
    # SPECIES CORRELATION
    ####################################################

    def species_statistics(self):

        results = []

        for species in self.df["species"].unique():

            d = self.df[self.df["species"] == species]

            X = d[["bill_length_mm"]]
            y = d["bill_depth_mm"]

            model = LinearRegression()

            model.fit(X, y)

            prediction = model.predict(X)

            p = pearsonr(
                d["bill_length_mm"],
                d["bill_depth_mm"]
            )

            s = spearmanr(
                d["bill_length_mm"],
                d["bill_depth_mm"]
            )

            results.append({

                "Species": species,

                "Samples": len(d),

                "Pearson r": round(p.statistic, 3),

                "Spearman r": round(s.statistic, 3),

                "Slope": round(model.coef_[0], 3),

                "Intercept": round(model.intercept_, 3),

                "R²": round(
                    r2_score(y, prediction),
                    3
                )

            })

        return pd.DataFrame(results)

    ####################################################
    # OVERALL REGRESSION
    ####################################################

    def regression(self):

        X = self.df[["bill_length_mm"]]

        y = self.df["bill_depth_mm"]

        model = LinearRegression()

        model.fit(X, y)

        prediction = model.predict(X)

        return {

            "model": model,

            "r2": r2_score(y, prediction),

            "prediction": prediction

        }

    ####################################################
    # RESIDUALS
    ####################################################

    def residuals(self):

        reg = self.regression()

        residual = (
            self.df["bill_depth_mm"] -
            reg["prediction"]
        )

        return pd.DataFrame({

            "Prediction": reg["prediction"],

            "Residual": residual

        })

    ####################################################
    # PCA
    ####################################################

    def pca(self):

        features = self.df[

            [

                "bill_length_mm",

                "bill_depth_mm",

                "flipper_length_mm",

                "body_mass_g"

            ]

        ]

        scaled = StandardScaler().fit_transform(
            features
        )

        pca = PCA(n_components=2)

        components = pca.fit_transform(scaled)

        result = pd.DataFrame({

            "PC1": components[:, 0],

            "PC2": components[:, 1],

            "species": self.df["species"]

        })

        return result

    ####################################################
    # KMEANS
    ####################################################

    def clusters(self):

        features = self.df[

            [

                "bill_length_mm",

                "bill_depth_mm"

            ]

        ]

        scaler = StandardScaler()

        scaled = scaler.fit_transform(features)

        km = KMeans(

            n_clusters=3,

            random_state=42,

            n_init="auto"

        )

        labels = km.fit_predict(scaled)

        result = self.df.copy()

        result["cluster"] = labels

        return result

    ####################################################
    # SUMMARY
    ####################################################

    def summary(self):

        print("\n")

        print("=" * 60)

        print("Deep Bird Analysis")

        print("=" * 60)

        corr = self.correlation()

        print()

        print("Overall Correlation")

        print("-------------------")

        print(
            f"Pearson : {corr['pearson_r']:.3f}"
        )

        print(
            f"Spearman: {corr['spearman_r']:.3f}"
        )

        print()

        print("Species Statistics")

        print("------------------")

        print(self.species_statistics())

        print()

        print("=" * 60)