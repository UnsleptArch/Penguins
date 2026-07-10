# visualization.py

import os

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.linear_model import LinearRegression


class BirdVisualizer:

    def __init__(self, output_dir="output"):

        self.output_dir = output_dir

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )


    ####################################################
    # OVERALL SCATTER + REGRESSION
    ####################################################

    def overall_regression(
            self,
            df,
            analysis
    ):

        plt.figure(
            figsize=(10,6)
        )

        sns.scatterplot(
            data=df,
            x="bill_length_mm",
            y="bill_depth_mm",
            hue="species",
            s=80
        )


        reg = analysis.regression()

        model = reg["model"]


        x_range = pd.DataFrame({

            "bill_length_mm":

            [

                df["bill_length_mm"].min(),

                df["bill_length_mm"].max()

            ]

        })


        plt.plot(

            x_range["bill_length_mm"],

            model.predict(x_range),

            linewidth=3,

            label="Overall Regression"

        )


        plt.title(
            "Bill Length vs Bill Depth\nOverall Regression"
        )

        plt.xlabel(
            "Bill Length (mm)"
        )

        plt.ylabel(
            "Bill Depth (mm)"
        )


        plt.legend()


        plt.tight_layout()


        plt.savefig(

            f"{self.output_dir}/overall_regression.png",

            dpi=300

        )


        plt.close()



    ####################################################
    # SPECIES REGRESSION
    ####################################################

    def species_regression(
            self,
            df
    ):

        plt.figure(
            figsize=(10,6)
        )


        sns.scatterplot(

            data=df,

            x="bill_length_mm",

            y="bill_depth_mm",

            hue="species",

            s=80

        )


        for species in df["species"].unique():

            subset = df[
                df["species"] == species
            ]


            X = subset[
                ["bill_length_mm"]
            ]

            y = subset[
                "bill_depth_mm"
            ]


            model = LinearRegression()


            model.fit(
                X,
                y
            )


            x_range = pd.DataFrame({

                "bill_length_mm":

                [

                    subset["bill_length_mm"].min(),

                    subset["bill_length_mm"].max()

                ]

            })


            plt.plot(

                x_range["bill_length_mm"],

                model.predict(x_range),

                linewidth=3,

                label=f"{species} regression"

            )


        plt.title(
            "Bill Length vs Bill Depth\nSpecies Regression Lines"
        )


        plt.xlabel(
            "Bill Length (mm)"
        )

        plt.ylabel(
            "Bill Depth (mm)"
        )


        plt.legend()


        plt.tight_layout()


        plt.savefig(

            f"{self.output_dir}/species_regression.png",

            dpi=300

        )


        plt.close()



    ####################################################
    # CORRELATION HEATMAP
    ####################################################

    def correlation_heatmap(
            self,
            df
    ):

        features = df[

            [

                "bill_length_mm",

                "bill_depth_mm",

                "flipper_length_mm",

                "body_mass_g"

            ]

        ]


        corr = features.corr()


        plt.figure(
            figsize=(8,6)
        )


        sns.heatmap(

            corr,

            annot=True,

            fmt=".2f",

            cmap="coolwarm"

        )


        plt.title(
            "Penguin Feature Correlation Matrix"
        )


        plt.tight_layout()


        plt.savefig(

            f"{self.output_dir}/heatmap.png",

            dpi=300

        )


        plt.close()



    ####################################################
    # SPECIES HEATMAPS
    ####################################################

    def species_heatmaps(
            self,
            df
    ):


        for species in df["species"].unique():


            subset = df[

                df["species"] == species

            ]


            corr = subset[

                [

                    "bill_length_mm",

                    "bill_depth_mm",

                    "flipper_length_mm",

                    "body_mass_g"

                ]

            ].corr()


            plt.figure(
                figsize=(7,5)
            )


            sns.heatmap(

                corr,

                annot=True,

                fmt=".2f",

                cmap="coolwarm"

            )


            plt.title(
                f"{species} Correlation Heatmap"
            )


            plt.tight_layout()


            safe_name = species.replace(
                " ",
                "_"
            )


            plt.savefig(

                f"{self.output_dir}/{safe_name}_heatmap.png",

                dpi=300

            )


            plt.close()



    ####################################################
    # RESIDUAL PLOT
    ####################################################

    def residual_plot(
            self,
            residuals
    ):


        plt.figure(
            figsize=(9,5)
        )


        sns.scatterplot(

            data=residuals,

            x="Prediction",

            y="Residual"

        )


        plt.axhline(
            0,
            linestyle="--"
        )


        plt.title(
            "Regression Residual Analysis"
        )


        plt.xlabel(
            "Predicted Bill Depth"
        )


        plt.ylabel(
            "Residual"
        )


        plt.tight_layout()


        plt.savefig(

            f"{self.output_dir}/residuals.png",

            dpi=300

        )


        plt.close()



    ####################################################
    # PCA VISUALIZATION
    ####################################################

    def pca_plot(
            self,
            pca_data
    ):


        plt.figure(
            figsize=(10,6)
        )


        sns.scatterplot(

            data=pca_data,

            x="PC1",

            y="PC2",

            hue="species",

            s=90

        )


        plt.title(
            "PCA Penguin Morphology"
        )


        plt.xlabel(
            "Principal Component 1"
        )


        plt.ylabel(
            "Principal Component 2"
        )


        plt.tight_layout()


        plt.savefig(

            f"{self.output_dir}/pca.png",

            dpi=300

        )


        plt.close()



    ####################################################
    # KMEANS VISUALIZATION
    ####################################################

    def cluster_plot(
            self,
            cluster_data
    ):


        plt.figure(
            figsize=(10,6)
        )


        sns.scatterplot(

            data=cluster_data,

            x="bill_length_mm",

            y="bill_depth_mm",

            hue="cluster",

            style="species",

            s=90

        )


        plt.title(
            "KMeans Clustering vs Known Species"
        )


        plt.xlabel(
            "Bill Length (mm)"
        )


        plt.ylabel(
            "Bill Depth (mm)"
        )


        plt.tight_layout()


        plt.savefig(

            f"{self.output_dir}/clusters.png",

            dpi=300

        )


        plt.close()



    ####################################################
    # GENERATE EVERYTHING
    ####################################################

    def generate_all(
            self,
            analysis
    ):

        df = analysis.dataset()


        print(
            "Generating visualizations..."
        )


        self.overall_regression(
            df,
            analysis
        )


        self.species_regression(
            df
        )


        self.correlation_heatmap(
            df
        )


        self.species_heatmaps(
            df
        )


        self.residual_plot(

            analysis.residuals()

        )


        self.pca_plot(

            analysis.pca()

        )


        self.cluster_plot(

            analysis.clusters()

        )


        print(
            "Visualizations complete"
        )