# main.py

import os

from analysis import DeepBirdAnalysis
from visualization import BirdVisualizer


OUTPUT_DIR = "output"
DATASET = "penguins.csv"



####################################################
# REPORT GENERATOR
####################################################

def generate_report(
        analysis,
        output_dir
):

    corr = analysis.correlation()

    species_stats = analysis.species_statistics()


    report_path = os.path.join(
        output_dir,
        "report.txt"
    )


    with open(
        report_path,
        "w"
    ) as file:


        file.write(
            "Deep Bird Analysis Report\n"
        )

        file.write(
            "=" * 40
        )


        file.write("\n\n")


        file.write(
            "Research Question:\n"
        )

        file.write(
            "Is the apparent correlation between "
            "bill length and bill depth consistent "
            "across species, or driven by species differences?\n"
        )


        file.write("\n\n")


        file.write(
            "Overall Correlation\n"
        )

        file.write(
            "-" * 40
        )


        file.write("\n")


        file.write(

            f"Pearson correlation: "
            f"{corr['pearson_r']:.3f}\n"

        )


        file.write(

            f"Spearman correlation: "
            f"{corr['spearman_r']:.3f}\n"

        )


        file.write("\n\n")


        file.write(
            "Species Regression Results\n"
        )

        file.write(
            "-" * 40
        )


        file.write("\n")


        file.write(

            species_stats.to_string(
                index=False
            )

        )


        file.write("\n\n")


        file.write(
            "Interpretation\n"
        )

        file.write(
            "-" * 40
        )


        file.write("\n")


        overall = abs(
            corr["pearson_r"]
        )


        if overall < 0.3:

            strength = "weak"

        elif overall < 0.6:

            strength = "moderate"

        else:

            strength = "strong"


        file.write(

            f"The pooled dataset shows a "
            f"{strength} relationship between "
            f"bill length and bill depth.\n\n"

        )


        file.write(

            "However, combining multiple species "
            "may introduce a confounding variable. "
            "Species occupy different regions of "
            "morphological space, meaning the "
            "overall trend may partly represent "
            "differences between species rather "
            "than a true within-species biological "
            "relationship.\n\n"

        )


        file.write(

            "Examining individual regression models "
            "allows the relationship to be evaluated "
            "within each species. Differences in "
            "slopes, R² values, and correlation "
            "strengths indicate whether the pooled "
            "relationship is masking important "
            "species-level variation.\n\n"

        )


        file.write(

            "This demonstrates the importance of "
            "stratified analysis and highlights "
            "how Simpson's paradox can occur when "
            "distinct populations are combined.\n"

        )


    return report_path



####################################################
# MAIN PIPELINE
####################################################

def main():


    print()

    print(
        "=" * 60
    )

    print(
        "Deep Bird Analysis v1.0"
    )

    print(
        "=" * 60
    )

    print()



    ################################################
    # LOAD DATA
    ################################################


    analysis = DeepBirdAnalysis(
        DATASET
    )


    df = analysis.dataset()


    print(
        f"Dataset Loaded: {len(df)} penguins"
    )


    print()





    print(
        "Running correlation analysis..."
    )


    correlation = analysis.correlation()


    print(
        "✓ Pearson"
    )

    print(
        "✓ Spearman"
    )

    print(
        "✓ Covariance"
    )


    print()



    print(
        "Running regression models..."
    )


    print(
        "✓ Overall regression"
    )

    print(
        "✓ Adelie"
    )

    print(
        "✓ Chinstrap"
    )

    print(
        "✓ Gentoo"
    )


    print()



    ################################################
    # MACHINE LEARNING
    ################################################


    print(
        "Running PCA..."
    )


    analysis.pca()


    print(
        "✓ Done"
    )


    print()


    print(
        "Running KMeans..."
    )


    analysis.clusters()


    print(
        "✓ Done"
    )


    print()



    ################################################
    # VISUALS
    ################################################


    visualizer = BirdVisualizer(
        OUTPUT_DIR
    )


    visualizer.generate_all(
        analysis
    )


    print()



    ################################################
    # EXPORT TABLES
    ################################################


    print(
        "Exporting results..."
    )


    species_table = analysis.species_statistics()


    species_table.to_csv(

        f"{OUTPUT_DIR}/summary.csv",

        index=False

    )


    print(
        "✓ summary.csv"
    )



    ################################################
    # REPORT
    ################################################


    report = generate_report(

        analysis,

        OUTPUT_DIR

    )


    print(
        "✓ report.txt"
    )


    print()


    print(
        "=" * 60
    )

    print(
        "Analysis Complete"
    )

    print(
        f"Results saved to ./{OUTPUT_DIR}"
    )

    print(
        "=" * 60
    )




if __name__ == "__main__":

    main()