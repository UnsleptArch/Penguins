"""
main.py
CompileItFromGentoo

Deep Bird Analysis Runner.

Answers: which physical measurement is the strongest predictor
of penguin body mass? Generates supporting visuals and saves a
plain-text report to output/report.txt.

Run manually:

    python main.py
"""

from analysis import PenguinAnalysis
from visualization import PenguinVisualizer
from utils import initialize, success, info, save_text


DATASET = "penguins.csv"

FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]


def build_report(results, best):
    """Build the plain-text report string from per-feature results."""
    report = """
CompileItFromGentoo
Penguin Morphology Analysis
============================


Research Question
-----------------

Which physical measurement is the strongest
predictor of penguin body mass?


Correlation Results
-------------------

"""

    for item in results:
        report += (
            f"{item['feature']}\n"
            f"Pearson r: {item['r']:.3f}\n"
            f"R²: {item['r2']:.3f}\n\n"
        )

    report += f"""
Conclusion
----------

The strongest predictor of body mass was:

{best['feature']}

with an R² value of:

{best['r2']:.3f}


This measurement explains the largest amount
of variation in body mass among the tested
physical features.

The analysis compares multiple regression
models instead of assuming one biological
measurement is automatically superior.

The generated visualizations show relationships
between morphology, species differences, and
body mass.
"""
    return report


def main():
    initialize()
    info("Loading penguin dataset...")

    analysis = PenguinAnalysis(DATASET)
    visualizer = PenguinVisualizer(analysis)

    success(f"{len(analysis.data())} penguins loaded")

    print("\nResearch Question")
    print("----------------")
    print(
        "Which physical measurement is the strongest predictor "
        "of penguin body mass?"
    )

    # ==============================
    # STATISTICS
    # ==============================

    info("Calculating relationships...")

    results = []
    for feature in FEATURES:
        model = analysis.regression(feature, "body_mass_g")
        corr = analysis.correlation(feature, "body_mass_g")
        results.append({
            "feature": feature,
            "r": corr["pearson_r"],
            "r2": model["r2"],
        })

    best = max(results, key=lambda x: x["r2"])

    # ==============================
    # VISUALS
    # ==============================

    info("Generating visual analysis...")

    visualizer.regression_comparison()
    visualizer.correlation_heatmap()
    visualizer.species_comparison()
    visualizer.pca_plot()

    # ==============================
    # REPORT
    # ==============================

    save_text("report.txt", build_report(results, best))

    success("Analysis complete")
    print("\nResults saved to ./output")


if __name__ == "__main__":
    main()