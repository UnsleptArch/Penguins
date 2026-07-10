"""
classification_analysis.py
CompileItFromGentoo

Species Classification Runner.

Answers: can penguin species be accurately classified using only
physical measurements, and which traits carry the most information
for distinguishing species? Generates supporting visuals and saves
a plain-text report to output/classification_report.txt.

Run manually:

    python classification_analysis.py
"""

from analysis import PenguinAnalysis
from visualization import PenguinVisualizer
from utils import initialize, success, info, save_text


DATASET = "penguins.csv"


def build_report(forest, importance, report):
    """Build the plain-text report string from classification results."""
    top_feature = importance.iloc[0]

    output = """
CompileItFromGentoo
Penguin Species Classification Analysis
=========================================


Research Question
-----------------

Can penguin species be accurately classified using only physical
measurements, and which traits contain the most information for
distinguishing species?


Classification Accuracy
------------------------

"""
    output += f"Random Forest accuracy: {forest['accuracy']:.3f}\n\n"

    output += "Per-Species Classification Report\n"
    output += "----------------------------------\n\n"
    output += report + "\n\n"

    output += "Feature Importance\n"
    output += "-------------------\n\n"
    output += str(importance) + "\n\n"

    output += f"""
Conclusion
----------

Species can be classified with {forest['accuracy']:.1%} accuracy
using only the four physical measurements (bill length, bill depth,
flipper length, body mass).

The most informative trait for distinguishing species is:

{top_feature['feature']}

with an importance score of:

{top_feature['importance']:.3f}
"""
    return output


def main():
    initialize()
    info("Loading penguin dataset...")

    analysis = PenguinAnalysis(DATASET)
    visualizer = PenguinVisualizer(analysis)

    success(f"{len(analysis.data())} penguins loaded")

    print("\nResearch Question")
    print("----------------")
    print(
        "Can penguin species be accurately classified using only "
        "physical measurements, and which traits contain the most "
        "information for distinguishing species?"
    )

    # ==============================
    # CLASSIFICATION
    # ==============================

    info("Training classifier...")

    forest = analysis.random_forest()
    importance = analysis.feature_importance()
    report = analysis.classification_report()

    # ==============================
    # VISUALS
    # ==============================

    info("Generating visual analysis...")

    visualizer.feature_importance_plot()
    visualizer.pca_plot()

    # ==============================
    # REPORT
    # ==============================

    save_text("classification_report.txt", build_report(forest, importance, report))

    success("Analysis complete")
    print("\nResults saved to ./output")


if __name__ == "__main__":
    main()