"""
explorer.py
CompileItFromGentoo

Interactive terminal explorer for the penguin dataset.

Run manually:

    python explorer.py
"""

from analysis import PenguinAnalysis
from visualization import PenguinVisualizer
from utils import initialize, success, info


DATASET = "penguins.csv"

FEATURE_OPTIONS = {
    "1": "bill_length_mm",
    "2": "bill_depth_mm",
    "3": "flipper_length_mm",
}


def menu():
    """Print the main menu."""
    print()
    print("=" * 50)
    print(" CompileItFromGentoo Explorer ")
    print("=" * 50)
    print()
    print("1. Dataset overview")
    print("2. Correlation analysis")
    print("3. Regression analysis")
    print("4. Compare species")
    print("5. Generate visualization")
    print("6. Exit")
    print()


def choose_feature():
    """Prompt the user to pick a measurement and return its column name."""
    print()
    print("Choose measurement:")
    print()
    print("1. Bill length")
    print("2. Bill depth")
    print("3. Flipper length")

    choice = input("> ")
    return FEATURE_OPTIONS.get(choice, "flipper_length_mm")


def show_overview(analysis):
    print()
    print(analysis.summary())


def show_correlation(analysis):
    feature = choose_feature()
    result = analysis.correlation(feature, "body_mass_g")

    print()
    print(feature)
    print("Pearson:", round(result["pearson_r"], 3))
    print("Spearman:", round(result["spearman_r"], 3))
    print("Covariance:", round(result["covariance"], 3))


def show_regression(analysis):
    feature = choose_feature()
    result = analysis.regression(feature, "body_mass_g")

    print()
    print("Linear Model")
    print("----------------")
    print("Slope:", round(result["slope"], 3))
    print("Intercept:", round(result["intercept"], 3))
    print("R²:", round(result["r2"], 3))


def show_species(analysis):
    print()
    print(analysis.species_summary())


def generate_visuals(analysis, visualizer):
    feature = choose_feature()

    print()
    print("Generating...")

    visualizer.regression_plot(feature)

    success("Graphs saved")


def explorer():
    initialize()

    analysis = PenguinAnalysis(DATASET)
    visualizer = PenguinVisualizer(analysis)

    success("Explorer loaded")

    actions = {
        "1": lambda: show_overview(analysis),
        "2": lambda: show_correlation(analysis),
        "3": lambda: show_regression(analysis),
        "4": lambda: show_species(analysis),
        "5": lambda: generate_visuals(analysis, visualizer),
    }

    while True:
        menu()
        choice = input("> ")

        if choice == "6":
            print("Exiting explorer")
            break

        action = actions.get(choice)
        if action:
            action()
        else:
            print("Invalid option")


if __name__ == "__main__":
    explorer()