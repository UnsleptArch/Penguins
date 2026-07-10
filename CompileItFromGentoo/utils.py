"""
utils.py
CompileItFromGentoo

Shared terminal-output, formatting, and file helpers used by
main.py, explorer.py, and classification_analysis.py.
"""

from pathlib import Path
from datetime import datetime
import os


# ==========================================================
# OUTPUT DIRECTORY
# ==========================================================

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================================
# TERMINAL HELPERS
# ==========================================================

def clear():
    """Clear the terminal screen (cross-platform)."""
    os.system("cls" if os.name == "nt" else "clear")


def line(length=70):
    """Print a solid divider line."""
    print("=" * length)


def separator(length=70):
    """Print a dashed divider line."""
    print("-" * length)


def heading(title):
    """Print a title framed by solid divider lines."""
    line()
    print(title)
    line()


# ==========================================================
# STATUS MESSAGES
# ==========================================================

def success(message):
    """Print a success-tagged message."""
    print(f"[✓] {message}")


def warning(message):
    """Print a warning-tagged message."""
    print(f"[!] {message}")


def error(message):
    """Print an error-tagged message."""
    print(f"[x] {message}")


def info(message):
    """Print an info-tagged message."""
    print(f"[i] {message}")


# ==========================================================
# FORMATTING
# ==========================================================

def pretty(value, decimals=3):
    """Format floats to a fixed number of decimals; pass other types through."""
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def percent(value, decimals=2):
    """Format a 0-1 fraction as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def timestamp():
    """Return the current time as a readable string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ==========================================================
# FILE HELPERS
# ==========================================================

def output_path(filename):
    """Return the full path for a file inside the output directory."""
    return OUTPUT_DIR / filename


def save_text(filename, text):
    """Write text to a file in the output directory and return its path."""
    path = output_path(filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


# ==========================================================
# STARTUP
# ==========================================================

def initialize():
    """Clear the screen and print a startup banner. Call this first in every runner."""
    clear()
    info(f"Started {timestamp()}")
    success(f"Output directory: {OUTPUT_DIR.resolve()}")


# ==========================================================
# PAUSE
# ==========================================================

def pause():
    """Block until the user presses Enter."""
    input("\nPress Enter to continue...")