"""
run_all.py - Run all three performance-goal scenarios and save every figure.

    python run_all.py            # figures saved to results/
    python run_all.py --show     # also open the figure windows
"""

import sys
from drone import parameters as P
import scenario_1_hover
import scenario_2_circle
import scenario_3_mission

if __name__ == "__main__":
    show = "--show" in sys.argv
    P.summary()
    scenario_1_hover.run(show)
    scenario_2_circle.run(show)
    scenario_3_mission.run(show)
    print("\nAll scenarios finished. Figures and CSV files are in the 'results' folder.")
