"""Print the training command of every hyperparameter tuning run, one per line.

Usage (from the repository root):
    python results/tuning_commands.py

Each command trains one run from the repository root: the base config of its algorithm with
the hyperparameters of the run from tuning_results.parquet as overrides.
"""

from common import tuning_commands

if __name__ == "__main__":
    print(*tuning_commands(), sep="\n")
