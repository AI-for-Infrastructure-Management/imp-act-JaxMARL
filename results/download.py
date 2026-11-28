"""Download the released data files and checkpoints from Zenodo; files already in data/ are kept.

Usage (from the repository root):
    python results/download.py data
    python results/download.py checkpoint Cologne-v1 vdn_rnn [--rank 1]

`data` downloads every data file of the release. `checkpoint` downloads the archive of a
checkpoint, extracts the checkpoint to data/checkpoints/ and prints the command that evaluates
it. Rank 1 is the best training seed of the algorithm in the environment configuration.
"""

import argparse

from common import best_checkpoint, data_file

DATA_FILES = [
    "results.csv",
    "heuristics.csv",
    "tuning_results.parquet",
    "vdn_variants.csv",
    "vdn_curves.parquet",
    "compute_usage.csv",
    "overrun_rates.csv",
]


def download_data():
    for name in DATA_FILES:
        print(data_file(name))


def download_checkpoint(map_name, algorithm, rank):
    row, folder = best_checkpoint(map_name, algorithm, rank)
    step = int(float(row["checkpoint_step"]))
    print(
        f"python evaluation/{algorithm}_road_env.py "
        f"CHECKPOINT_PATH={folder} STEP={step} TEST_NUM_ENVS=1000"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="all data files of the release")
    checkpoint = commands.add_parser(
        "checkpoint", help="one released checkpoint and the command that evaluates it"
    )
    checkpoint.add_argument("map_name", help="environment configuration, e.g. Cologne-v1")
    checkpoint.add_argument("algorithm", help="vdn_rnn, qmix_rnn, mappo_rnn or ippo_rnn")
    checkpoint.add_argument("--rank", type=int, default=1, help="rank of the training seed (1-10)")
    args = parser.parse_args()

    if args.command == "data":
        download_data()
    else:
        download_checkpoint(args.map_name, args.algorithm, args.rank)
