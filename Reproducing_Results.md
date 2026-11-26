# Reproducing the results

This guide describes how to reproduce the results of the paper "IMP-act: Benchmarking MARL for Infrastructure Management Planning at Scale with JAX". It covers the training of the MARL algorithms, the hyperparameter tuning, the evaluation of the released checkpoints, the heuristic baselines, and the figures and tables of the paper. Before starting, follow the setup instructions in the [README](README.md) to install the required packages.

# Training

## Final runs

All final runs of an algorithm use a single configuration file in `experiments/config/final_runs/`, which contains the hyperparameters selected in the hyperparameter tuning. We train each algorithm with 10 seeds (200–209) in each of the 8 environment configurations, and select the environment configuration through `ENV_KWARGS.map_name`:

```bash
python experiments/{SCRIPT} --config-path config/final_runs --config-name {CONFIG} \
    ENV_KWARGS.map_name={MAP} SEED={SEED}
```

where `{SCRIPT}` and `{CONFIG}` depend on the algorithm,

| Algorithm | `{SCRIPT}` | `{CONFIG}` |
|---|---|---|
| VDN | `vdn_rnn_road_env.py` | `vdn_rnn_road_env` |
| QMIX | `qmix_rnn_road_env.py` | `qmix_rnn_road_env` |
| PQN-VDN | `pqn_vdn_rnn_road_env.py` | `pqn_vdn_rnn_road_env` |
| MAPPO | `mappo_rnn_road_env.py` | `mappo_rnn_road_env` |
| IPPO | `ippo_rnn_road_env.py` | `ippo_rnn_road_env` |

`{MAP}` is one of the 8 environment configurations,

| Map | Constrained (global budget) | Unconstrained |
|---|---|---|
| ToyExample | `ToyExample-v2` (budget 6.5M) | `ToyExample-v2-unconstrained` |
| Cologne | `Cologne-v1-moderate-budget` (budget 300M), `Cologne-v1` (budget 200M), `Cologne-v1-critical-budget` (budget 150M) | `Cologne-v1-unconstrained` |
| CologneBonnDusseldorf | `CologneBonnDusseldorf-v1` (budget 800M) | `CologneBonnDusseldorf-v1-unconstrained` |

and `{SEED}` is one of the seeds 200–209. For example, the first seed of VDN in the unconstrained Cologne environment is trained with

```bash
python experiments/vdn_rnn_road_env.py --config-path config/final_runs --config-name vdn_rnn_road_env \
    ENV_KWARGS.map_name=Cologne-v1-unconstrained SEED=200
```

Each run trains for 50M environment steps, saves a checkpoint after every 1% of the training updates, evaluates it on 10,000 episodes (see [All checkpoints of a training run](#all-checkpoints-of-a-training-run)), and logs to Weights & Biases (W&B). To train without W&B, add `WANDB_MODE=disabled`. VDN<sub>BA</sub> is not trained separately, since it evaluates the VDN checkpoints with budget-aware action selection (see [Evaluation](#evaluation)).

## Hyperparameter tuning

We tune the hyperparameters of each algorithm on `Cologne-v1` with a random search over 50 different hyperparameter combinations, drawn from the search space in `experiments/config/hyper_parameter_tuning/cologne_v1/{ALG}_sweep.yaml`. Each combination is trained with the seeds 101, 102 and 103 for 20M (VDN, QMIX) or 50M (PQN-VDN, MAPPO, IPPO) environment steps, and evaluated on 1,000 episodes after every 1% of the training updates.

The hyperparameters of all 750 runs are released in `tuning_results.parquet`, together with the algorithm, combination (`COMBO_ID`) and seed of each run. `tuning_commands` in `results/common.py` turns them into the training command of every run, which applies the run's hyperparameters to the base config of its algorithm. The commands are printed with

```bash
cd results
python -c "from common import tuning_commands; print(*tuning_commands(), sep='\n')"
```

and each of them trains one run from the repository root. For instance, the first seed of the selected VDN combination is trained with

```bash
python experiments/vdn_rnn_road_env.py --config-path config/hyper_parameter_tuning/cologne_v1 \
    --config-name vdn_rnn_road_env SEED=101 +COMBO_ID=C0011 ... HIDDEN_SIZE=512 ... LR=0.0001 ...
```

The runs are independent of each other and can be trained in any order. To run a new search over the same search space instead, see [`hyperparameter_tuning.md`](hyperparameter_tuning.md).

For each algorithm, we rank the combinations by the mean, over the 3 seeds, of the best test return of each run, and train the best combination in the final runs. Apart from the W&B project and storing the evaluation returns, the configs of the final runs differ from the tuning runs of the selected combinations only in the evaluation on 10,000 instead of 1,000 episodes, and, for VDN and QMIX, in the training for 50M instead of 20M environment steps. Since `EPS_DECAY` is given as a fraction of the training, it is scaled by 20/50 for these two algorithms, so that the exploration decays over the same number of steps. The tuning runs of the paper, with their learning curves, are released in `tuning_results.parquet` and analysed in [`results/nb_hyperparameter_tuning.ipynb`](results/nb_hyperparameter_tuning.ipynb).

# Evaluation

## Released checkpoints

For each algorithm and environment configuration, we release the best checkpoint of each of the 10 training seeds on [Zenodo](https://zenodo.org/records/24175731), released under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). The checkpoints are grouped by the rank of their seed, such that `rank01.tar.gz` holds the best seed of every algorithm and environment configuration. Each archive can be downloaded on its own,

```bash
wget "https://zenodo.org/records/24175731/files/rank01.tar.gz?download=1" -O rank01.tar.gz
tar -xzf rank01.tar.gz
```

or, alternatively, `best_checkpoint` in `results/common.py` downloads the archive and extracts the requested checkpoint to `results/data/checkpoints/`:

```bash
cd results
python -c "from common import best_checkpoint; print(best_checkpoint('Cologne-v1', 'vdn_rnn', rank=1))"
```

A checkpoint is then evaluated with the evaluation script of its algorithm,

```bash
python evaluation/{ALG}_road_env.py CHECKPOINT_PATH={CHECKPOINT_PATH} STEP={STEP} TEST_NUM_ENVS=1000
```

where `{ALG}` is one of `vdn_rnn`, `vdn_ba_rnn`, `qmix_rnn`, `pqn_rnn`, `mappo_rnn` and `ippo_rnn`, `{CHECKPOINT_PATH}` is the extracted checkpoint folder, and `{STEP}` is the step in its name. For instance, the best VDN checkpoint on `Cologne-v1` is evaluated with

```bash
python evaluation/vdn_rnn_road_env.py \
    CHECKPOINT_PATH=results/data/checkpoints/Cologne-v1__vdn_rnn__rank01__seed200__step21662 \
    STEP=21662 TEST_NUM_ENVS=1000
```

The script prints the mean return over `TEST_NUM_ENVS` episodes and saves it to `{CHECKPOINT_PATH}/eval/{TIMESTAMP}/metrics.yaml`. Similarly, `vdn_ba_rnn` evaluates a VDN checkpoint with budget-aware action selection.

## All checkpoints of a training run

Every checkpoint of a final run is evaluated during training. The final-run configs evaluate the policy after every 1% of the training updates (`TEST_INTERVAL: 0.01`), at the same updates at which the checkpoints are saved, on 10,000 episodes (`TEST_NUM_ENVS: 10_000`). With `STORE_EVAL_RETURNS: True`, the return of every evaluation episode is stored in `checkpoints/{SEED_KEY}/eval_returns_{STEP}.csv` of the run folder. The mean return of every checkpoint and its 95% bootstrap confidence interval are then computed from these returns with

```bash
python evaluation/compute_eval_statistics.py {EVALUATION_PATH} -o {OUTPUT_PATH} --workers {WORKERS}
```

which finds all training runs below `{EVALUATION_PATH}` and writes one row per checkpoint and evaluation to `{OUTPUT_PATH}/inference_results.csv`. This step re-runs no inference, only needs numpy, scipy and pyyaml, and runs on the CPU. `results.csv` was obtained in this way for all algorithms except VDN<sub>BA</sub>.

Since VDN<sub>BA</sub> is not trained, its returns are produced after training by evaluating the VDN checkpoints with budget-aware action selection,

```bash
python evaluation/generate_eval_returns.py --config-path config/final_run_evaluations/{ENV} --config-name vdn_ba_rnn \
    EVALUATION_PATH={EVALUATION_PATH}
```

where `{ENV}` is one of `toy_example_v2`, `cologne_v1` and `cologne_bonn_dusseldorf_v1`, and `{EVALUATION_PATH}` is the folder with the VDN training runs. The returns are written to `eval_returns/vdn_ba_rnn/` in each run folder, next to the returns stored during training, and the statistics of all returns below `{EVALUATION_PATH}` are computed when the script finishes. Runs trained without `STORE_EVAL_RETURNS` are evaluated in the same way with `--config-name {ALG}`, where `{ALG}` is one of `vdn_rnn`, `qmix_rnn`, `pqn_rnn`, `mappo_rnn` and `ippo_rnn`. By default, all 10,000 evaluation episodes run in parallel (5,000 on `CologneBonnDusseldorf-v1`), and lowering `TEST_NUM_ENVS` reduces the GPU memory usage. Both steps and their options are described in [`evaluation/README.md`](evaluation/README.md).

# Heuristics

## Evaluating the heuristics

We compare the MARL algorithms with four heuristic policies, and evaluate each of them in every environment configuration with

```bash
python evaluation/heuristic_evaluation_road_env.py --config-path config/heuristics --config-name {CONFIG}_{HEURISTIC}
```

where `{CONFIG}` is one of `toy_example_v2`, `toy_example_v2_unconstrained`, `cologne_v1`, `cologne_v1_moderate_budget`, `cologne_v1_critical_budget`, `cologne_v1_unconstrained`, `cologne_bonn_dusseldorf_v1` and `cologne_bonn_dusseldorf_v1_unconstrained`, and `{HEURISTIC}` is one of

- `heuristic`: the prioritized segment-based heuristic H<sub>PS</sub>,
- `do_nothing`: always routine inspections,
- `random`: random actions, and
- `always_repair`: always minor repair.

## Optimizing the heuristics

The parameters of H<sub>PS</sub> are optimized separately for each environment configuration with

```bash
python experiments/heuristics_optimize_road_env.py --config-path config/heuristics/optimization --config-name {CONFIG}_heuristic
```

where `{CONFIG}` is one of the 8 environment configurations listed above.

# Figures and tables

The figures and tables of the paper can be reproduced with the code in [`results/`](results/README.md) using the released data, which is downloaded automatically when missing:

```bash
python results/create_figures.py
python results/create_tables.py
```

See [`results/README.md`](results/README.md) for the scripts, notebooks and released data files.
