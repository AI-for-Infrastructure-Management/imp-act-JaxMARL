# Hyperparameter tuning

The hyperparameters of each algorithm are tuned with a random search. A sweep file defines the search space, `experiments/generate_hyperparameter_search_configs_random.py` samples combinations from it and writes one training config per run, and each config is then trained like any other run. The sweep of the paper is described in [Reproducing_Results.md](Reproducing_Results.md#hyperparameter-tuning).

## Sweep files

Each algorithm has a sweep file `experiments/config/hyper_parameter_tuning/cologne_v1/{ALG}_sweep.yaml` with a base config `{ALG}_rnn_road_env.yaml` next to it, where `{ALG}` is one of `vdn`, `qmix`, `pqn`, `mappo` and `ippo`. The sampler reads two entries of the sweep file:

- `parameters`: every hyperparameter is either fixed with `value: x` or searched with `values: [a, b, c]`. A parameter whose name starts with `_` is a group, whose values each set several config keys together. For example, `_MIXER_SIZE` in `qmix_sweep.yaml` couples the embedding and hypernetwork sizes of the QMIX mixer.
- `SWEEP_SEEDS`: the training seeds. Every combination is trained once per seed, or, without `SWEEP_SEEDS`, once with the `SEED` of the base config.

The remaining entries (`program`, `command`, `method`, `metric`, ...) follow the W&B sweep format and are not used.

## Sampling the runs

```bash
python experiments/generate_hyperparameter_search_configs_random.py \
    experiments/config/hyper_parameter_tuning/cologne_v1/{ALG}_sweep.yaml --num-samples {N}
```

draws `{N}` new combinations, all different from each other, and writes the config of every run to `experiments/config/hyper_parameter_tuning/cologne_v1/{ALG}/`, for example `C0007_seed101.yaml` for combination `C0007` and seed 101. Each config is the base config with the values of the sweep file applied, plus `COMBO_ID` and `SEED`, so it can be trained on its own. Before sampling, the script prints the search space, which helps to catch typos in the sweep file.

Configs already in the folder are kept and never sampled again, so running the script again adds `{N}` further combinations, or as many as the search space still holds. The sampler is seeded with `--random-seed` (default 0), so the same seed always gives the same combinations in the same order, also when a sweep is sampled in several steps. The generated folders are not tracked by git, since the command above recreates them.

## Training the runs

Each config is trained with the training script of its algorithm,

```bash
python experiments/{SCRIPT} --config-path config/hyper_parameter_tuning/cologne_v1/{ALG} --config-name {RUN}
```

where `{RUN}` is the name of the config without `.yaml`, for example `C0007_seed101`, and `{SCRIPT}` is

| `{ALG}` | `{SCRIPT}` |
|---|---|
| `vdn` | `vdn_rnn_road_env.py` |
| `qmix` | `qmix_rnn_road_env.py` |
| `pqn` | `pqn_vdn_rnn_road_env.py` |
| `mappo` | `mappo_rnn_road_env.py` |
| `ippo` | `ippo_rnn_road_env.py` |

The runs are independent of each other, so they can be trained in any order and on any number of GPUs, for example as one task of a cluster array job per config. One after another, all runs of VDN are trained with

```bash
for RUN in experiments/config/hyper_parameter_tuning/cologne_v1/vdn/*.yaml; do
    python experiments/vdn_rnn_road_env.py --config-path config/hyper_parameter_tuning/cologne_v1/vdn \
        --config-name "$(basename "$RUN" .yaml)"
done
```

The runs log their evaluations to Weights & Biases (W&B), which the selection below relies on. `ENTITY`, `PROJECT` and `WANDB_MODE` of the config can be overridden on the command line, for example `ENTITY={YOUR_ENTITY}`, or `WANDB_MODE=offline` on machines without internet access, followed by `wandb sync` afterwards.

## Selecting the best combination

Every run stores its `COMBO_ID` and `SEED` in its W&B config. We rank the combinations by the mean, over their seeds, of the best `test_returned_episode_returns` of each run, and train the rank-1 combination in the final runs (`experiments/config/final_runs/`). [`results/nb_hyperparameter_tuning.ipynb`](results/nb_hyperparameter_tuning.ipynb) carries out this ranking for the sweep of the paper.
