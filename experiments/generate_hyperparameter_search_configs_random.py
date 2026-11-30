#!/usr/bin/env python3
"""Random search over a sweep file: writes one training config per run.

The sweep file `<dir>/<alg>_sweep.yaml` lists every hyperparameter either as a fixed
`value` or as a list of `values` to search over. A parameter whose name starts with "_" is
a group: each of its values is a mapping of flat config keys that are set jointly. Each
sampled combination is trained with every seed in `SWEEP_SEEDS`.

Every run gets a complete config, the base config `<dir>/<alg>_rnn_road_env.yaml` with the
sweep's values applied, written to `<dir>/<alg>/C<combo>_seed<seed>.yaml`. Existing configs
in that folder are kept and never sampled again, so running the script again grows the
sweep, and the same `--random-seed` always yields the same combinations in the same order.

    python experiments/generate_hyperparameter_search_configs_random.py \
        experiments/config/hyper_parameter_tuning/cologne_v1/vdn_sweep.yaml --num-samples 50
"""

import argparse
import random
import re
from math import prod
from pathlib import Path

from omegaconf import OmegaConf

CONFIG_NAME = re.compile(r"^(C\d{4})(?:_seed.+)?\.yaml$")


def normalize_scalar(value):
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "null"
    return str(value)


def flatten_override(key: str, value) -> list[tuple[str, object]]:
    if isinstance(value, dict):
        flattened = []
        for child_key, child_value in value.items():
            # The children of a "_" group are flat keys (no parent prefix), so one
            # sampled choice sets several keys jointly (coupled hyperparameters).
            child = child_key if key.startswith("_") else f"{key}.{child_key}"
            flattened.extend(flatten_override(child, child_value))
        return flattened
    return [(key, value)]


def parse_parameter_specs(parameters: dict) -> tuple[dict[str, list], dict[str, object]]:
    search_params = {}
    fixed_params = {}

    for key, spec in parameters.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Expected parameter spec for {key} to be a mapping.")
        if "values" in spec:
            values = spec["values"]
            if not isinstance(values, list) or not values:
                raise ValueError(f"Expected {key}.values to be a non-empty list.")
            search_params[key] = values
        elif "value" in spec:
            if isinstance(spec["value"], list):
                raise ValueError(f"{key}.value is a list; did you mean 'values'?")
            fixed_params[key] = spec["value"]
        else:
            raise ValueError(f"Expected {key} to define either 'value' or 'values'.")

    return search_params, fixed_params


def resolve_seeds(sweep_cfg) -> list:
    sweep_seeds_cfg = sweep_cfg.get("SWEEP_SEEDS")
    if sweep_seeds_cfg is None:
        return []
    sweep_seeds = OmegaConf.to_container(sweep_seeds_cfg, resolve=True)
    if not isinstance(sweep_seeds, list) or not sweep_seeds:
        raise ValueError("Expected SWEEP_SEEDS to be a non-empty list.")
    return sweep_seeds


def print_search_space(search_params: dict[str, list], fixed_params: dict, seeds: list) -> None:
    print(
        f"Search space ({len(search_params)} parameters searched, "
        f"{len(fixed_params)} fixed):"
    )
    key_width = max((len(key) for key in search_params), default=0)
    for key, values in search_params.items():
        print(f"  {key:<{key_width}} : {values}")
    if fixed_params:
        print(f"Fixed: {', '.join(fixed_params)}")
    if search_params:
        sizes = " x ".join(str(len(values)) for values in search_params.values())
        total = prod(len(values) for values in search_params.values())
        print(f"Total: {sizes} = {total} combinations")
    else:
        print("Total: 1 combination (no searched parameters)")
    if seeds:
        print(f"Seeds per combo: {seeds} -> {len(seeds)} runs per combination")
    else:
        print("Seeds per combo: none (one run per combination, SEED from the base config)")


def combo_signature(combo: dict[str, object]) -> tuple[str, ...]:
    """What makes two combinations the same: the flat key=value pairs they set."""
    pairs = []
    for key, value in combo.items():
        pairs.extend(flatten_override(key, value))
    return tuple(sorted(f"{k}={normalize_scalar(v)}" for k, v in pairs))


def read_existing(output_dir: Path, search_params: dict[str, list]) -> tuple[set, int]:
    """Signatures of the combinations already in `output_dir`, and the next combo index."""
    keys = [k for key, values in search_params.items() for k, _ in flatten_override(key, values[0])]
    existing = set()
    max_idx = 0
    for path in sorted(output_dir.glob("C*.yaml")):
        match = CONFIG_NAME.match(path.name)
        if not match:
            continue
        max_idx = max(max_idx, int(match.group(1)[1:]))
        cfg = OmegaConf.load(path)
        existing.add(
            tuple(sorted(f"{k}={normalize_scalar(OmegaConf.select(cfg, k))}" for k in keys))
        )
    return existing, max_idx + 1


def write_config(base_cfg, path: Path, overrides: list[tuple[str, object]], header: str) -> None:
    cfg = base_cfg.copy()
    for key, value in overrides:
        OmegaConf.update(cfg, key, value, force_add=True)
    path.write_text(f"{header}\n{OmegaConf.to_yaml(cfg)}", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_config", type=Path, help="the <alg>_sweep.yaml file")
    parser.add_argument("--num-samples", type=int, required=True, help="new combinations")
    parser.add_argument("--random-seed", type=int, default=0, help="seed of the sampler")
    args = parser.parse_args()

    if args.num_samples < 1:
        raise ValueError("--num-samples must be at least 1.")

    sweep_path = args.sweep_config
    alg = sweep_path.stem.removesuffix("_sweep")
    base_path = sweep_path.parent / f"{alg}_rnn_road_env.yaml"
    output_dir = sweep_path.parent / alg
    output_dir.mkdir(exist_ok=True)

    sweep_cfg = OmegaConf.load(sweep_path)
    base_cfg = OmegaConf.load(base_path)

    parameters = OmegaConf.to_container(sweep_cfg.get("parameters"), resolve=True)
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("Expected sweep config to contain a non-empty 'parameters' mapping.")

    search_params, fixed_params = parse_parameter_specs(parameters)
    seeds = resolve_seeds(sweep_cfg)
    print_search_space(search_params, fixed_params, seeds)

    fixed_overrides = [kv for key, value in fixed_params.items() for kv in flatten_override(key, value)]
    total_combos = prod(len(values) for values in search_params.values()) if search_params else 1

    rng = random.Random(args.random_seed)
    existing, combo_idx = read_existing(output_dir, search_params)

    remaining = max(total_combos - len(existing), 0)
    target_samples = min(args.num_samples, remaining)
    max_attempts = max(1000, max(target_samples, 1) * 100)
    attempts = 0
    written = 0
    created_combos = 0

    while created_combos < target_samples:
        combo = {key: rng.choice(values) for key, values in search_params.items()}
        signature = combo_signature(combo)

        if signature in existing:
            attempts += 1
            if attempts >= max_attempts:
                raise RuntimeError("Failed to sample enough unique combinations.")
            continue

        existing.add(signature)
        combo_id = f"C{combo_idx:04d}"
        overrides = fixed_overrides + [
            kv for key, value in combo.items() for kv in flatten_override(key, value)
        ]
        overrides.append(("COMBO_ID", combo_id))
        header = f"# Generated by experiments/generate_hyperparameter_search_configs_random.py from {sweep_path.name}"
        for seed in seeds or [None]:
            name = f"{combo_id}_seed{seed}" if seed is not None else combo_id
            run_overrides = overrides + ([("SEED", seed)] if seed is not None else [])
            write_config(base_cfg, output_dir / f"{name}.yaml", run_overrides, header)
            written += 1
        combo_idx += 1
        created_combos += 1

    print(f"Wrote {written} configs to {output_dir}")
    print(f"Sampled so far (excluding seeds): {len(existing)} / {total_combos} combinations")


if __name__ == "__main__":
    main()
