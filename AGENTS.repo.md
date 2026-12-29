# Agent instructions for this repository

This file belongs to this repository. The broadcast from ecmwf/reusable-workflows creates this file one time. After that, the maintainers keep it. Changes need ATS approval and a review from a maintainer.

anemoi-core contains three packages: `graphs/` (anemoi-graphs), `models/` (anemoi-models) and `training/` (anemoi-training). Each package has its own `pyproject.toml`, `pytest.ini` and tests.

## Commands

Install the three packages from this checkout. CI uses the same command:

```bash
pip install -e "./training[all,tests]" -e "./graphs[all,tests]" -e "./models[all,tests]"
```

Run the tests of each package that you changed. Run them from the repository root, for example `pytest models`. anemoi-training imports anemoi-models and anemoi-graphs. When you change `models/` or `graphs/`, also run `pytest training`.

The training-cycle tests train a model for a short time on test data. They use the CPU when no GPU is available. They need network access to download the data. Use `-k` to select the configuration that is nearest to your change:

```bash
pytest training/tests/integration/training_workflows/test_training_cycle.py --slow -k global
```

A pull request can merge only when it has the label `run-expensive-tests` or the label `expensive-tests-not-needed`. With `run-expensive-tests`, each push starts tests on the HPC. Do not add a label while you still push changes. When the pull request is complete, tell the person to add one of the two labels.

## Tests that you cannot run locally

- `tools/run-integration-tests.sh` needs a GPU node and a Slurm allocation.
- `--multigpu`, `--distributed` and `--mlflow` start tests that need many GPUs, many processes or an MLflow server.

## Decisions

### Configuration

The training configuration goes through these steps:

1. Hydra combines the YAML files in `training/src/anemoi/training/config/`.
2. OmegaConf replaces each interpolation with its value.
3. The pydantic `BaseSchema` checks the result.
4. The configuration goes back to OmegaConf.
5. `hydra.utils.instantiate` makes the objects from the `_target_` keys.

A new setting needs three changes:

1. The default value in the YAML file.
2. The pydantic schema in the package that contains the class. For model parts, use `models/src/anemoi/models/schemas/`. For all other parts, use `training/src/anemoi/training/schemas/`.
3. The code that reads the setting.

- A validation error shows which schema to fix.
- Use `config_validation: false` only for experiments. Do not use it to fix an error.

### Variables

- Find each variable with `data_indices`. Do not use fixed variable positions.
- A variable has a different position in each tensor. The data tensor contains all variables. The model input contains the forcing and prognostic variables. The model output contains the prognostic and diagnostic variables.
- Use `data_indices.data` for the data tensors and `data_indices.model` for the model tensors.

### Checkpoints

- When you change the saved state of a model, add a checkpoint migration in the same pull request. `models/docs/create-migrations.rst` gives the procedure.
- Pickle stores each object with its import path. When you move, rename or remove a class or a module, old checkpoints cannot load. Add a migration with `context.move_module` or `context.move_attribute`.
- The configuration files also refer to classes by their import path, in the `_target_` keys. A move or a rename also changes the configuration. The pull request title then needs `!`.

### Distributed training

- When `num_gpus_per_model` is more than 1, each GPU has only one part of the grid and a halo. Unit tests on one GPU do not find errors in this setup.
- Some code calculates a value over all grid points, uses global grid indices or uses random numbers. For this code, use the functions in `anemoi.models.distributed`.
- Write files and log results only on rank 0. Use `rank_zero_only`.

### Optional kernels

- Triton kernels are optional. A model that trains with Triton must also run in inference without Triton. It then uses the torch implementation.
