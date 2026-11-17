# Global 36 km to 9 km diffusion downscaler, trained from scratch

Recipe of the O320 (about 36 km) to O1280 (about 9 km) global diffusion downscaler of the downscaling paper.
One flat config, `o320_o1280_crop4000.yaml`, holds every setting of the run.

## What the code adds to Anemoi

This branch is the ECMWF `multi-ds-unified` branch (720f024c7) plus:

1. The upstream Triton graph-transformer stability fix (#1172), cherry-picked.
2. An exponential moving average of the weights (`training.ema`). One shadow copy is kept per half-life, and every
   saved checkpoint gets `inference-ema<halflife>-...` exports.
3. An optional second log-normal component of the training noise (`model.model.diffusion.log_normal_mixture`).
4. Crop training (`training.crop`, `anemoi.models.layers.crop`). Each training step runs on a random spherical
   cap of the global grid, grown by a halo that has zero loss weight. The model is local, so the cap interior is
   exact. The loss weights are unbiased for the full-grid area weights. Node and edge sets are padded to fixed
   sizes, so the model compiles once. Inference runs the full grid, and checkpoints are unchanged.
5. A loader-side read for crops (`training.crop.loader_read`). The dataloader draws the cap centre and reads only
   the latitude band that holds the cap.
6. `reorder` passed through to `open_dataset`, to fix the variable order of a dataset.

## Inputs

Set `system.input.data` and `system.input.files`, or edit the paths in the config.

| key | file |
|---|---|
| `dataset_in_lres` | `downscaling-od-cf-eefh-0001-mars-o320-2003-2023-24h-12h-v4.zarr` |
| `dataset_in_hres` | `downscaling-od-cf-enfh-0001-mars-o1280-2003-2023-12h-v3-forcings.zarr` |
| `dataset_out_hres` | `downscaling-od-cf-enfh-0001-mars-o1280-2003-2023-24h-12h-v4.zarr` |
| `residual_statistics` | `o1280_dict_0_72_precip.npy` |
| `truncation` | `interpol_O320_to_O1280_linear.mat.npz` |
| `graph` | `o320_o1280_icosahedral_r8_multiscale_h1_s8-1encoder_halo_true_r8_knn13data.pt` |

The graph is read as one file per dataset, `<graph stem>_<dataset>.pt`. The paper run used these files:

| dataset | sha256 |
|---|---|
| `in_lres` | `976e2930d48dbcfb1cd0b5ab0f86d530f554a34029f37b5eefb0f19710033990` |
| `in_hres` | `1f1030e26b6ee03660f02ac325c66f6cd975c4122bb895afb9b97c84f010b49c` |
| `out_hres` | `8f11632e9422e1e304d031627b6126466ddfe5a3def14568abf7bc7d1ee3be66` |

The fake-hindcast date mapping of the datasets needs the `feature/fake-hindcasts` branch of anemoi-datasets
(`training/pyproject.toml`).

## Run

```bash
export ANEMOI_BASE_SEED=756
anemoi-training train --config-path recipes/downscaling-o320-o1280 --config-name o320_o1280_crop4000 \
  config_validation=False system.input.data=/path/to/datasets system.input.files=/path/to/files
```

The paper run used 8 nodes of 4 GH200 GPUs, one GPU per model and one sample per GPU (global batch 32), in
bf16-mixed. It used AdamW with lr 5e-4 after a 1000-step warm-up and no weight decay, for 400k steps.

The run was split into segments of a few hours. A segment that resumes from step s sets
`ANEMOI_BASE_SEED=756000+s`, so that the data, noise and crop streams do not repeat. Anemoi multiplies a seed below
1000 by 1000, so the first segment also starts from 756000.

## Equivalence with the paper run

The paper run trained on an internal development branch. This branch keeps only what that run executes. It was
checked against the run's code on CPU, on a toy grid with crops and the noise mixture: the two codes give bitwise
equal weights at initialisation, bitwise equal losses over 4 AdamW steps, and bitwise equal final weights.

It was also checked on one GH200, resumed from the paper run's checkpoint at step 62,000 for 20 steps with the same seed:
the two codes give bitwise equal losses and crop centres at every step, and bitwise equal weights, AdamW moments and EMA
copies at the end. A repeat of the old code gave the same bits, so the noise floor of that test is zero. The checkpoint
loads strictly into this branch (540 tensors, no missing or unexpected keys).
