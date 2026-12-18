# Native ICON wavelet AMSE in Anemoi 0.17

[`ICONWaveletAMSELoss`](../src/anemoi/training/losses/icon_wavelet.py) is an opt-in
training loss for complete, regularly refined global ICON cell grids. It
compares prediction and target directly on the native triangular mesh and
blends area-weighted Haar and directional Morlet detail scores. The final
coarse residual is an ordinary area-weighted MSE, counted once.

## Files changed

Paths are relative to the repository root.

```text
training/
├── pyproject.toml                              [changed] optional NetCDF reader
├── docs/
│   ├── native_icon_wavelet_amse.md              [new] implementation guide
│   └── modules/
│       └── losses.rst                          [changed] user documentation
├── src/anemoi/training/
│   ├── config/training/training_loss/
│   │   └── icon_wavelet.yaml                    [new] opt-in Hydra preset
│   ├── losses/
│   │   ├── __init__.py                          [changed] public loss export
│   │   ├── _icon_wavelet_grid.py                [new] hierarchy and Morlet stencil geometry
│   │   ├── icon_wavelet.py                     [new] wavelet stages, AMSE and Anemoi loss
│   │   └── variable_mapper.py                  [changed] preserve loss dtype in per-variable output
│   └── schemas/
│       └── training.py                         [changed] register the new loss schema
└── tests/unit/losses/
    ├── test_icon_wavelet.py                    [new] small-grid and loss-factory tests
    └── test_icon_wavelet_smoke.py              [new] Hydra preset and one optimizer step
```

## How the code connects

**Green** = new for ICON AMSE · **Blue** = existing code changed for this
integration · **Grey** = existing workflow or inputs. Colours apply to each
node's named symbol; for example, `ICONWaveletAMSELossSchema` is a new class in
the changed `schemas/training.py`.

```mermaid
flowchart TD
    subgraph setup ["Setup — once per loss instance, on CPU"]
        preset["icon_wavelet.yaml"]
        registry["schemas/training.py: loss registry"]
        schema["ICONWaveletAMSELossSchema"]
        factory["get_loss_function()"]
        exports["losses/__init__.py: public export"]
        graphInput["Anemoi graph and data node name"]
        grid["Native ICON NetCDF grid"]
        ctor["ICONWaveletAMSELoss.__init__()"]
        hierarchy["load_icon_hierarchy() → IconHierarchy / IconLevel"]
        coarsen["_coarsen() and _neighbours()"]
        order["_icon_cell_order(): graph ↔ native cell bijection"]
        stage["_IconWaveletStage.__init__(): Haar weights"]
        stencils["IconMorletStencils.build(): nearest cells and Morlet weights"]
        attach["ICONWaveletAMSELoss.add_scaler(): reject grid scalers"]
        buffers["nn.Module buffers: indices, areas and stencil weights"]

        preset --> registry --> schema --> factory
        exports -->|"resolves Hydra target"| factory
        graphInput --> factory
        factory --> ctor
        grid --> hierarchy
        ctor --> hierarchy
        hierarchy --> coarsen
        hierarchy --> order
        ctor --> order
        ctor --> stage
        hierarchy --> stage
        stage --> stencils
        stage --> buffers
        stencils --> buffers
        order --> buffers
        hierarchy -->|"fine cell areas"| buffers
        factory -->|"after instantiation"| attach
    end

    subgraph step ["Forward pass — same device as prediction and loss"]
        trainer["BaseTrainingModule._compute_loss()"]
        mapper["LossVariableMapper.forward(): select and align variables"]
        forward["ICONWaveletAMSELoss.forward()"]
        components["components() → _area_normalized_fields()"]
        analyze["_components(): loop over refinement stages"]
        morlet["_IconWaveletStage.morlet_detail(): six complex directions"]
        haar["_IconWaveletStage.haar_restrict(): three contrasts and coarse field"]
        band["_band_amse(): coefficient MSE + gated AMSE increment"]
        scores["IconAMSEComponents: detail scores, residual and nodal MSE"]
        blend["IconAMSEComponents.blend(): Haar–Morlet mix + one residual"]
        scalers["ScaleTensor.scale_iteratively(): non-spatial scalers"]
        reduce["BaseLoss.reduce()"]
        pervar["LossVariableMapper.forward(): restore variable slots and preserve loss dtype"]
        result["Scalar loss or per-variable scores"]

        trainer --> mapper --> forward --> components --> analyze
        analyze --> morlet --> band
        analyze --> haar --> band
        haar -.->|"coarse field for next stage"| analyze
        haar -->|"final coarse field: residual MSE"| scores
        analyze -->|"nodal MSE for diagnostics"| scores
        band --> scores --> blend --> scalers --> reduce
        reduce -->|"squash=True"| result
        reduce -->|"squash=False"| pervar --> result
    end

    factory -.->|"wraps loss when data indices are supplied"| mapper
    attach -.->|"registered scalers"| scalers
    buffers -.->|"move with loss module"| components
    buffers -.->|"stage indices and weights"| analyze

    classDef added fill:#dcfce7,stroke:#15803d,color:#14532d,stroke-width:2px
    classDef changed fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px
    classDef existing fill:#f3f4f6,stroke:#6b7280,color:#1f2937,stroke-width:2px
    class preset,schema,ctor,hierarchy,coarsen,order,stage,stencils,attach,forward,components,analyze,morlet,haar,band,scores,blend added
    class registry,exports,mapper,pervar changed
    class factory,graphInput,grid,buffers,trainer,scalers,reduce,result existing
```

## Setup, scoring, and device placement

1. **Build the geometry on CPU.** The NetCDF file supplies the finest level;
   `bottom_level` selects the level of the final residual. Coarser levels are
   reconstructed from native refinement metadata and triangle adjacency.
   Each parent has four children, and its area is the sum of their areas.
   `_icon_cell_order()` verifies a one-to-one match between the graph's
   latitude/longitude coordinates and the native cell centres. It accepts a
   permutation and rejects missing, duplicate or ambiguous matches. The loss
   logs the grid UUID and cell-order fingerprint.
2. **Analyze each field independently.** Anemoi supplies tensors shaped
   `[batch, time, ensemble, grid, variables]`. The loss reorders cells to match
   the grid file, moves the cell axis last, and multiplies each cell value by
   `sqrt(cell_area / total_area)`. At each stage, Morlet analyzes the current
   field before restriction, with six directions and 64 nearest fine cells per
   parent by default. Haar produces three area-weighted contrasts and the
   restricted field used at the next stage.
3. **Score each band and reduce.** Haar pools the three contrasts into one band
   per stage. Morlet pools real and imaginary quadratures across positions
   separately for each direction. `_band_amse()` computes squared coefficient
   error directly and adds a nonnegative adjustment based on power and
   coherence. A smooth gate in band power turns the adjustment off if either
   field is nearly empty in that band. The blend weights the **detail** scores
   and adds the shared coarse residual once. Anemoi applies variable and
   lead-time scalers after wavelet scoring and then reduces the result.
4. **Run on the model device.** Geometry and stencil construction use NumPy and
   SciPy. The precomputed arrays are stored as non-persistent PyTorch buffers,
   which move with the loss module and are rebuilt when it is constructed.
   On GPU, wavelet transforms, scoring and backpropagation run on GPU.
   Wavelet scoring disables autocast and uses FP32 by default, or FP64 with
   `precision: float64`.

`components(pred, target)` returns six unscaled tensors shaped
`[batch, time, ensemble, variables]`: nodal MSE, coarse residual MSE, Haar
and Morlet detail MSE, and the two gated AMSE increments. Haar detail MSE
plus the residual equals nodal area-weighted MSE, up to rounding. This
gives the default 50:50 blend a lower bound of half the nodal MSE before
Anemoi applies scalers.

## Configuration and validation

Select the [Hydra preset](../src/anemoi/training/config/training/training_loss/icon_wavelet.yaml)
with these overrides:

```text
training/training_loss=icon_wavelet
training.training_loss.datasets.data.grid_path=/path/to/global-icon-grid.nc
```

The reader is available via the `anemoi-training[icon-wavelet]` extra. Set
`expected_grid_uuid` when the expected UUID is known. The loss expects
complete, finite fields and one rank per model; spatial shards, grid scalers
such as `node_weights`, and `ignore_nans: true` are unsupported.

The integration was checked on a synthetic global B02→B00 mesh. FP64 loss
components and prediction gradients matched the research reference across
seven cases; 57 targeted Anemoi tests passed. B07 GPU memory use and
distributed execution have not been validated. **Direct** and **Complete‑N**
are separate wavelet variants; the current implementation is the Haar–Morlet
baseline. Independent amplitude and coherence weights are also pending.

Run the one-step smoke test from the repository root:

```shell
python -m pytest -q -rs training/tests/unit/losses/test_icon_wavelet_smoke.py
```

The test loads the shipped Hydra preset on a synthetic global B02→B01 grid
and checks that a model receives finite, nonzero gradients and that one SGD
step lowers the loss. It runs on CPU and also tests FP16 model autocast with
FP32 wavelet scoring when CUDA is available.
