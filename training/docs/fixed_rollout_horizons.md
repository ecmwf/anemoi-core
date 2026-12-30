# Fixed rollout loss horizons

The forecaster advances its full state at every configured rollout step. The pointwise MSE loss
always supervises the first lead. Later leads contribute for a mapped variable and cell only
while the lead is less than or equal to that cell's decorrelation time. Output variables without
a table entry keep their usual supervision. The node, variable, and time scalers and the
normalization are unchanged. Standard validation metrics continue to score the full fields.

Choose a fixed NetCDF table per run. Use the annual 0.6-correlation table for the first campaign
comparison. The existing rollout start, increment and maximum remain in effect. The table does
not increase the number of model calls. For a registered 3-hour setup, one step always contributes
even when the table contains only 1 or 2 hours.

```yaml
task:
  rollout_horizons:
    dataset: data
    table_path: <annual decorrelation NetCDF>
    grid_path: <native ICON grid NetCDF for the same cell order>
    grid_max_refinement_level: 5  # optional, for a parent R03B07 grid
```

The training environment needs netCDF4 to read the files. The grid must carry the horizontal UUID
and native cell-center latitude and longitude. Without a refinement selection its grid reference
number must match the table. With `grid_max_refinement_level`, the code selects
`refinement_level_c <=` that value in the parent grid's original order. This assumes table rows
follow the same selected order; the table contains no coordinates to independently check that
assumption. Cells are matched one-to-one to the model graph and reordered without interpolation.
The grid count, identity, and coordinates are checked before training. The value units come from
the table's global dataValues attribute. Vertical levels use the exact model-level number in the
NetCDF height coordinate. Record the table and grid versions when reproducing or resuming a run.
